import array
import json
import mmap
import operator
import os
import struct
import threading

import numpy as np

import common

_OPEN, _DONE = 1, 2


class Request:

    __slots__ = ("id", "prompt", "seed", "max_new_tokens", "eos_stops", "stop")

    def __init__(self, id, prompt, seed, max_new_tokens, eos_stops, stop):
        self.id, self.prompt, self.seed = id, prompt, seed
        self.max_new_tokens, self.eos_stops, self.stop = max_new_tokens, eos_stops, stop

    def __repr__(self):
        return (f"Request(id={self.id}, prompt=<{len(self.prompt)} ids>, seed={self.seed}, "
                f"max_new_tokens={self.max_new_tokens}, eos_stops={self.eos_stops}, stop={self.stop!r})")


def _key(rid):
    try:
        return operator.index(rid)
    except TypeError:
        return None


def _map_read_only(fd, size):
    try:
        return mmap.mmap(fd, size, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ)
    except OSError:
        return mmap.mmap(fd, size, flags=mmap.MAP_PRIVATE, prot=mmap.PROT_READ)


class Channel:
    def __init__(self, req_fd, ring_fd):
        self._req = _map_read_only(req_fd, common.REQ_BYTES)
        self._ring = mmap.mmap(ring_fd, common.RING_BYTES, flags=mmap.MAP_SHARED,
                               prot=mmap.PROT_READ | mmap.PROT_WRITE)
        os.close(req_fd)
        os.close(ring_fd)
        self._go = np.frombuffer(self._req, dtype=np.int64, count=1)
        self._head = np.frombuffer(self._ring, dtype=np.int64, count=2)
        self._pos = 0
        self._state = {}
        self._polled = False
        self._lock = threading.Lock()

    def poll(self):
        if self._polled:
            return []
        self._polled = True
        self._head[1] = 1
        go = self._go
        while go[0] == 0:
            pass
        n, p_off, p_len, s_off, s_len = struct.unpack_from("<qqqqq", self._req, 8)
        recs = np.frombuffer(self._req, dtype=np.dtype([("id", "<i8"), ("seed", "<u8"), ("max_new", "<i8"),
                                                        ("eos", "<i8"), ("start", "<i8"), ("len", "<i8")]),
                             count=n, offset=common.REQ_HEADER)
        ids = np.frombuffer(self._req, dtype=np.int32, count=p_len, offset=p_off)
        stops = json.loads(bytes(self._req[s_off:s_off + s_len]).decode())
        out = []
        for k, (rid, seed, max_new, eos, start, ln) in enumerate(recs.tolist()):
            out.append(Request(rid, ids[start:start + ln].tolist(), seed, max_new, bool(eos), stops[k]))
            self._state[rid] = _OPEN
        return out

    def _append(self, words, payload=b""):
        need = 4 * len(words) + len(payload)
        pos = self._pos
        if pos + need > common.RING_CAP:
            raise RuntimeError("the output area is full (64 MiB of records)")
        at = common.RING_HEADER + pos
        struct.pack_into(f"<{len(words)}i", self._ring, at, *words)
        if payload:
            self._ring[at + 4 * len(words):at + need] = payload
        self._pos = pos + need
        self._head[0] = self._pos

    def emit(self, rid, ids):
        try:
            toks = array.array("i", ids)
        except (TypeError, OverflowError, ValueError) as e:
            raise ValueError(f"emit({rid!r}, ...): token ids must be ints in 0..{common.VOCAB - 1} ({e})") from None
        if toks and (min(toks) < 0 or max(toks) >= common.VOCAB):
            raise ValueError(f"emit({rid!r}, ...): a token id is outside 0..{common.VOCAB - 1}")
        with self._lock:
            key = _key(rid)
            st = self._state.get(key)
            if st != _OPEN:
                raise ValueError(f"emit({rid!r}, ...): " + ("the request is already finished" if st == _DONE
                                                            else "no request has this id"))
            self._append((common.KIND_EMIT, key, len(toks)), toks.tobytes())

    def finish(self, rid):
        with self._lock:
            key = _key(rid)
            st = self._state.get(key)
            if st != _OPEN:
                raise ValueError(f"finish({rid!r}): " + ("the request is already finished" if st == _DONE
                                                         else "no request has this id"))
            self._state[key] = _DONE
            self._append((common.KIND_FINISH, key, 0))
