import array
import json
import struct

VOCAB = 50277
GPU_MEM_LIMIT_GIB = 24
MAX_REQUESTS = 65536
MAX_PROMPT = 1 << 16

REQ_BYTES = 16 << 20
REQ_HEADER = 64
REQ = struct.Struct("<qQqqqq")

RING_BYTES = 64 << 20
RING_HEADER = 64
RING_CAP = RING_BYTES - RING_HEADER
KIND_EMIT, KIND_FINISH = 1, 2


def _align(x):
    return (x + 63) // 64 * 64


def encode_requests(requests):
    n = len(requests)
    rec_end = REQ_HEADER + n * REQ.size
    prompt_off = _align(rec_end)
    ids, starts = [], []
    for r in requests:
        starts.append(len(ids))
        ids.extend(r["prompt"])
    stop_off = _align(prompt_off + 4 * len(ids))
    blob = json.dumps([list(r["stop"]) for r in requests], ensure_ascii=False).encode()
    total = stop_off + len(blob)
    if total > REQ_BYTES:
        raise ValueError(f"the batch needs {total} bytes, over the request file's {REQ_BYTES}")
    buf = bytearray(total)
    struct.pack_into("<qqqqq", buf, 8, n, prompt_off, len(ids), stop_off, len(blob))
    for k, r in enumerate(requests):
        REQ.pack_into(buf, REQ_HEADER + k * REQ.size, int(r["id"]), int(r["seed"]), int(r["max_new_tokens"]),
                      1 if r["eos_stops"] else 0, starts[k], len(r["prompt"]))
    raw = array.array("i", ids).tobytes()
    buf[prompt_off:prompt_off + len(raw)] = raw
    buf[stop_off:total] = blob
    return bytes(buf[8:])
