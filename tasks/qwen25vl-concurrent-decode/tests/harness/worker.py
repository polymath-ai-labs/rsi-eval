from contextlib import nullcontext
import json
import os
import socket
import struct
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

CANDIDATE_ERRORS = (Exception, SystemExit)


def send_frame(sock, data):
    sock.sendall(struct.pack("!I", len(data)) + data)


def send(sock, obj):
    send_frame(sock, json.dumps(obj, allow_nan=False).encode())


def run_build(sock):
    with subprocess.Popen(["bash", "build.sh"]) as proc:
        send(sock, {"building": True})
        send(sock, {"build_status": proc.wait()})


def run_decoder(sock):
    # Bind all trusted callables as local closures before exposing candidate cwd on sys.path
    # so candidate code cannot shadow harness modules or monkey-patch globals/classes on __main__.
    cwd = os.getcwd()
    sys.path[:] = [p for p in sys.path if p not in ("", cwd)]

    import torch as _torch
    import vmm as _vmm
    import pack_state as _pack_state
    try:
        import torch.profiler as _profiler
    except Exception:
        _profiler = None

    _has_cuda = bool(_torch.cuda.is_available())
    if _has_cuda:
        _lazy_init = getattr(_torch.cuda, "_lazy_init", None)
        if _lazy_init is not None:
            _lazy_init()
    _cuda_sync_fn = (
        _torch._C._cuda_synchronize
        if hasattr(_torch, "_C") and hasattr(_torch._C, "_cuda_synchronize")
        else _torch.cuda.synchronize
    )
    if _has_cuda and hasattr(_vmm, "_lib"):
        try:
            _vmm._lib()
        except Exception:
            pass

    _sendall = sock.sendall
    _recv_fds = socket.recv_fds
    _json_dumps = json.dumps
    _json_loads = json.loads
    _struct_pack = struct.pack
    _struct_unpack = struct.unpack
    _os_close = os.close
    _nullcontext = nullcontext
    _candidate_errors = CANDIDATE_ERRORS
    _torch_as_tensor = _torch.as_tensor
    _torch_load = _torch.load
    _vmm_import_fd = _vmm.import_fd
    _vmm_release = _vmm.Mapping.release
    _pack_unpack = _pack_state.unpack
    for _mod_name in ("vmm", "pack_state"):
        sys.modules.pop(_mod_name, None)

    def _send_frame(data):
        _sendall(_struct_pack("!I", len(data)) + data)

    def _send(obj):
        _send_frame(_json_dumps(obj, allow_nan=False).encode())

    def _candidate_failure(phase, request_id=None):
        _send({"candidate_failure": phase, "id": request_id})

    def _receive_fds(maxfds=4):
        msg, fds, _, _ = _recv_fds(sock, 8_000_000, maxfds)
        if not msg:
            return {"op": "stop"}, fds
        length = _struct_unpack("!I", msg[:4])[0]
        return _json_loads(msg[4:4 + length]), fds

    def _sync():
        if _has_cuda:
            _cuda_sync_fn()

    def _import_vmm(fds, header):
        fd = fds[0]
        try:
            mapping = _vmm_import_fd(fd, header["mapped_bytes"])
        finally:
            _os_close(fd)
        try:
            return _pack_unpack(_torch_as_tensor(mapping, device="cuda"), header), mapping
        except Exception:
            _vmm_release(mapping)
            raise

    def _load_file_states(path, header):
        blob = _torch_load(path, map_location="cpu", weights_only=True, mmap=True)
        return [
            {"layers": entry["layers"], "rope_offset": req["rope_offset"], "first_token": req["first_token"]}
            for entry, req in zip(blob["requests"], header["requests"])
        ], None

    sys.path.append(cwd)

    _send({"loading": True})
    try:
        from vlm_decode import api
        handle = api.load()
    except _candidate_errors:
        _candidate_failure("load")
        raise
    _send({"loaded": True})
    try:
        _sync()
    except _candidate_errors:
        _candidate_failure("load")
        raise
    _send({"ready": True})

    while True:
        cmd, fds = _receive_fds()
        op = cmd["op"]
        if op == "stop":
            return
        if op == "decode_vmm":
            try:
                states, mapping = _import_vmm(fds, cmd["header"])
            except Exception as exc:
                _send({"infra_failure": "vmm_import", "error": str(exc), "id": cmd["id"]})
                raise
        elif op == "decode_file":
            try:
                states, mapping = _load_file_states(cmd["path"], cmd["header"])
            except Exception as exc:
                _send({"infra_failure": "file_load", "error": str(exc), "id": cmd["id"]})
                raise
        else:
            raise ValueError(f"unknown operation: {op}")
        try:
            profiler = None
            if cmd.get("profile", False) and _profiler is not None:
                acts = [_profiler.ProfilerActivity.CPU]
                if _has_cuda:
                    acts.append(_profiler.ProfilerActivity.CUDA)
                profiler = _profiler.profile(activities=acts)
            with profiler if profiler is not None else _nullcontext():
                try:
                    tokens = api.decode_batch(handle, states, cmd["max_new_tokens"])
                    _sync()
                except _candidate_errors:
                    _candidate_failure("decode", cmd["id"])
                    raise
            reply = {"id": cmd["id"], "tokens": tokens}
            if profiler is not None:
                sort_k = "cuda_time_total" if _has_cuda else "cpu_time_total"
                reply["profile"] = profiler.key_averages().table(sort_by=sort_k, row_limit=10)
            try:
                data = _json_dumps(reply, allow_nan=False).encode()
            except (TypeError, ValueError, RecursionError):
                _candidate_failure("output", cmd["id"])
                raise
            if mapping is not None:
                m, mapping = mapping, None
                try:
                    _vmm_release(m)
                except _candidate_errors:
                    _candidate_failure("decode", cmd["id"])
                    raise
            _send_frame(data)
        finally:
            if mapping is not None:
                _vmm_release(mapping)


def main():
    with socket.socket(fileno=int(sys.argv[1])) as sock:
        if sys.argv[2:] == ["--build"]:
            run_build(sock)
        else:
            run_decoder(sock)


if __name__ == "__main__":
    main()
