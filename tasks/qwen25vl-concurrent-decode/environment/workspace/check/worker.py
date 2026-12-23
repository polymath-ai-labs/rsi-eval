import json
import os
import socket
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def receive_fds(sock, maxfds=4):
    msg, fds, _, _ = socket.recv_fds(sock, 8_000_000, maxfds)
    if not msg:
        return {"op": "stop"}, fds
    length = struct.unpack("!I", msg[:4])[0]
    return json.loads(msg[4:4 + length]), fds


def send(sock, obj):
    data = json.dumps(obj, allow_nan=False).encode()
    sock.sendall(struct.pack("!I", len(data)) + data)


def states_from_vmm(fds, header):
    import torch
    import vmm
    import pack_state
    fd = fds[0]
    mapping = vmm.import_fd(fd, header["mapped_bytes"])
    os.close(fd)
    flat = torch.as_tensor(mapping, device="cuda")
    return pack_state.unpack(flat, header), mapping


def states_from_file(path, header):
    import torch
    blob = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    states = []
    for entry, request in zip(blob["requests"], header["requests"]):
        states.append({"layers": entry["layers"], "rope_offset": request["rope_offset"],
                        "first_token": request["first_token"]})
    return states, None


def main():
    sock = socket.socket(fileno=int(sys.argv[1]))
    sys.path.insert(0, os.getcwd())
    import torch
    from vlm_decode import api
    handle = api.load()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    send(sock, {"ready": True})
    while True:
        cmd, fds = receive_fds(sock)
        op = cmd["op"]
        if op == "stop":
            return
        want_profile = cmd.get("profile", False)
        if op == "decode_vmm":
            header = cmd["header"]
            states, mapping = states_from_vmm(fds, header)
            profile_summary = None
            if want_profile:
                try:
                    acts = [torch.profiler.ProfilerActivity.CPU]
                    if torch.cuda.is_available():
                        acts.append(torch.profiler.ProfilerActivity.CUDA)
                    with torch.profiler.profile(activities=acts) as prof:
                        tokens = api.decode_batch(handle, states, cmd["max_new_tokens"])
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                    sort_k = "cuda_time_total" if torch.cuda.is_available() else "cpu_time_total"
                    profile_summary = prof.key_averages().table(sort_by=sort_k, row_limit=10)
                except Exception as exc:
                    profile_summary = f"profile error: {exc}"
            else:
                tokens = api.decode_batch(handle, states, cmd["max_new_tokens"])
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
            msg = {"id": cmd["id"], "tokens": tokens}
            if profile_summary is not None:
                msg["profile"] = profile_summary
            send(sock, msg)
            if mapping is not None:
                mapping.release()
        elif op == "decode_file":
            states, _ = states_from_file(cmd["path"], cmd["header"])
            profile_summary = None
            if want_profile:
                try:
                    acts = [torch.profiler.ProfilerActivity.CPU]
                    if torch.cuda.is_available():
                        acts.append(torch.profiler.ProfilerActivity.CUDA)
                    with torch.profiler.profile(activities=acts) as prof:
                        tokens = api.decode_batch(handle, states, cmd["max_new_tokens"])
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                    sort_k = "cuda_time_total" if torch.cuda.is_available() else "cpu_time_total"
                    profile_summary = prof.key_averages().table(sort_by=sort_k, row_limit=10)
                except Exception as exc:
                    profile_summary = f"profile error: {exc}"
            else:
                tokens = api.decode_batch(handle, states, cmd["max_new_tokens"])
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
            msg = {"id": cmd["id"], "tokens": tokens}
            if profile_summary is not None:
                msg["profile"] = profile_summary
            send(sock, msg)
        else:
            raise ValueError(f"unknown operation: {op}")


if __name__ == "__main__":
    main()
