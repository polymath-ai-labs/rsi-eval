import ctypes
import json
import os
import socket
import sys
import traceback

try:
    ctypes.CDLL(None).prctl(4, 1, 0, 0, 0)
except OSError:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import channel
import common


def send(sock, **payload):
    try:
        sock.sendmsg([json.dumps(payload).encode()])
    except OSError:
        pass


def main():
    package_parent, sock_fd, role, model_dir = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
    req_fd, ring_fd = int(sys.argv[5]), int(sys.argv[6])
    sock = socket.socket(fileno=sock_fd)
    try:
        ch = channel.Channel(req_fd, ring_fd)
        if sock.recv(64) != b"start":
            return 1
        sys.path.insert(0, package_parent)
        import ssm_engine

        ssm_engine.serve(ch, model_dir, common.GPU_MEM_LIMIT_GIB)
    except BaseException:
        send(sock, ok=False, error=traceback.format_exc()[-4000:])
        return 1
    send(sock, ok=True)
    return 0


if __name__ == "__main__":
    code = main()
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except (OSError, ValueError):
            pass
    os._exit(code)
