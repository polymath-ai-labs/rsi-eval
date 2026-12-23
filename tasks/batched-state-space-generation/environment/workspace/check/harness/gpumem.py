import os
import select
import sys


def uid_of(pid):
    try:
        with open(f"/proc/{pid}/status", "rb") as f:
            raw = f.read()
    except (FileNotFoundError, ProcessLookupError):
        return []
    except OSError:
        return None
    rows = [line.split()[1:] for line in raw.split(b"\n") if line.startswith(b"Uid:")]
    try:
        return [int(x) for x in rows[-1]] if rows else None
    except ValueError:
        return None


def session_of(pid):
    try:
        with open(f"/proc/{pid}/stat", "rb") as f:
            raw = f.read()
    except (FileNotFoundError, ProcessLookupError):
        return -1
    except OSError:
        return None
    try:
        return int(raw[raw.rfind(b")") + 2:].split()[3])
    except (IndexError, ValueError):
        return None


def main():
    try:
        import pynvml

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)

        def device():
            return pynvml.nvmlDeviceGetMemoryInfo(handle).used

        def processes(uid):
            if uid is None:
                return 0
            total = 0
            try:
                procs = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
            except pynvml.NVMLError:
                return 0
            for p in procs:
                mem = getattr(p, "usedGpuMemory", None)
                if by_session:
                    sid = session_of(p.pid)
                    if mem and (sid is None or sid == uid):
                        total += mem
                    continue
                owner = uid_of(p.pid)
                if mem and (owner is None or uid in owner):
                    total += mem
            return total

        base = device()
        uid, cap, over_sent = None, None, False
        by_session = False
        peak = [0, 0, 0]

        def sample():
            nonlocal over_sent
            d = max(0, device() - base)
            p = processes(uid)
            c = max(d, p)
            peak[0], peak[1], peak[2] = max(peak[0], c), max(peak[1], d), max(peak[2], p)
            if cap is not None and c > cap and not over_sent:
                over_sent = True
                print(f"over {c}", flush=True)

        print(f"ready {base}", flush=True)
        buf = b""
        while True:
            ready, _, _ = select.select([0], [], [], 0.01)
            sample()
            if not ready:
                continue
            data = os.read(0, 4096)
            if not data:
                return 0
            buf += data
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                cmd = line.decode(errors="replace").split()
                if cmd[:1] in (["watch"], ["watch-session"]) and len(cmd) == 3:
                    uid, cap, over_sent = int(cmd[1]), int(cmd[2]), False
                    by_session = cmd[0] == "watch-session"
                    peak = [0, 0, 0]
                    print("ok", flush=True)
                elif cmd == ["peak"]:
                    sample()
                    print(f"peak {peak[0]} {peak[1]} {peak[2]}", flush=True)
                elif cmd == ["now"]:
                    print(f"now {max(0, device() - base)}", flush=True)
                elif cmd == ["quit"]:
                    return 0
                else:
                    print(f"error unknown command {cmd!r}", flush=True)
                    return 1
    except Exception as e:
        print(f"error {type(e).__name__}: {e}", flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
