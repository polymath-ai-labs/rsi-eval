import json
import os
import select
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import gpuhealth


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


def main():
    try:
        import pynvml

        pynvml.nvmlInit()
        handle = gpuhealth.resolve_nvml_handle(pynvml)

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
                owner = uid_of(p.pid)
                if mem and (owner is None or uid in owner):
                    total += mem
            return total

        base = device()
        uid, cap, over_sent = None, None, False
        peak = [0, 0, 0]
        throttle = gpuhealth.ThrottleMonitor()
        throttle_active = False
        throttle_tick = 0
        throttle_sent = False

        def sample():
            nonlocal over_sent
            d = max(0, device() - base)
            p = processes(uid)
            c = max(d, p)
            peak[0], peak[1], peak[2] = max(peak[0], c), max(peak[1], d), max(peak[2], p)
            if cap is not None and c > cap and not over_sent:
                over_sent = True
                print(f"over {c}", flush=True)

        def sample_throttle(force=False):
            nonlocal throttle_tick, throttle_sent
            if not throttle_active or throttle.unsupported:
                return
            if force or (throttle_tick % 10 == 0):
                reasons = gpuhealth.read_clock_reasons(pynvml, handle)
                throttle.record(reasons)
                if throttle.hard_tripped_reason and not throttle_sent:
                    throttle_sent = True
                    print(f"throttle {throttle.hard_tripped_reason}", flush=True)
            if not force:
                throttle_tick += 1

        print(f"ready {base}", flush=True)
        buf = b""
        while True:
            ready, _, _ = select.select([0], [], [], 0.01)
            sample()
            if not ready:
                sample_throttle()
                continue
            data = os.read(0, 4096)
            if not data:
                return 0
            buf += data
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                cmd = line.decode(errors="replace").split()
                if cmd[:1] == ["watch"] and len(cmd) == 3:
                    uid, cap, over_sent = int(cmd[1]), int(cmd[2]), False
                    peak = [0, 0, 0]
                    throttle_active = False
                    throttle.reset()
                    throttle_tick = 0
                    throttle_sent = False
                    print("ok", flush=True)
                elif cmd == ["throttle_start"]:
                    throttle.reset()
                    throttle_active = True
                    throttle_tick = 1
                    throttle_sent = False
                    sample_throttle(force=True)
                    print("ok", flush=True)
                elif cmd == ["throttle_stop"]:
                    if throttle_active and throttle.samples == 0 and not throttle.unsupported:
                        sample_throttle(force=True)
                    throttle_active = False
                    print(f"throttle_status {json.dumps(throttle.summary())}", flush=True)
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
