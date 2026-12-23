import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import gpuhealth


def run_clock_check(duration_s=2.5, floor=0.80, benign_floor=0.60, sample_interval_s=0.10,
                    torch_mod=None, pynvml_mod=None):
    if torch_mod is None:
        import torch as torch_mod

    with gpuhealth.nvml_device(pynvml_mod=pynvml_mod) as (nvml, handle):
        max_mhz = int(nvml.nvmlDeviceGetMaxClockInfo(handle, gpuhealth.NVML_CLOCK_SM))
        if max_mhz <= 0:
            raise RuntimeError(f"invalid max SM clock from NVML: {max_mhz}")

        a = torch_mod.randn((4096, 4096), device="cuda", dtype=torch_mod.bfloat16)
        b = torch_mod.randn((4096, 4096), device="cuda", dtype=torch_mod.bfloat16)
        c = torch_mod.empty((4096, 4096), device="cuda", dtype=torch_mod.bfloat16)
        for _ in range(10):
            torch_mod.matmul(a, b, out=c)
        torch_mod.cuda.synchronize()

        mhz = []
        monitor = gpuhealth.ThrottleMonitor()
        combined_reasons = 0
        reasons_unsupported = False
        now = time.monotonic()
        end = now + duration_s
        next_sample = now
        while True:
            for _ in range(40):
                torch_mod.matmul(a, b, out=c)
            now = time.monotonic()
            if now >= next_sample or not mhz:
                mhz.append(int(nvml.nvmlDeviceGetClockInfo(handle, gpuhealth.NVML_CLOCK_SM)))
                if not reasons_unsupported:
                    r = gpuhealth.read_clock_reasons(nvml, handle)
                    if r is None:
                        reasons_unsupported = True
                    else:
                        combined_reasons |= r
                        monitor.record(r)
                next_sample = now + sample_interval_s
            torch_mod.cuda.synchronize()
            if time.monotonic() >= end and mhz:
                break

        med_mhz = statistics.median(mhz)
        ratio = med_mhz / max_mhz
        fault_mask = combined_reasons & gpuhealth.REAL_FAULT_REASONS
        benign_cap_mask = combined_reasons & gpuhealth.BENIGN_CAP_REASONS
        benign_cap_active = bool(benign_cap_mask) and not bool(fault_mask)
        ok = (not monitor.tripped) and (ratio >= floor or (benign_cap_active and ratio >= benign_floor))

        return {
            "ratio": ratio,
            "median_mhz": med_mhz,
            "mhz": mhz,
            "max_mhz": max_mhz,
            "floor": floor,
            "benign_floor": benign_floor,
            "samples": len(mhz),
            "reasons_unsupported": reasons_unsupported,
            "benign_cap_active": benign_cap_active,
            "benign_cap_reasons": gpuhealth.format_reasons(benign_cap_mask),
            "fault_reasons": gpuhealth.format_reasons(fault_mask),
            "throttle_tripped": monitor.tripped,
            "throttle_reason": monitor.trip_reason,
            "ok": ok,
        }


def main():
    duration_s = float(sys.argv[1]) if len(sys.argv) > 1 else 2.5
    floor = float(sys.argv[2]) if len(sys.argv) > 2 else 0.80
    benign_floor = float(sys.argv[3]) if len(sys.argv) > 3 else 0.60
    print(json.dumps(run_clock_check(duration_s=duration_s, floor=floor, benign_floor=benign_floor)))


if __name__ == "__main__":
    main()
