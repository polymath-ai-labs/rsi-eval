from contextlib import contextmanager
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from isolation import InfrastructureError

MAX_IDLE_VRAM_GIB = 1.5
LOADED_WARMUP_S = 2.5
MIN_LOADED_SM_CLOCK_FRAC = 0.80
MIN_LOADED_SM_CLOCK_BENIGN_FRAC = 0.60
LOADED_SAMPLE_INTERVAL_S = 0.10
NVML_CLOCK_SM = 1

# Canonical NVML clock event / throttle reason bitmasks (nvml.h ABI-frozen).
REASON_GPU_IDLE = 0x1
REASON_APPLICATIONS_CLOCKS_SETTING = 0x2
REASON_SW_POWER_CAP = 0x4
REASON_HW_SLOWDOWN = 0x8
REASON_SYNC_BOOST = 0x10
REASON_SW_THERMAL_SLOWDOWN = 0x20
REASON_HW_THERMAL_SLOWDOWN = 0x40
REASON_HW_POWER_BRAKE_SLOWDOWN = 0x80
REASON_DISPLAY_CLOCK_SETTING = 0x100

BENIGN_REASONS = (
    REASON_GPU_IDLE | REASON_APPLICATIONS_CLOCKS_SETTING | REASON_SW_POWER_CAP
    | REASON_SYNC_BOOST | REASON_DISPLAY_CLOCK_SETTING
)
BENIGN_CAP_REASONS = REASON_SW_POWER_CAP | REASON_APPLICATIONS_CLOCKS_SETTING
HARD_FAULT_REASONS = REASON_HW_THERMAL_SLOWDOWN | REASON_HW_POWER_BRAKE_SLOWDOWN
SUSTAINED_FAULT_REASONS = REASON_SW_THERMAL_SLOWDOWN | REASON_HW_SLOWDOWN


def _is_nvml_not_supported(pynvml_mod, exc):
    err_code = getattr(exc, "value", None)
    for cls_name, code_name in (
        ("NVMLError_NotSupported", "NVML_ERROR_NOT_SUPPORTED"),
        ("NVMLError_FunctionNotFound", "NVML_ERROR_FUNCTION_NOT_FOUND"),
    ):
        cls = getattr(pynvml_mod, cls_name, None)
        if cls is not None and isinstance(exc, cls):
            return True
        code = getattr(pynvml_mod, code_name, None)
        if err_code is not None and code is not None and err_code == code:
            return True
    msg = str(exc).lower()
    return "notsupported" in type(exc).__name__.lower() or "not supported" in msg or "function not found" in msg


def _handle_by_uuid(pynvml_mod, uuid_str):
    try:
        return pynvml_mod.nvmlDeviceGetHandleByUUID(uuid_str)
    except TypeError:
        return pynvml_mod.nvmlDeviceGetHandleByUUID(uuid_str.encode("ascii"))


def get_nvml_device_handle(pynvml_mod, cuda_visible_devices=None):
    """Resolve the NVML handle for the first visible GPU in CUDA_VISIBLE_DEVICES."""
    raw = os.environ.get("CUDA_VISIBLE_DEVICES") if cuda_visible_devices is None else cuda_visible_devices
    first = next((tok.strip() for tok in (raw or "").split(",") if tok.strip()), "")
    if not first:
        return pynvml_mod.nvmlDeviceGetHandleByIndex(0)
    if first.startswith(("GPU-", "MIG-")):
        return _handle_by_uuid(pynvml_mod, first)
    if first.isdigit():
        return pynvml_mod.nvmlDeviceGetHandleByIndex(int(first))
    try:
        return _handle_by_uuid(pynvml_mod, first)
    except Exception as exc:
        raise InfrastructureError(
            f"unable to resolve NVML handle for CUDA_VISIBLE_DEVICES={raw!r} (entry {first!r}): {exc}"
        ) from exc


@contextmanager
def nvml_device(cuda_visible_devices=None, pynvml_mod=None):
    """Initialize NVML, yield (pynvml_mod, handle) for the target GPU, and shut down cleanly."""
    if pynvml_mod is None:
        import pynvml as pynvml_mod
    pynvml_mod.nvmlInit()
    try:
        yield pynvml_mod, get_nvml_device_handle(pynvml_mod, cuda_visible_devices=cuda_visible_devices)
    finally:
        try:
            pynvml_mod.nvmlShutdown()
        except Exception:
            pass


def query_clock_event_reasons(pynvml_mod, handle):
    """Query current NVML clock event/throttle reasons; returns (bitmask, supported)."""
    for fn_name in ("nvmlDeviceGetCurrentClocksEventReasons", "nvmlDeviceGetCurrentClocksThrottleReasons"):
        fn = getattr(pynvml_mod, fn_name, None)
        if fn is None:
            continue
        try:
            return int(fn(handle)), True
        except Exception as exc:
            if not _is_nvml_not_supported(pynvml_mod, exc):
                raise
    return 0, False


class NVMLFaultMonitor:
    """10 Hz NVML fault state machine for active benchmark windows.

    Fails closed only on sustained hardware/thermal faults:
      - HwThermalSlowdown or HwPowerBrakeSlowdown for >= 2 consecutive 10 Hz samples, OR
      - SwThermalSlowdown or HwSlowdown on > 10% of active samples AND >= 5 samples.
    Ignores benign reasons (GpuIdle, ApplicationsClocksSetting, SwPowerCap, SyncBoost, DisplayClockSetting).
    """

    def __init__(self, _pynvml_mod=None):
        self.active_samples = self.consecutive_hard = self.max_consecutive_hard = 0
        self.hard_samples = self.sustained_samples = 0
        self.sw_thermal_samples = self.hw_slowdown_samples = 0
        self.hw_thermal_samples = self.hw_power_brake_samples = 0
        self.unsupported = False
        self.tripped_reason = None

    def reset_window_streak(self):
        self.consecutive_hard = 0

    def record(self, reasons):
        self.active_samples += 1
        effective = int(reasons) & ~BENIGN_REASONS
        if effective & HARD_FAULT_REASONS:
            self.hard_samples += 1
            self.hw_thermal_samples += bool(effective & REASON_HW_THERMAL_SLOWDOWN)
            self.hw_power_brake_samples += bool(effective & REASON_HW_POWER_BRAKE_SLOWDOWN)
            self.consecutive_hard += 1
            self.max_consecutive_hard = max(self.max_consecutive_hard, self.consecutive_hard)
            if self.consecutive_hard >= 2 and self.tripped_reason is None:
                self.tripped_reason = (
                    f"sustained GPU hardware fault during active benchmark window "
                    f"(HwThermalSlowdown={self.hw_thermal_samples}, "
                    f"HwPowerBrakeSlowdown={self.hw_power_brake_samples}, "
                    f"consecutive_10hz={self.consecutive_hard})"
                )
        else:
            self.consecutive_hard = 0
        if effective & SUSTAINED_FAULT_REASONS:
            self.sustained_samples += 1
            self.sw_thermal_samples += bool(effective & REASON_SW_THERMAL_SLOWDOWN)
            self.hw_slowdown_samples += bool(effective & REASON_HW_SLOWDOWN)

    def check(self):
        if self.tripped_reason is not None:
            return self.tripped_reason
        if self.active_samples > 0 and self.sustained_samples >= 5 and (self.sustained_samples / self.active_samples) > 0.10:
            frac = self.sustained_samples / self.active_samples
            self.tripped_reason = (
                f"sustained GPU thermal/hardware slowdown during active benchmark window: "
                f"{self.sustained_samples}/{self.active_samples} ({frac:.1%}) 10 Hz samples "
                f"(SwThermalSlowdown={self.sw_thermal_samples}, HwSlowdown={self.hw_slowdown_samples})"
            )
            return self.tripped_reason
        return None

    def summary(self):
        return {
            "active_samples": self.active_samples, "unsupported": self.unsupported,
            "max_consecutive_hard": self.max_consecutive_hard, "hard_samples": self.hard_samples,
            "sustained_samples": self.sustained_samples, "sw_thermal_samples": self.sw_thermal_samples,
            "hw_slowdown_samples": self.hw_slowdown_samples, "hw_thermal_samples": self.hw_thermal_samples,
            "hw_power_brake_samples": self.hw_power_brake_samples, "tripped_reason": self.check(),
        }


def _own_process_family(pid=None, proc_root=Path("/proc")):
    """Return PIDs of current process, its ancestors (excluding PID 1), and its descendants."""
    me = os.getpid() if pid is None else int(pid)
    ppid_of, children_of = {}, {}
    try:
        for entry in Path(proc_root).iterdir():
            if not entry.name.isdigit():
                continue
            try:
                raw = (entry / "stat").read_bytes()
                pp = int(raw[raw.rindex(b")") + 2:].split()[1])
            except (OSError, ValueError, IndexError):
                continue
            p = int(entry.name)
            ppid_of[p] = pp
            children_of.setdefault(pp, []).append(p)
    except OSError:
        return {me}
    allowed = {me}
    cur = ppid_of.get(me)
    while cur is not None and cur > 1 and cur not in allowed:
        allowed.add(cur)
        cur = ppid_of.get(cur)
    stack = [me]
    while stack:
        for child in children_of.get(stack.pop(), ()):
            if child not in allowed:
                allowed.add(child)
                stack.append(child)
    return allowed


def check_gpu_idle(pynvml_mod, handle, max_idle_vram_gib=MAX_IDLE_VRAM_GIB, allowed_pids=None):
    """Verify no foreign compute PIDs are active and idle VRAM is within max_idle_vram_gib."""
    allowed = _own_process_family() if allowed_pids is None else allowed_pids
    foreign_pids = []
    get_procs = getattr(pynvml_mod, "nvmlDeviceGetComputeRunningProcesses", None)
    if get_procs is not None:
        try:
            procs = get_procs(handle) or []
        except Exception as exc:
            if not _is_nvml_not_supported(pynvml_mod, exc):
                raise InfrastructureError(f"NVML compute process query failed: {exc}") from exc
            procs = []
        foreign_pids = sorted({int(p.pid) for p in procs if int(p.pid) not in allowed})
    if foreign_pids:
        raise InfrastructureError(f"GPU is not idle before benchmark: foreign compute PID(s) active on device: {foreign_pids}")
    info = pynvml_mod.nvmlDeviceGetMemoryInfo(handle)
    if type(info.used) is not int or info.used < 0:
        raise InfrastructureError("NVML returned invalid idle GPU memory usage")
    used_gib = info.used / (1024 ** 3)
    if used_gib > max_idle_vram_gib:
        raise InfrastructureError(
            f"GPU is not idle before benchmark: {used_gib:.2f} GiB VRAM already in use (limit {max_idle_vram_gib:.1f} GiB)"
        )
    return {"idle_vram_gib": used_gib, "foreign_pids": foreign_pids}


def check_gpu_loaded_clock(pynvml_mod, handle, duration_s=LOADED_WARMUP_S, min_clock_frac=MIN_LOADED_SM_CLOCK_FRAC,
                           min_clock_benign_frac=MIN_LOADED_SM_CLOCK_BENIGN_FRAC,
                           sample_interval_s=LOADED_SAMPLE_INTERVAL_S):
    """Run a loaded CUDA GEMM warmup and verify the steady-state SM clock floor via NVML."""
    import torch

    if not torch.cuda.is_available():
        raise InfrastructureError("CUDA is unavailable for pre-run GPU health check")
    max_sm = int(pynvml_mod.nvmlDeviceGetMaxClockInfo(handle, NVML_CLOCK_SM))
    if max_sm <= 0:
        raise InfrastructureError(f"NVML returned invalid max SM clock: {max_sm}")

    monitor = NVMLFaultMonitor()
    all_clocks, steady_clocks, benign_reasons_seen = [], [], 0
    a = b = c = None
    try:
        a = torch.randn((4096, 4096), device="cuda", dtype=torch.bfloat16)
        b = torch.randn((4096, 4096), device="cuda", dtype=torch.bfloat16)
        c = torch.empty((4096, 4096), device="cuda", dtype=torch.bfloat16)
        for _ in range(10):
            torch.matmul(a, b, out=c)
        torch.cuda.synchronize()
        start = time.monotonic()
        ramp_end, end, next_sample = start + min(0.5, duration_s * 0.25), start + duration_s, start
        while True:
            for _ in range(40):
                torch.matmul(a, b, out=c)
            now = time.monotonic()
            if now >= next_sample or not all_clocks:
                sm = int(pynvml_mod.nvmlDeviceGetClockInfo(handle, NVML_CLOCK_SM))
                all_clocks.append(sm)
                if now >= ramp_end:
                    steady_clocks.append(sm)
                    if not monitor.unsupported:
                        reasons, supported = query_clock_event_reasons(pynvml_mod, handle)
                        if supported:
                            benign_reasons_seen |= reasons & BENIGN_REASONS
                            monitor.record(reasons)
                        else:
                            monitor.unsupported = True
                next_sample = now + sample_interval_s
            torch.cuda.synchronize()
            if time.monotonic() >= end and all_clocks:
                break
    finally:
        del a, b, c
        try:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        except Exception:
            pass

    samples = steady_clocks or all_clocks
    observed_sm = statistics.median(samples)
    clock_ratio = observed_sm / max_sm
    fault_reason = monitor.check()
    if fault_reason is not None:
        raise InfrastructureError(
            f"GPU reported sustained hardware/thermal slowdown during pre-run loaded GEMM check: "
            f"{fault_reason} (observed_sm={observed_sm:.0f} MHz, max_sm={max_sm} MHz)"
        )
    benign_cap_active = (
        bool(benign_reasons_seen & BENIGN_CAP_REASONS)
        and monitor.sustained_samples == 0 and monitor.hard_samples == 0
    )
    effective_min_frac = min_clock_benign_frac if benign_cap_active else min_clock_frac
    floor_sm = effective_min_frac * max_sm
    if observed_sm < floor_sm:
        cap_note = " (benign cap active)" if benign_cap_active else ""
        raise InfrastructureError(
            f"GPU SM clock under load ({observed_sm:.0f} MHz, ratio={clock_ratio:.2f}) is below sanity floor "
            f"{floor_sm:.0f} MHz ({effective_min_frac:.2f} x {max_sm} MHz){cap_note}"
        )
    return {
        "max_sm_mhz": max_sm, "loaded_sm_mhz": observed_sm, "loaded_sm_clock_ratio": clock_ratio,
        "floor_sm_mhz": floor_sm, "benign_cap_active": benign_cap_active, "samples": len(samples),
        "benign_reasons_mask": benign_reasons_seen, "loaded_warmup_fault_monitor": monitor.summary(),
    }


def _run_gpu_health(duration_s, max_idle_vram_gib, min_clock_frac, min_clock_benign_frac):
    try:
        with nvml_device() as (pynvml_mod, handle):
            idle_info = check_gpu_idle(pynvml_mod, handle, max_idle_vram_gib=max_idle_vram_gib)
            clock_info = check_gpu_loaded_clock(
                pynvml_mod, handle, duration_s=duration_s,
                min_clock_frac=min_clock_frac, min_clock_benign_frac=min_clock_benign_frac,
            )
            return {"status": "ok", **idle_info, **clock_info}
    except InfrastructureError:
        raise
    except Exception as exc:
        raise InfrastructureError(f"pre-run GPU health check failed: {exc}") from exc


def check_gpu_health(duration_s=LOADED_WARMUP_S, max_idle_vram_gib=MAX_IDLE_VRAM_GIB,
                     min_clock_frac=MIN_LOADED_SM_CLOCK_FRAC,
                     min_clock_benign_frac=MIN_LOADED_SM_CLOCK_BENIGN_FRAC, env=None, timeout_s=None):
    """Run pre-run GPU health checks in a short-lived subprocess so the coordinator holds no CUDA context."""
    proc_timeout = max(60.0, float(duration_s) + 60.0) if timeout_s is None else float(timeout_s)
    cmd = [sys.executable, "-I", "-B", str(Path(__file__).resolve()),
           str(duration_s), str(max_idle_vram_gib), str(min_clock_frac), str(min_clock_benign_frac)]
    try:
        proc = subprocess.run(cmd, cwd=_HERE, env=dict(os.environ) if env is None else env,
                              timeout=proc_timeout, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    except subprocess.TimeoutExpired as exc:
        raise InfrastructureError(f"pre-run GPU health check timed out after {proc_timeout:.0f}s") from exc
    except Exception as exc:
        raise InfrastructureError(f"pre-run GPU health check subprocess failed: {exc}") from exc

    stdout = (proc.stdout or "").strip()
    payload = None
    for line in reversed(stdout.splitlines()):
        if line.strip().startswith("{"):
            try:
                payload = json.loads(line)
                break
            except ValueError:
                continue
    if proc.returncode != 0:
        if isinstance(payload, dict) and payload.get("error"):
            raise InfrastructureError(str(payload["error"]))
        detail = (proc.stderr or "").strip() or stdout or f"exit code {proc.returncode}"
        raise InfrastructureError(f"pre-run GPU health check failed: {detail}")
    if not isinstance(payload, dict) or payload.get("status") != "ok":
        raise InfrastructureError("pre-run GPU health check subprocess returned unexpected payload")
    return payload


if __name__ == "__main__":
    try:
        args = [float(a) for a in sys.argv[1:5]]
        defaults = (LOADED_WARMUP_S, MAX_IDLE_VRAM_GIB, MIN_LOADED_SM_CLOCK_FRAC, MIN_LOADED_SM_CLOCK_BENIGN_FRAC)
        res = _run_gpu_health(*(args + list(defaults[len(args):])))
    except Exception as exc:
        print(json.dumps({"error": str(exc)}), flush=True)
        sys.exit(1)
    print(json.dumps(res), flush=True)
