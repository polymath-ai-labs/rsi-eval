from contextlib import contextmanager
import os

GIB = 1 << 30
IDLE_VRAM_LIMIT_BYTES = int(1.5 * GIB)
NVML_CLOCK_SM = 1

# Canonical NVML clock event / throttle reason bitmasks (nvml.h ABI-frozen).
REASON_GPU_IDLE = 0x0000000000000001
REASON_APPLICATIONS_CLOCKS_SETTING = 0x0000000000000002
REASON_SW_POWER_CAP = 0x0000000000000004
REASON_HW_SLOWDOWN = 0x0000000000000008
REASON_SYNC_BOOST = 0x0000000000000010
REASON_SW_THERMAL_SLOWDOWN = 0x0000000000000020
REASON_HW_THERMAL_SLOWDOWN = 0x0000000000000040
REASON_HW_POWER_BRAKE_SLOWDOWN = 0x0000000000000080
REASON_DISPLAY_CLOCK_SETTING = 0x0000000000000100

BENIGN_REASONS = (
    REASON_GPU_IDLE
    | REASON_APPLICATIONS_CLOCKS_SETTING
    | REASON_SW_POWER_CAP
    | REASON_SYNC_BOOST
    | REASON_DISPLAY_CLOCK_SETTING
)
BENIGN_CAP_REASONS = REASON_SW_POWER_CAP | REASON_APPLICATIONS_CLOCKS_SETTING
HARD_FAULT_REASONS = REASON_HW_THERMAL_SLOWDOWN | REASON_HW_POWER_BRAKE_SLOWDOWN
SOFT_FAULT_REASONS = REASON_SW_THERMAL_SLOWDOWN | REASON_HW_SLOWDOWN
REAL_FAULT_REASONS = HARD_FAULT_REASONS | SOFT_FAULT_REASONS

REASON_NAMES = (
    (REASON_HW_THERMAL_SLOWDOWN, "HwThermalSlowdown"),
    (REASON_HW_POWER_BRAKE_SLOWDOWN, "HwPowerBrakeSlowdown"),
    (REASON_SW_THERMAL_SLOWDOWN, "SwThermalSlowdown"),
    (REASON_HW_SLOWDOWN, "HwSlowdown"),
    (REASON_SW_POWER_CAP, "SwPowerCap"),
    (REASON_APPLICATIONS_CLOCKS_SETTING, "ApplicationsClocksSetting"),
    (REASON_GPU_IDLE, "GpuIdle"),
    (REASON_SYNC_BOOST, "SyncBoost"),
    (REASON_DISPLAY_CLOCK_SETTING, "DisplayClockSetting"),
)


def format_reasons(mask):
    remaining = int(mask)
    if not remaining:
        return ""
    names = []
    for bit, name in REASON_NAMES:
        if remaining & bit:
            names.append(name)
            remaining &= ~bit
    if remaining:
        names.append(f"0x{remaining:x}")
    return ",".join(names)


def resolve_nvml_handle(pynvml_mod, cuda_visible_devices=None):
    """Resolve the target NVML device handle respecting CUDA_VISIBLE_DEVICES."""
    raw = os.environ.get("CUDA_VISIBLE_DEVICES") if cuda_visible_devices is None else cuda_visible_devices
    first = next((tok.strip() for tok in (raw or "").split(",") if tok.strip()), "")
    if not first:
        return pynvml_mod.nvmlDeviceGetHandleByIndex(0)
    if first.startswith(("GPU-", "MIG-")):
        try:
            return pynvml_mod.nvmlDeviceGetHandleByUUID(first)
        except TypeError:
            return pynvml_mod.nvmlDeviceGetHandleByUUID(first.encode("utf-8"))
    if first.isdigit():
        return pynvml_mod.nvmlDeviceGetHandleByIndex(int(first))
    raise ValueError(f"unsupported CUDA_VISIBLE_DEVICES entry: {first!r}")


@contextmanager
def nvml_device(cuda_visible_devices=None, pynvml_mod=None):
    """Initialize NVML, yield (pynvml_mod, handle) for the target GPU, and shut down cleanly."""
    if pynvml_mod is None:
        import pynvml as pynvml_mod
    pynvml_mod.nvmlInit()
    try:
        yield pynvml_mod, resolve_nvml_handle(pynvml_mod, cuda_visible_devices=cuda_visible_devices)
    finally:
        try:
            pynvml_mod.nvmlShutdown()
        except Exception:
            pass


def get_device_uuid(pynvml_mod, handle):
    uuid = pynvml_mod.nvmlDeviceGetUUID(handle)
    return uuid.decode("utf-8", errors="replace") if isinstance(uuid, bytes) else str(uuid)


def resolve_target_uuid(cuda_visible_devices=None, pynvml_mod=None):
    """Return the UUID of the target GPU (for passing to `nvidia-smi -i <uuid>`)."""
    with nvml_device(cuda_visible_devices=cuda_visible_devices, pynvml_mod=pynvml_mod) as (nvml, handle):
        return get_device_uuid(nvml, handle)


def _is_nvml_unsupported(pynvml_mod, exc):
    for attr in ("NVMLError_NotSupported", "NVMLError_FunctionNotFound"):
        cls = getattr(pynvml_mod, attr, None)
        if cls is not None and isinstance(exc, cls):
            return True
    err_code = getattr(exc, "value", None)
    for attr in ("NVML_ERROR_NOT_SUPPORTED", "NVML_ERROR_FUNCTION_NOT_FOUND"):
        code = getattr(pynvml_mod, attr, None)
        if err_code is not None and code is not None and err_code == code:
            return True
    msg = str(exc).lower()
    return "notsupported" in type(exc).__name__.lower() or "not supported" in msg or "function not found" in msg


def read_clock_reasons(pynvml_mod, handle):
    """Read NVML clock event/throttle reasons bitmask, or None if unsupported."""
    for fn_name in ("nvmlDeviceGetCurrentClocksEventReasons", "nvmlDeviceGetCurrentClocksThrottleReasons"):
        fn = getattr(pynvml_mod, fn_name, None)
        if fn is None:
            continue
        try:
            return int(fn(handle))
        except Exception as exc:
            if not _is_nvml_unsupported(pynvml_mod, exc):
                raise
    return None


def family_pids(pid=None, proc_root="/proc"):
    """Return current PID, parent/ancestors (excluding PID 1), and all child/descendant PIDs."""
    me = os.getpid() if pid is None else int(pid)
    ppid_of, children_of = {}, {}
    try:
        entries = os.listdir(proc_root)
    except OSError:
        return {me}
    for entry in entries:
        if not entry.isdigit():
            continue
        p = int(entry)
        try:
            with open(os.path.join(proc_root, entry, "status"), "rb") as f:
                raw = f.read()
        except OSError:
            continue
        for line in raw.split(b"\n"):
            if line.startswith(b"PPid:"):
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        pp = int(parts[1])
                    except ValueError:
                        break
                    ppid_of[p] = pp
                    children_of.setdefault(pp, []).append(p)
                break
    allowed = {me}
    cur = ppid_of.get(me)
    while cur is not None and cur > 1 and cur not in allowed:
        allowed.add(cur)
        cur = ppid_of.get(cur)
    stack = [me]
    while stack:
        node = stack.pop()
        for child in children_of.get(node, ()):
            if child not in allowed:
                allowed.add(child)
                stack.append(child)
    return allowed


def check_gpu_idle(pynvml_mod, handle, vram_limit_bytes=IDLE_VRAM_LIMIT_BYTES, allowed_pids=None, proc_root="/proc"):
    """Check that no foreign compute PIDs are active and idle VRAM is within vram_limit_bytes."""
    allowed = family_pids(proc_root=proc_root) if allowed_pids is None else {int(p) for p in allowed_pids}
    try:
        procs = pynvml_mod.nvmlDeviceGetComputeRunningProcesses(handle)
    except Exception as exc:
        if not _is_nvml_unsupported(pynvml_mod, exc):
            raise
        procs = []
    foreign_pids = sorted({int(p.pid) for p in procs if int(p.pid) not in allowed})
    used_bytes = int(pynvml_mod.nvmlDeviceGetMemoryInfo(handle).used)
    reasons = []
    if foreign_pids:
        reasons.append(f"foreign GPU compute processes active: {foreign_pids}")
    if used_bytes > vram_limit_bytes:
        reasons.append(
            f"idle GPU VRAM is {used_bytes / GIB:.2f} GiB, above the {vram_limit_bytes / GIB:.2f} GiB limit"
        )
    return {
        "ok": not reasons,
        "reason": "; ".join(reasons),
        "foreign_pids": foreign_pids,
        "used_bytes": used_bytes,
        "used_gib": round(used_bytes / GIB, 3),
        "vram_limit_bytes": int(vram_limit_bytes),
    }


class ThrottleMonitor:
    """10 Hz NVML fault monitor state machine for active measurement windows.

    Flags sustained real faults only:
      - HwThermalSlowdown or HwPowerBrakeSlowdown for >= 2 consecutive 10 Hz samples, OR
      - SwThermalSlowdown or HwSlowdown on > 10% of active samples AND >= 5 samples.
    Ignores benign flags (GpuIdle, ApplicationsClocksSetting, SwPowerCap, SyncBoost,
    DisplayClockSetting).
    """

    def __init__(self, hard_consec_min=2, soft_min_samples=5, soft_min_frac=0.10):
        self.hard_consec_min = hard_consec_min
        self.soft_min_samples = soft_min_samples
        self.soft_min_frac = soft_min_frac
        self.reset()

    def reset(self):
        self.samples = 0
        self.consec_hard = 0
        self.max_consec_hard = 0
        self.hard_samples = 0
        self.soft_samples = 0
        self.hard_tripped_reason = ""
        self.unsupported = False
        self.seen_fault_mask = 0
        self.seen_soft_mask = 0

    def record(self, reasons):
        """Record one 10 Hz NVML reasons sample. Returns trip_reason if tripped, else ''."""
        if reasons is None:
            self.unsupported = True
            return ""
        self.samples += 1
        fault_bits = int(reasons) & ~BENIGN_REASONS
        self.seen_fault_mask |= fault_bits

        if fault_bits & HARD_FAULT_REASONS:
            self.consec_hard += 1
            self.hard_samples += 1
            self.max_consec_hard = max(self.max_consec_hard, self.consec_hard)
            if self.consec_hard >= self.hard_consec_min and not self.hard_tripped_reason:
                names = format_reasons(fault_bits & HARD_FAULT_REASONS)
                self.hard_tripped_reason = f"{names} sustained for {self.consec_hard} consecutive 10 Hz samples"
        else:
            self.consec_hard = 0

        if fault_bits & SOFT_FAULT_REASONS:
            self.soft_samples += 1
            self.seen_soft_mask |= fault_bits & SOFT_FAULT_REASONS

        return self.trip_reason

    @property
    def soft_tripped_reason(self):
        if (
            self.samples > 0
            and self.soft_samples >= self.soft_min_samples
            and (self.soft_samples / self.samples) > self.soft_min_frac
        ):
            frac = self.soft_samples / self.samples
            return f"{format_reasons(self.seen_soft_mask)} on {self.soft_samples}/{self.samples} active 10 Hz samples ({frac:.1%})"
        return ""

    @property
    def trip_reason(self):
        return self.hard_tripped_reason or self.soft_tripped_reason

    @property
    def tripped(self):
        return bool(self.trip_reason)

    def summary(self):
        return {
            "tripped": self.tripped,
            "reason": self.trip_reason,
            "samples": self.samples,
            "hard_samples": self.hard_samples,
            "soft_samples": self.soft_samples,
            "max_consec_hard": self.max_consec_hard,
            "unsupported": self.unsupported,
            "fault_reasons": format_reasons(self.seen_fault_mask),
        }
