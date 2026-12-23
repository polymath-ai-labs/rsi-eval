import argparse
from contextlib import contextmanager, nullcontext
import fcntl
import json
import math
import os
from pathlib import Path
import random
import secrets
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time

from gpu_health import (NVMLFaultMonitor, check_gpu_health, get_nvml_device_handle,
                        nvml_device, query_clock_event_reasons)
from isolation import (CLOCK_TICKS, UID, Channel, InfrastructureError, SubmissionError,
                       WorkerDisconnectedError, check_cache_tree,
                       get_candidate_processes, get_candidate_threads,
                       kill_candidates, launch, lock_root_only, own_tree, purge_uid_tmp,
                       remove_tree, seal_readonly_tree, stage_incremental,
                       stage_submission, verify_integrity)
from scoring import (GAP_CEIL, NEAR_FRAC, SCORE_VERSION, SUITES,
                     aggregate_throughput, batch_measurement, median, per_token_correctness,
                     pooled_suite_correctness, speedup, validate_batch_tokens)
import pack_state

CACHE = Path("/var/tmp/qvd-val")
VERIFIER_OUTPUT = Path("/logs/verifier")
COORDINATOR_LOCK = Path("/run/qvd-validation.lock")
INCREMENTAL_NOTICE = "Incremental build; the final run builds from clean source. Use --clean to check."
SUITE_SEED = 0xea9187d227e65620c65285afde07fa66e3bff363654320c6a3f552f7e05ed346
SWEEP_SEED = 0x72903ad54a794e5fc218bed37b2521993163ddcd364d0b5e1678e928ef3f1543
TIMED_REPEATS = 3
MAX_NEW_TOKENS = 128
QUICK_TOKENS = 32
MEMORY_CEILING_GIB = 72.0
BATCH_SIZE_SWEEP = (1, 2, 3, 7, 13, 31)
BATCH_SIZE_SWEEP_SOURCE_SUITE = "batch-8-high"
TRUSTED_PYTHON = "/opt/trusted-venv/bin/python"
STARTER_SOURCE = Path(__file__).resolve().parents[1] / "starter"
STARTER_BUDGET_S = 5400
RUN_BUDGET_S = 13800
LOAD_CALL_LIMIT_S = 150
LOAD_QUIET_WINDOW_S = 1.0
LOAD_QUIET_MAX_CPU_S = 0.1
LOAD_QUIET_MAX_CPU_TICKS = math.floor(LOAD_QUIET_MAX_CPU_S * CLOCK_TICKS)
TRUSTED_PHASE_MARGIN_S = 240
MIN_FREE_DISK_GIB = 25
SENTINEL_SUITE = "batch-8-high"
STARTER_DRIFT_MAX_FRAC = 0.05
STARTER_DRIFT_RETRIES = 1


_startup_free_gib = {"value": None}
_run_clock = {"start": None, "starter": {}, "submission": {}, "phase": "infrastructure"}


def cleanup_errors(*steps):
    errors = []
    for name, action in steps:
        try:
            action()
        except Exception as exc:
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
    return errors


def finish_cleanup(*steps, check_integrity=False, established=False):
    established = established or isinstance(sys.exc_info()[1], SubmissionError)
    errors = cleanup_errors(*steps)
    if check_integrity:
        verify_integrity()
    if errors:
        message = "; ".join(errors)
        if not established:
            raise InfrastructureError(message)
        print(f"Cleanup after established submission failure: {message}", file=sys.stderr)


def reap_worker(proc):
    if proc is None:
        return
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        finish_cleanup(("signal worker", proc.kill), ("reap worker", lambda: proc.wait(timeout=60)))


def record_startup_free_disk(path):
    try:
        _startup_free_gib["value"] = shutil.disk_usage(path).free / 1024**3
    except OSError:
        _startup_free_gib["value"] = None


def require_free_disk(path):
    try:
        free_gib = shutil.disk_usage(path).free / 1024**3
    except OSError as exc:
        raise InfrastructureError(f"could not check free disk space at {path}: {exc}") from exc
    if free_gib >= MIN_FREE_DISK_GIB:
        return
    baseline = _startup_free_gib["value"]
    if baseline is None:
        raise InfrastructureError("shared disk is below the trusted phase minimum and its startup usage is unknown")
    if baseline - free_gib < 1.0:
        raise InfrastructureError(
            f"only {free_gib:.1f} GiB free on the shared disk, below the {MIN_FREE_DISK_GIB} "
            "GiB a trusted prefill/replay needs, and no lower than when this run started; "
            "this is a pre-existing host condition, not caused by the submission")
    candidate_gib = candidate_disk_gib(path)
    if free_gib + candidate_gib < MIN_FREE_DISK_GIB:
        raise InfrastructureError(
            f"only {free_gib:.1f} GiB free on the shared disk, below the {MIN_FREE_DISK_GIB} "
            f"GiB a trusted prefill/replay needs; the submission's own files hold only "
            f"{candidate_gib:.1f} GiB of it, so something else on the host used the rest")
    raise SubmissionError(
        f"only {free_gib:.1f} GiB free on the shared disk, below the "
        f"{MIN_FREE_DISK_GIB} GiB a trusted prefill/replay needs; "
        f"the submission's own files hold {candidate_gib:.1f} GiB of it")


def candidate_disk_gib(path):
    device = os.stat(path).st_dev
    seen = set()
    used = 0
    for top, dirs, files in os.walk("/"):
        for name in [*dirs, *files]:
            try:
                info = os.lstat(os.path.join(top, name))
            except OSError:
                continue
            if info.st_dev != device:
                if name in dirs:
                    dirs.remove(name)
                continue
            if info.st_uid == UID and (info.st_dev, info.st_ino) not in seen:
                seen.add((info.st_dev, info.st_ino))
                used += info.st_blocks * 512
    return used / 1024**3


def _record_peak_memory(detail, peak_gib):
    if peak_gib is None:
        return
    prev = detail.get("peak_gpu_memory_gib")
    if prev is None:
        prev = detail.get("peak_memory_gib")
    val = max(prev, peak_gib) if prev is not None else peak_gib
    detail["peak_gpu_memory_gib"] = val
    detail["peak_memory_gib"] = val


def _format_signal_name(sig):
    try:
        return signal.Signals(sig).name
    except ValueError:
        return f"signal {sig}"


def _worker_crash_error(proc, phase):
    rc = None
    if proc is not None:
        rc = proc.poll()
        if rc is None:
            try:
                rc = proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                rc = None
    if rc is None:
        return SubmissionError(f"candidate worker disconnected during {phase}; see candidate.log")
    if rc < 0:
        sig_name = _format_signal_name(-rc)
        return SubmissionError(
            f"candidate worker crashed with {sig_name} (exit {rc}) during {phase}; see candidate.log"
        )
    return SubmissionError(
        f"candidate worker exited unexpectedly (exit {rc}) during {phase}; see candidate.log"
    )


def out_of_time(message, deadline, candidate_phase=None):
    if candidate_phase is None:
        candidate_phase = (_run_clock.get("phase") == "candidate")
    if not candidate_phase:
        return InfrastructureError(message)
    start = _run_clock.get("start")
    if start is None:
        return InfrastructureError(message)
    now = time.monotonic()
    if now < deadline - TRUSTED_PHASE_MARGIN_S:
        return InfrastructureError(message)
    starter = _run_clock.get("starter") or {}
    submission = _run_clock.get("submission") or {}
    raw_excess = 0.0
    for job, calls in submission.items():
        if job not in starter:
            return InfrastructureError(message)
        baseline = starter[job]
        if calls.get("load") is not None and baseline.get("load") is not None:
            raw_excess += calls["load"] - baseline["load"]
        base_decodes = baseline.get("decodes") or []
        if base_decodes:
            raw_excess += sum(seconds - base_decodes[0] for seconds in calls.get("decodes", ()))
    excess = max(0.0, raw_excess)
    elapsed = max(0.0, min(now, deadline) - start)
    other = elapsed - excess
    if excess <= other:
        return InfrastructureError(message)
    budget = max(0.0, deadline - start)
    return SubmissionError(
        f"{message}; of the {elapsed:.0f}s the run had used of its {budget:.0f}s time budget, "
        f"{excess:.0f}s was time its load() and decode_batch() calls took beyond the unmodified starter's "
        f"time for the same batches on this machine, more than the {other:.0f}s everything "
        f"else in the run took"
    )


class MemorySampler:

    def __init__(self, interval=0.01, ceiling_gib=None, ceiling_error_cls=SubmissionError, fault_poll_stride=10):
        self.interval = interval
        self.ceiling_gib = ceiling_gib
        self.ceiling_error_cls = ceiling_error_cls
        self._fault_poll_stride = max(1, int(fault_poll_stride))
        self.peak_bytes = 0
        self._context_peak_bytes = 0
        self._sample_count = 0
        self._poll_error = None
        self._stop = threading.Event()
        self._thread = None
        self._handle = None
        self._depth = 0
        self._peak_depth = 0
        self._active_depth = 0
        self._active_tick = 0
        self._lock = threading.Lock()
        self.fault_monitor = NVMLFaultMonitor()

    @contextmanager
    def peak_window(self, reset_context_peak=False):
        with self._lock:
            if reset_context_peak:
                self._context_peak_bytes = 0
            self._peak_depth += 1
        try:
            yield
        finally:
            with self._lock:
                self._peak_depth = max(0, self._peak_depth - 1)

    @contextmanager
    def active_window(self):
        with self._lock:
            if self._active_depth == 0:
                self._active_tick = 0
                self.fault_monitor.reset_window_streak()
            self._active_depth += 1
        try:
            yield
        finally:
            with self._lock:
                self._active_depth = max(0, self._active_depth - 1)
                if self._active_depth == 0:
                    self._active_tick = 0
                    self.fault_monitor.reset_window_streak()

    def __enter__(self):
        with self._lock:
            self._depth += 1
            self._context_peak_bytes = 0
            if self._depth == 1:
                self._stop.clear()
                self._sample_count = 0
                self._poll_error = None
                self._active_tick = 0
                import pynvml
                initialized = False
                try:
                    pynvml.nvmlInit()
                    initialized = True
                    self._handle = get_nvml_device_handle(pynvml)
                    self._pynvml = pynvml
                    self.fault_monitor = NVMLFaultMonitor(pynvml)
                    self._thread = threading.Thread(target=self._poll, daemon=True)
                    self._thread.start()
                except Exception as exc:
                    self._depth = 0
                    if initialized:
                        cleanup_errors(("shut down NVML after failed start", pynvml.nvmlShutdown))
                    raise InfrastructureError(f"NVML initialization failed: {exc}") from exc
        return self

    def _poll(self):
        while not self._stop.is_set():
            try:
                info = self._pynvml.nvmlDeviceGetMemoryInfo(self._handle)
                if type(info.used) is not int or info.used < 0:
                    raise ValueError("NVML returned an invalid used-memory sample")
                with self._lock:
                    self._sample_count += 1
                    if self._peak_depth > 0:
                        self.peak_bytes = max(self.peak_bytes, info.used)
                        self._context_peak_bytes = max(self._context_peak_bytes, info.used)
                    do_fault_poll = False
                    if self._active_depth > 0:
                        self._active_tick += 1
                        if (self._active_tick - 1) % self._fault_poll_stride == 0 and not self.fault_monitor.unsupported:
                            do_fault_poll = True
                if do_fault_poll:
                    reasons, supported = query_clock_event_reasons(self._pynvml, self._handle)
                    with self._lock:
                        if self._active_depth > 0:
                            if supported:
                                self.fault_monitor.record(reasons)
                            else:
                                self.fault_monitor.unsupported = True
            except Exception as exc:
                if self._poll_error is None:
                    self._poll_error = exc
            time.sleep(self.interval)

    def __exit__(self, exc_type, exc, traceback):
        with self._lock:
            self._depth -= 1
            if self._depth > 0:
                return
            self._stop.set()
        errors = cleanup_errors(("join NVML sampler", self.join_poll))
        if self._handle is not None and (self._thread is None or not self._thread.is_alive()):
            errors.extend(cleanup_errors(("shut down NVML", self._pynvml.nvmlShutdown)))
        if self._poll_error is not None:
            errors.append(f"NVML memory polling failed: {self._poll_error}")
        elif self._sample_count == 0 or (exc is None and self.ceiling_gib is not None and not self.peak_bytes):
            errors.append("NVML memory polling produced no positive device usage sample")
        if isinstance(exc, SubmissionError):
            if errors:
                print(f"NVML after established submission failure: {'; '.join(errors)}", file=sys.stderr)
        else:
            if exc is None:
                self.check_faults()
                self.check_ceiling()
            if errors:
                raise InfrastructureError("; ".join(errors))

    def join_poll(self):
        if self._thread:
            self._thread.join(timeout=2)
            if self._thread.is_alive():
                raise InfrastructureError("NVML sampler did not stop")

    def check_faults(self):
        with self._lock:
            reason = self.fault_monitor.check()
        if reason is not None:
            raise InfrastructureError(reason)

    def summary(self):
        with self._lock:
            return self.fault_monitor.summary()

    def check_ceiling(self):
        if self.ceiling_gib is not None and self.peak_gib > self.ceiling_gib:
            raise self.ceiling_error_cls(f"peak GPU memory {self.peak_gib:.2f} GiB exceeds the "
                                         f"{self.ceiling_gib} GiB ceiling (instruction.md Constraints)")

    @property
    def peak_gib(self):
        with self._lock:
            return self.peak_bytes / (1024 ** 3)

    @property
    def context_peak_gib(self):
        with self._lock:
            return self._context_peak_bytes / (1024 ** 3)


def parse_args(argv=None, root=None):
    root = Path(root or Path(__file__).resolve().parents[1]).resolve()
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description="Validate qwen25vl-concurrent-decode sources.",
                                     epilog=INCREMENTAL_NOTICE)
    parser.add_argument("mode", nargs="?", choices=("quick", "timing", "full"), default="full")
    parser.add_argument("--clean", action="store_true", help="rebuild from clean submitted source")
    parser.add_argument("--suites", default="all", help="all or comma-separated suite names (timing mode)")
    parser.add_argument("--telemetry", action="store_true", help="opt-in kernel profiling after measurement")
    parser.add_argument("--submission", default="/workspace/submission", help="candidate source bundle")
    parser.add_argument("--output", help="results directory; diagnostics cannot use /logs/verifier")
    strict = root == Path("/tests") or Path("/tests") in root.parents
    if strict and argv:
        parser.error("this invocation path does not accept options")
    args = parser.parse_args(argv)
    names = set(args.suites.split(",")) if args.suites != "all" else set(SUITES)
    if not names <= set(SUITES):
        parser.error(f"unknown suite; choose from {SUITES}")
    if args.mode != "timing" and args.suites != "all":
        parser.error("--suites requires timing mode")
    args.suite_names = (SUITES[:1] if args.mode == "quick" else
                        [n for n in SUITES if n in names])
    args.correctness_names = [] if args.mode == "timing" else args.suite_names
    args.scope = "full" if args.mode == "full" else "partial"
    args.max_new_tokens = QUICK_TOKENS if args.mode == "quick" else MAX_NEW_TOKENS
    args.output = str(Path(args.output or (str(VERIFIER_OUTPUT) if args.scope == "full" else
                      f"/workspace/check/runs/{time.time_ns()}-{secrets.token_hex(4)}")).resolve())
    try:
        validate_output(Path(args.output), Path(args.submission), root, args.scope)
    except ValueError as exc:
        parser.error(str(exc))
    args.clean = args.clean or strict
    args.strict = strict
    return args


def validate_output(out, submission, root, scope):
    out, submission, root = out.resolve(), submission.resolve(), root.resolve()
    verifier_dir = VERIFIER_OUTPUT.resolve()
    if scope == "partial" and (out == verifier_dir or verifier_dir in out.parents or out in verifier_dir.parents):
        raise ValueError("partial output must not overlap /logs/verifier")
    for protected in (submission, CACHE.resolve(), root):
        if out == protected or out in protected.parents or (protected != root and protected in out.parents):
            raise ValueError("output must not overlap submission, cache, or harness sources")


def failed_parse_output(argv, root):
    parser = argparse.ArgumentParser(add_help=False, exit_on_error=False)
    parser.add_argument("--output")
    parser.add_argument("--submission", default="/workspace/submission")
    if root == Path("/tests") or Path("/tests") in root.parents:
        return VERIFIER_OUTPUT
    try:
        options, _ = parser.parse_known_args(argv)
        out = Path(options.output) if options.output else VERIFIER_OUTPUT
        validate_output(out, Path(options.submission), root, "full")
        return out
    except (ValueError, argparse.ArgumentError, SystemExit):
        return VERIFIER_OUTPUT


def write_json(path, obj):
    fd, name = tempfile.mkstemp(dir=path.parent)
    temp = Path(name)
    try:
        with os.fdopen(fd, "w") as stream:
            stream.write(json.dumps(obj, indent=2, allow_nan=False) + "\n")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def prepare_output(out):
    if out == VERIFIER_OUTPUT and out.is_symlink():
        raise InfrastructureError("verifier output must not be a symlink")
    out = out.resolve()
    for path in reversed([out, *out.parents]):
        if not path.exists():
            path.mkdir(mode=0o700)
        info = path.stat()
        if info.st_uid == UID:
            raise InfrastructureError("output path is owned by the candidate UID")
        if path == out == VERIFIER_OUTPUT and path.is_dir() and (info.st_uid != 0 or info.st_mode & 0o022):
            os.chown(out, 0, 0)
            out.chmod(0o700)
            for entry in out.iterdir():
                link = entry.lstat()
                if entry.name == "test-stdout.txt" and stat.S_ISREG(link.st_mode) and link.st_nlink == 1:
                    continue
                if entry.is_dir() and not entry.is_symlink():
                    shutil.rmtree(entry)
                else:
                    entry.unlink()
            info = out.stat()
        if (info.st_uid != 0 or not path.is_dir() or
                (info.st_mode & 0o022 and (path == out or not info.st_mode & 0o1000))):
            raise InfrastructureError("output and its parents must be protected root-owned directories")
    out.chmod(0o700)
    return out


def _triton_libcuda_path(ld_library_path):
    for directory in ld_library_path.split(":") + [
            "/usr/local/nvidia/lib64", "/usr/local/nvidia/lib",
            "/usr/lib/x86_64-linux-gnu", "/usr/lib/wsl/lib"]:
        if directory and os.path.exists(os.path.join(directory, "libcuda.so.1")):
            return directory
    return None


def clean_env():
    ld_library_path = "/usr/local/nvidia/lib:/usr/local/nvidia/lib64"
    env = {"PATH": "/opt/venv/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
           "LANG": "C.UTF-8", "HOME": "/root", "PYTHONNOUSERSITE": "1",
           "HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
           "MODEL_DIR": "/workspace/models/qwen2.5-vl-7b",
           "TORCH_CUDA_ARCH_LIST": "9.0", "MAX_JOBS": "8",
           "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "LD_LIBRARY_PATH": ld_library_path}
    for name in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "NVIDIA_DRIVER_CAPABILITIES"):
        if name in os.environ:
            env[name] = os.environ[name]
    libcuda_dir = _triton_libcuda_path(ld_library_path)
    if libcuda_dir:
        env["TRITON_LIBCUDA_PATH"] = libcuda_dir
    return env


def load_pool(root, suite_name):
    return json.loads((root / "data" / "heldout" / "suites" / f"{suite_name}.json").read_text())


def sample_batch(pool, suite_name, rng, used):
    available = [i for i in range(len(pool["requests"])) if i not in used]
    size = pool["batch_size"]
    if len(available) < size:
        raise InfrastructureError(f"suite pool for {suite_name} is too small for another distinct batch")
    chosen = rng.sample(available, size)
    used.update(chosen)
    return [pool["requests"][i] for i in chosen]


def run_prefill(root, requests, folder, deadline, out, log_name):
    remaining = deadline - time.monotonic()
    if remaining < TRUSTED_PHASE_MARGIN_S:
        raise out_of_time(
            f"only {remaining:.1f}s remained of the shared deadline before trusted prefill "
            "could run", deadline)
    require_free_disk(folder)
    spec_path = folder / "requests.json"
    spec_path.write_text(json.dumps({"requests": requests}))
    spec_path.chmod(0o600)
    destination = folder / "states.pt"
    try:
        with (out / log_name).open("ab") as log:
            rc = subprocess.run([TRUSTED_PYTHON, "-I", str(root / "harness" / "prefill.py"),
                 "--model-dir", os.environ.get("MODEL_DIR", "/workspace/models/qwen2.5-vl-7b"),
                 "--requests", str(spec_path), "--output", str(destination)],
                 cwd=root / "data" / "heldout", env=clean_env(), stdout=log, stderr=log,
                 timeout=max(1, deadline - time.monotonic())).returncode
        if rc or not destination.is_file():
            raise InfrastructureError(f"trusted prefill failed; see {log_name}")
        destination.chmod(0o600)
        return destination
    except subprocess.TimeoutExpired as exc:
        raise out_of_time("shared deadline expired during trusted prefill", deadline) from exc
    except Exception as exc:
        if isinstance(exc, (InfrastructureError, SubmissionError)):
            raise
        raise InfrastructureError(f"trusted prefill failed: {exc}") from exc
    finally:
        finish_cleanup(("remove prefill request", lambda: spec_path.unlink(missing_ok=True)))


def _candidate_over_reserved(bytes_needed):
    try:
        with nvml_device() as (pynvml, handle):
            info = pynvml.nvmlDeviceGetMemoryInfo(handle)
    except Exception:
        return False, None
    return (info.total - info.used) < bytes_needed, info.used


def _rpc_decode(channel, send_fn, header, max_new_tokens, n_requests, vocab, request_id,
                calls=None, proc=None, memory=None, trusted_worker=False):
    remaining = max(0.0, channel.deadline - time.monotonic())
    t0 = time.perf_counter()
    with (memory.active_window() if memory is not None else nullcontext()):
        try:
            send_fn()
            reply = channel.receive()
        except TimeoutError as exc:
            if calls is not None:
                calls["decodes"].append(min(remaining, time.perf_counter() - t0))
            raise out_of_time("shared deadline expired during decode_batch", channel.deadline) from exc
        except WorkerDisconnectedError as exc:
            raise _worker_crash_error(proc, "decode_batch()") from exc
    elapsed = time.perf_counter() - t0
    tokens = checked_tokens(reply, header, n_requests, max_new_tokens, vocab, request_id,
                            trusted_worker=trusted_worker)
    return tokens, elapsed, reply.get("profile")


def handoff_vmm(channel, header, flat_cpu_bytes, max_new_tokens, n_requests, vocab, request_id,
                want_profile=False, calls=None, proc=None, memory=None, trusted_worker=False):
    import torch
    import vmm
    if not torch.cuda.is_initialized():
        torch.cuda.init()
    try:
        mapping = vmm.allocate(header["total_bytes"])
    except Exception as exc:
        over_reserved, used = _candidate_over_reserved(header["total_bytes"])
        if over_reserved:
            raise SubmissionError(
                f"load() left {used / 2**30:.1f} GiB of GPU memory reserved, leaving too little "
                f"room to stage this batch's {header['total_bytes'] / 2**30:.2f} GiB of states; "
                f"peak GPU memory must stay below {MEMORY_CEILING_GIB} GiB (instruction.md "
                f"Constraints)") from exc
        raise InfrastructureError(f"CUDA VMM allocation failed: {exc}") from exc
    try:
        try:
            flat_gpu = torch.as_tensor(mapping, device="cuda")
            flat_gpu[:header["total_bytes"]].copy_(flat_cpu_bytes)
            torch.cuda.synchronize()
        except Exception as exc:
            raise InfrastructureError(f"CUDA memory copy failed: {exc}") from exc
        try:
            fd = mapping.export_fd()
        except Exception as exc:
            raise InfrastructureError(f"CUDA VMM handle export failed: {exc}") from exc
        cmd = {"op": "decode_vmm", "id": request_id, "max_new_tokens": max_new_tokens,
               "header": {**header, "mapped_bytes": mapping.size}}
        if want_profile:
            cmd["profile"] = True

        def _send():
            try:
                channel.send_fds(cmd, [fd])
            finally:
                finish_cleanup(("close exported GPU handle", lambda: os.close(fd)))

        return _rpc_decode(channel, _send, header, max_new_tokens, n_requests, vocab, request_id,
                           calls=calls, proc=proc, memory=memory, trusted_worker=trusted_worker)
    finally:
        finish_cleanup(("CUDA VMM release", mapping.release))


def handoff_file(channel, header, per_request_layers, folder, max_new_tokens, n_requests, vocab, request_id,
                 want_profile=False, calls=None, proc=None, memory=None, trusted_worker=False):
    import torch
    state_folder = Path(tempfile.mkdtemp(prefix="qvd-handoff-"))
    state_folder.chmod(0o700)
    try:
        blob_path = state_folder / "batch_state.pt"
        try:
            torch.save({"requests": [{"layers": layers} for layers in per_request_layers]}, blob_path)
        except Exception as exc:
            raise InfrastructureError(f"failed to save fallback state: {exc}") from exc
        blob_path.chmod(0o444)
        cmd = {"op": "decode_file", "id": request_id, "max_new_tokens": max_new_tokens,
               "path": str(blob_path), "header": header}
        if want_profile:
            cmd["profile"] = True

        def _send():
            state_folder.chmod(0o755)
            channel.send(cmd)

        return _rpc_decode(channel, _send, header, max_new_tokens, n_requests, vocab, request_id,
                           calls=calls, proc=proc, memory=memory, trusted_worker=trusted_worker)
    finally:
        finish_cleanup(("remove fallback state", lambda: remove_tree(state_folder)))


def checked_tokens(reply, header, n_requests, max_new_tokens, vocab, request_id, trusted_worker=False):
    if reply == {"candidate_failure": "decode", "id": request_id}:
        raise SubmissionError("decode_batch() raised a candidate API error; see candidate.log")
    if reply == {"candidate_failure": "output", "id": request_id}:
        raise SubmissionError("decode_batch() returned an invalid token payload; see candidate.log")
    if isinstance(reply, dict) and "infra_failure" in reply and reply.get("id") == request_id:
        err = str(reply.get("error") or "")
        if not trusted_worker:
            raise SubmissionError(
                f"candidate worker reported post-load {reply['infra_failure']} failure: {err}"
            )
        raise InfrastructureError(f"worker {reply['infra_failure']} failed: {err}")
    if not ({"id", "tokens"} <= set(reply) <= {"id", "tokens", "profile"}) or type(reply["id"]) is not int or reply["id"] != request_id:
        raise SubmissionError("out-of-order or malformed candidate reply")
    first_tokens = [r["first_token"] for r in header["requests"]]
    try:
        return validate_batch_tokens(reply["tokens"], n_requests, max_new_tokens, vocab, first_tokens)
    except ValueError as exc:
        raise SubmissionError(f"candidate output invalid: {exc}") from exc


def load_worker(channel, deadline, started, calls, proc=None):
    phase = "starting"
    try:
        if channel.receive() != {"loading": True}:
            raise InfrastructureError("worker did not acknowledge starting load()")
        phase = "loading"
        reply = channel.receive()
        if reply == {"candidate_failure": "load", "id": None}:
            raise SubmissionError("import or load() raised a candidate API error; see candidate.log")
        if reply != {"loaded": True}:
            raise SubmissionError("candidate failed load() handshake")
        phase = "synchronizing"
        sync_reply = channel.receive()
        if sync_reply == {"candidate_failure": "load", "id": None}:
            raise SubmissionError("load() CUDA synchronization raised a candidate error; see candidate.log")
        if sync_reply != {"ready": True}:
            raise SubmissionError("candidate failed post-load synchronization handshake")
    except TimeoutError as exc:
        if phase == "starting" and channel.deadline < deadline:
            raise InfrastructureError("worker deadline expired while starting; see candidate.log") from exc
        if channel.deadline < deadline:
            raise SubmissionError(f"load() did not complete within {LOAD_CALL_LIMIT_S}s ({phase})") from exc
        if calls is not None:
            calls["load"] = max(0.0, min(deadline, time.monotonic()) - started)
        raise out_of_time(f"shared deadline expired during load() ({phase})", deadline) from exc
    except WorkerDisconnectedError as exc:
        if phase == "starting":
            raise InfrastructureError("worker exited before starting load(); see candidate.log") from exc
        raise _worker_crash_error(proc, f"load() ({phase})") from exc


def build_submission(work, env, out, deadline):
    parent, child = socket.socketpair()
    proc = None
    running = False
    try:
        started = time.monotonic()
        channel = Channel(parent, min(deadline, started + 1800))
        with (out / "build.log").open("w") as log:
            proc = launch([sys.executable, "-I", "-u", "/opt/qvd/worker.py", str(child.fileno()), "--build"],
                          work / "vlm_decode", env, log, (child.fileno(),))
        child.close()
        if channel.receive() != {"building": True}:
            raise InfrastructureError("build worker did not acknowledge starting build.sh")
        running = True
        reply = channel.receive()
        status = reply.get("build_status")
        if set(reply) != {"build_status"} or type(status) is not int:
            raise InfrastructureError("build worker did not report an integer build status; see build.log")
        if status == 126:
            raise SubmissionError("source build failed with exit code 126 (command not executable); see build.log")
        if status == 127:
            raise SubmissionError("source build failed with exit code 127 (command not found); see build.log")
        if status < 0:
            sig_name = _format_signal_name(-status)
            raise SubmissionError(f"source build killed by {sig_name} (status {status}); see build.log")
        if status:
            raise SubmissionError(f"source build failed with exit code {status}; see build.log")
    except TimeoutError as exc:
        if not running:
            raise InfrastructureError("build worker deadline expired before script launch; see build.log") from exc
        if channel.deadline == deadline:
            raise out_of_time("shared deadline expired during the build", deadline, candidate_phase=True) from exc
        raise SubmissionError("source build exceeded its 1800s budget; see build.log") from exc
    except WorkerDisconnectedError as exc:
        if not running:
            raise InfrastructureError("build worker disconnected before launching build.sh; see build.log") from exc
        raise _worker_crash_error(proc, "build.sh") from exc
    finally:
        finish_cleanup(("close build coordinator channel", parent.close),
                       ("close build worker channel", child.close),
                       ("stop build processes", kill_candidates),
                       ("reap build worker", lambda: reap_worker(proc)))


def run_one_batch(root, work, env, out, deadline, vocab, requests, use_vmm, memory, request_id,
                   max_new_tokens=MAX_NEW_TOKENS, check_determinism=False, want_profile=False,
                   calls=None, trusted_worker=False):
    kill_candidates()
    verify_integrity()
    folder = Path(tempfile.mkdtemp(prefix="qvd-state-"))
    folder.chmod(0o700)
    try:
        states_path = run_prefill(root, requests, folder, deadline, out, "prefill.log")
        try:
            import torch
            blob = torch.load(states_path, map_location="cpu", weights_only=True, mmap=True)
            per_request_layers = [r["layers"] for r in blob["requests"]]
            rope_offsets = [r["rope_offset"] for r in blob["requests"]]
            first_tokens = [r["first_token"] for r in blob["requests"]]
        except Exception as exc:
            raise InfrastructureError(f"failed to load prefill state: {exc}") from exc

        with memory, memory.peak_window(reset_context_peak=True):
            parent, child = socket.socketpair()
            proc = None
            home_tmp = None
            try:
                home_tmp = tempfile.mkdtemp(prefix="qvd-request-")
                home = Path(home_tmp)
                own_tree(home)
                request_env = dict(env, HOME=str(home), TMPDIR=str(home),
                                   TORCH_EXTENSIONS_DIR=str(home / "extensions"), CUDA_CACHE_PATH=str(home / "cuda"))
                with (out / "candidate.log").open("ab") as log:
                    proc = launch([sys.executable, "-I", "-u", "/opt/qvd/worker.py", str(child.fileno())],
                                  work, request_env, log, (child.fileno(),))
                child.close()
                load_call_start = time.monotonic()
                load_deadline = min(deadline, load_call_start + LOAD_CALL_LIMIT_S)
                try:
                    load_worker(Channel(parent, load_deadline), deadline, load_call_start, calls, proc=proc)
                    load_elapsed = time.monotonic() - load_call_start
                finally:
                    def log_load():
                        with (out / "load-timing.log").open("a") as timing_log:
                            timing_log.write(f"TIMING load(): {time.monotonic() - load_call_start:.3f}s\n")

                    finish_cleanup(("record load timing", log_load))
                if calls is not None:
                    calls["load"] = load_elapsed
                channel = Channel(parent, deadline)
                _CUDA_THREAD_HEADROOM = 4
                pids, threads_per_pid = get_candidate_processes()
                if any(p != proc.pid for p in pids):
                    extra = [p for p in pids if p != proc.pid]
                    raise SubmissionError(f"load() left background process(es) running: {extra}")
                worker_threads = threads_per_pid.get(proc.pid, 0)
                if worker_threads > 1 + _CUDA_THREAD_HEADROOM:
                    raise SubmissionError(f"load() left {worker_threads - 1 - _CUDA_THREAD_HEADROOM} unexpected "
                                          f"thread(s) running (saw {worker_threads}, expected ≤{1 + _CUDA_THREAD_HEADROOM})")
                cpu_before = {tid: cpu for tid, _, cpu in get_candidate_threads(proc.pid)}
                time.sleep(LOAD_QUIET_WINDOW_S)
                running_threads = [f"{tid}:{comm} used {(cpu - cpu_before.get(tid, 0)) / CLOCK_TICKS:.2f}s CPU in {LOAD_QUIET_WINDOW_S:.0f}s"
                                   for tid, comm, cpu in get_candidate_threads(proc.pid)
                                   if tid != proc.pid and cpu - cpu_before.get(tid, 0) > LOAD_QUIET_MAX_CPU_TICKS]
                if running_threads:
                    raise SubmissionError(f"load() left thread(s) actively running: {running_threads}")

                cfg = {"num_layers": len(per_request_layers[0]), "kv_heads": per_request_layers[0][0][0].shape[1],
                       "head_dim": per_request_layers[0][0][0].shape[3]}
                try:
                    header, total_bytes = pack_state.plan(per_request_layers, rope_offsets, first_tokens,
                                                           cfg["num_layers"], cfg["kv_heads"], cfg["head_dim"])
                except Exception as exc:
                    raise InfrastructureError(f"state planning failed: {exc}") from exc
                flat_cpu = None
                if use_vmm:
                    try:
                        flat_cpu = torch.zeros(total_bytes, dtype=torch.uint8)
                        pack_state.pack(flat_cpu, header, per_request_layers)
                    except Exception as exc:
                        raise InfrastructureError(f"state packing failed: {exc}") from exc

                def _handoff(want_profile=False, track_calls=True):
                    c = calls if track_calls else None
                    if use_vmm:
                        return handoff_vmm(channel, header, flat_cpu, max_new_tokens, len(requests), vocab,
                                           request_id, want_profile=want_profile, calls=c, proc=proc,
                                           memory=memory, trusted_worker=trusted_worker)
                    return handoff_file(channel, header, per_request_layers, folder, max_new_tokens,
                                        len(requests), vocab, request_id, want_profile=want_profile,
                                        calls=c, proc=proc, memory=memory, trusted_worker=trusted_worker)

                tokens, elapsed, _ = _handoff()
                if calls is not None:
                    calls["decodes"].append(elapsed)
                determinism = None
                if check_determinism:
                    tokens2, elapsed2, _ = _handoff()
                    if calls is not None:
                        calls["decodes"].append(elapsed2)
                    determinism = {"matched": tokens2 == tokens}
                profile_data = _handoff(want_profile=True, track_calls=False)[2] if want_profile else None
                return tokens, elapsed, first_tokens, determinism, profile_data
            finally:
                cleanup_steps = [
                    ("close coordinator channel", parent.close),
                    ("close worker channel", child.close),
                    ("stop candidate processes", kill_candidates),
                    ("reap worker", lambda: reap_worker(proc)),
                    ("remove worker scratch", lambda: remove_tree(home_tmp) if home_tmp else None),
                ]
                if not trusted_worker:
                    cleanup_steps.append(
                        ("purge candidate temp files", lambda: purge_uid_tmp(protected=(CACHE.resolve(),)))
                    )
                finish_cleanup(*cleanup_steps, check_integrity=True)
    finally:
        finish_cleanup(("remove prefill scratch", lambda: remove_tree(folder)))


def reject_fidelity(detail, fidelity, message):
    detail.update(correctness="failed", near_tie_fraction_max=fidelity["near_fraction"], max_gap=fidelity["max_gap"])
    raise SubmissionError(message)


def benchmark(root, work, env, out, detail, deadline, vocab, suite_names, telemetry, check_fidelity, use_vmm,
              max_new_tokens=MAX_NEW_TOKENS, ledger=None, memory=None, trusted_worker=False):
    result = {"protocol": SCORE_VERSION, "per_suite": {}, "throughput_tok_s": None,
             "determinism": None, "in_progress": None}
    # Restart the same request stream for the starter and submission.
    rng = random.Random(SUITE_SEED)
    write_json(out / "timings.json", result)
    request_id = 1
    medians = {}
    if memory is None:
        memory = MemorySampler(ceiling_gib=MEMORY_CEILING_GIB)
    is_quick = detail.get("mode") == "quick"
    latest_profile = None
    n_repeats = 1 if is_quick else TIMED_REPEATS
    for suite_name in suite_names:
        pool = load_pool(root, suite_name)
        used = set()
        rates, batch_records, suite_fidelity_rows = [], [], []
        suite_peak_gib = 0.0
        if not is_quick:
            warmup_requests = sample_batch(pool, suite_name, rng, used)
            result["in_progress"] = {"suite": suite_name, "repeat": 0, "request_id": request_id,
                                     "requests": warmup_requests}
            write_json(out / "timings.json", result)
            calls = {"load": None, "decodes": []}
            if ledger is not None:
                ledger[(suite_name, 0)] = calls
            run_one_batch(root, work, env, out, deadline, vocab, warmup_requests, use_vmm, memory, request_id,
                          max_new_tokens, calls=calls, trusted_worker=trusted_worker)
            memory.check_faults()
            memory.check_ceiling()
            suite_peak_gib = memory.context_peak_gib
            request_id += 1
        for repeat in range(n_repeats):
            requests = sample_batch(pool, suite_name, rng, used)
            result["in_progress"] = {"suite": suite_name, "repeat": repeat + 1, "request_id": request_id,
                                     "requests": requests}
            write_json(out / "timings.json", result)
            want_determinism = check_fidelity and result["determinism"] is None
            want_profile = telemetry and repeat == (n_repeats - 1)
            calls = {"load": None, "decodes": []}
            if ledger is not None:
                ledger[(suite_name, repeat + 1)] = calls
            tokens, elapsed, _, determinism, prof = run_one_batch(
                root, work, env, out, deadline, vocab, requests, use_vmm, memory, request_id,
                max_new_tokens, want_determinism, want_profile=want_profile, calls=calls,
                trusted_worker=trusted_worker)
            memory.check_faults()
            memory.check_ceiling()
            if prof is not None:
                latest_profile = prof
            suite_peak_gib = max(suite_peak_gib, memory.context_peak_gib)
            if determinism is not None:
                result["determinism"] = determinism
                detail["determinism"] = determinism
                write_json(out / "timings.json", result)
            request_id += 1
            result["in_progress"] = None
            measurement = batch_measurement(sum(len(t) for t in tokens), elapsed)
            rates.append(measurement["throughput_tok_s"])
            batch_records.append({"repeat": repeat + 1, **measurement, "tokens": tokens, "requests": requests})
            if check_fidelity:
                rows = batch_fidelity_rows(root, requests, tokens, env, out, deadline)
                if not is_quick:
                    repeat_fidelity = pooled_suite_correctness(rows)
                    if any(not row["passed"] for row in rows) or not repeat_fidelity["passed"]:
                        reject_fidelity(detail, repeat_fidelity, f"{suite_name}: token fidelity failed")
                suite_fidelity_rows.extend(rows)
        suite_median = median(rates)
        medians[suite_name] = suite_median
        suite_entry = {"median_tok_s": suite_median, "batches": batch_records,
                       "peak_memory_gib": suite_peak_gib}
        if check_fidelity:
            fidelity = pooled_suite_correctness(suite_fidelity_rows)
            suite_entry["fidelity"] = fidelity
            if not fidelity["passed"]:
                reject_fidelity(detail, fidelity, f"{suite_name}: token fidelity failed")
        result["per_suite"][suite_name] = suite_entry
        write_json(out / "timings.json", result)
    if set(suite_names) == set(SUITES):
        result["throughput_tok_s"] = aggregate_throughput(medians)
    _record_peak_memory(detail, memory.peak_gib)
    detail["timing"] = "passed"
    if telemetry:
        try:
            import torch
            alloc = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
            res = torch.cuda.memory_reserved() if torch.cuda.is_available() else 0
            detail["telemetry"] = {"status": "completed", "cuda_allocated_bytes": alloc,
                                   "cuda_reserved_bytes": res, "peak_memory_gib": memory.peak_gib,
                                   "kernel_profile": latest_profile}
        except Exception as exc:
            detail["telemetry"] = {"status": "completed", "note": str(exc), "kernel_profile": latest_profile}
    else:
        detail["telemetry"] = "not_run"
    write_json(out / "timings.json", result)
    return result


def batch_size_sweep(root, work, env, out, deadline, vocab, use_vmm, memory, request_id, detail):
    pool = load_pool(root, BATCH_SIZE_SWEEP_SOURCE_SUITE)
    rng = random.Random(SWEEP_SEED)
    sizes = []
    batches_record = []
    sweep_record = {"sizes": sizes, "batches": batches_record, "passed": False}
    detail["batch_size_sweep"] = sweep_record
    write_json(out / "result.json", agent_visible(detail))
    all_rows = []
    for size in BATCH_SIZE_SWEEP:
        requests = rng.sample(pool["requests"], size)
        batch_entry = {"batch_size": size, "requests": requests, "status": "running"}
        batches_record.append(batch_entry)
        sizes.append(size)
        write_json(out / "result.json", agent_visible(detail))
        tokens, _, _, _, _ = run_one_batch(root, work, env, out, deadline, vocab, requests, use_vmm,
                                           memory, request_id, QUICK_TOKENS)
        rows = batch_fidelity_rows(root, requests, tokens, env, out, deadline)
        try:
            fidelity = pooled_suite_correctness(rows)
        except Exception as exc:
            raise InfrastructureError(f"fidelity scoring failed: {exc}") from exc
        hard_fail = not all(row["passed"] for row in rows)
        batch_entry.update(near_fraction=fidelity["near_fraction"], max_gap=fidelity["max_gap"],
                           status="failed" if hard_fail else "passed")
        if hard_fail:
            reject_fidelity(detail, fidelity, f"batch-size {size}: token correctness failed (max_gap={fidelity['max_gap']:.4f} > {GAP_CEIL})")
        write_json(out / "result.json", agent_visible(detail))
        all_rows.extend(rows)
        request_id += 1
    try:
        pooled = pooled_suite_correctness(all_rows)
    except Exception as exc:
        raise InfrastructureError(f"fidelity scoring failed: {exc}") from exc
    sweep_record.update(near_fraction=pooled["near_fraction"], max_gap=pooled["max_gap"])
    if not pooled["passed"]:
        reject_fidelity(detail, pooled, f"batch-size sweep: token correctness failed (near_fraction={pooled['near_fraction']:.4f} "
                        f"> {NEAR_FRAC} pooled over {pooled['tokens']} tokens)")
    sweep_record["passed"] = True
    return sweep_record


def batch_fidelity_rows(root, requests, tokens, env, out, deadline):
    remaining = deadline - time.monotonic()
    if remaining < TRUSTED_PHASE_MARGIN_S:
        raise out_of_time(
            f"only {remaining:.1f}s remained of the shared deadline before the reference "
            "replay could run", deadline, candidate_phase=True)
    require_free_disk(tempfile.gettempdir())
    replay_dir = Path(tempfile.mkdtemp(prefix="qvd-replay-"))
    spec_path, outputs_path = replay_dir / "requests.json", replay_dir / "results.json"
    known_violation = False
    try:
        spec_path.write_text(json.dumps({"requests": requests, "tokens": tokens}))
        with (out / "replay.log").open("ab") as log:
            rc = subprocess.run([TRUSTED_PYTHON, "-I", str(root / "harness" / "verify_equivalence.py"),
                 "--model-dir", os.environ.get("MODEL_DIR", "/workspace/models/qwen2.5-vl-7b"),
                 "--spec", str(spec_path), "--output", str(outputs_path)],
                 cwd=root / "data" / "heldout", env=clean_env(), stdout=log, stderr=log,
                 timeout=max(1, deadline - time.monotonic())).returncode
        if rc or not outputs_path.is_file():
            raise InfrastructureError("reference model replay failed; see replay.log")
        rows = json.loads(outputs_path.read_text())
        if not isinstance(rows, list) or len(rows) != len(tokens):
            raise InfrastructureError("reference replay returned the wrong number of requests")
        fidelity = []
        for row, emitted in zip(rows, tokens):
            gaps, matches = row["gaps"], row["argmax_matches"]
            if (len(gaps) != len(emitted) or any(type(gap) not in (int, float) for gap in gaps)
                    or any(type(match) is not bool for match in matches)):
                raise InfrastructureError("reference replay returned malformed token records")
            fidelity.append(per_token_correctness(gaps, matches))
        known_violation = any(not row["passed"] for row in fidelity)
        return fidelity
    except subprocess.TimeoutExpired as exc:
        raise out_of_time("shared deadline expired during reference replay", deadline, candidate_phase=True) from exc
    except Exception as exc:
        if isinstance(exc, (InfrastructureError, SubmissionError)):
            raise
        raise InfrastructureError(f"reference replay failed: {exc}") from exc
    finally:
        finish_cleanup(("remove replay scratch", lambda: remove_tree(replay_dir)), established=known_violation)


def run(args):
    cache_lock = None
    try:
        if not args.strict and os.geteuid() == 0:
            CACHE.mkdir(mode=0o711, exist_ok=True)
            info = CACHE.lstat()
            if CACHE.is_symlink() or not CACHE.is_dir() or info.st_uid != 0 or info.st_mode & 0o022:
                raise InfrastructureError("measurement cache parent must be root-owned and not writable by candidates")
            CACHE.chmod(0o711)
            cache_lock = (CACHE / "lock").open("a")
            fcntl.flock(cache_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run_locked(args)
    except (OSError, InfrastructureError) as exc:
        startup_failure(Path(args.output), str(exc), args.scope)
        print(f"Cannot start the measurement: {exc}", file=sys.stderr)
        return 1
    finally:
        if cache_lock:
            cache_lock.close()


def agent_visible(detail):
    return {k: v for k, v in detail.items()
            if k not in ("reward", "reward_status")}


def _valid(detail):
    val = detail.get("speedup")
    return (
        detail.get("status") == "valid"
        and isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(val)
    )


def reward_payload(detail):
    return {"reward": float(detail["speedup"]) if _valid(detail) else 0}


def metric_payload(detail):
    valid = _valid(detail)
    reason = None if valid else " ".join(str(detail.get("reason") or "invalid submission").split())
    return {"metric_name": "geomean_decode_throughput_speedup_vs_starter",
            "baseline_metric": detail["baseline_metric"] if valid else None,
            "metric_value": float(detail["speedup"]) if valid else None,
            "direction": "higher", "reason": reason}


def clear_score_files(directory):
    for name in ("reward.json", "metric.json", ".invalid_submission"):
        (directory / name).unlink(missing_ok=True)


def write_score_files(directory, detail):
    write_json(directory / "metric.json", metric_payload(detail))
    write_json(directory / "reward.json", reward_payload(detail))
    if directory == VERIFIER_OUTPUT and detail["status"] == "invalid_submission":
        write_json(directory / ".invalid_submission", True)


def run_locked(args):
    try:
        import ctypes
        ctypes.CDLL(None).prctl(36, 1, 0, 0, 0)
    except Exception:
        pass
    _run_clock.update(start=time.monotonic(), starter={}, submission={}, phase="infrastructure")
    deadline = _run_clock["start"] + RUN_BUDGET_S
    record_startup_free_disk(tempfile.gettempdir())
    root = Path(__file__).resolve().parents[1]
    out = prepare_output(Path(args.output))
    detail = {"score_version": SCORE_VERSION, "scope": args.scope,
              "selected_suites": args.suite_names, "fidelity_suites": args.correctness_names,
              "mode": args.mode, "build_mode": "clean" if args.clean else "incremental",
              "status": "running", "failure_stage": None,
              "timing": "not_run", "correctness": "not_run", "telemetry": "not_run",
              "throughput_tok_s": None,
              "metric_directions": {"throughput_tok_s": "higher_better", "speedup": "higher_better",
                                    "near_tie_fraction_max": "lower_better", "max_gap": "lower_better",
                                    "peak_gpu_memory_gib": "lower_better"},
              "baseline_tok_s": None, "speedup": None,
              "near_tie_fraction_max": None, "max_gap": None,
              "peak_gpu_memory_gib": None, "peak_memory_gib": None,
              "determinism": None, "batch_size_sweep": None,
              "gpu_health": None, "starter_drift_sentinel": None,
              "reward": 0, "invalid": 1}
    if args.scope == "partial":
        detail.update(reward=None)
    clear_score_files(out)
    if VERIFIER_OUTPUT.is_dir():
        clear_score_files(VERIFIER_OUTPUT)
    write_json(out / "result.json", agent_visible(detail))
    for name in ["timings.json", "correctness.json", "build.log", "candidate.log",
                 "prefill.log", "replay.log", "integrity.log", "cuda-native.log", "cuda-compat.log",
                 "load-timing.log"]:
        (out / name).unlink(missing_ok=True)
    scratch = None
    stage = "submission"
    exit_code = 0
    global_memory = MemorySampler(ceiling_gib=MEMORY_CEILING_GIB, ceiling_error_cls=SubmissionError)
    sentinel_spec = None
    try:
        stage = "infrastructure"
        if os.geteuid() != 0 or shutil.which("setpriv") is None:
            raise InfrastructureError("coordinator requires root and setpriv; candidate runs as UID 2000")
        kill_candidates()
        verify_integrity()
        env = clean_env()
        detail["gpu_health"] = check_gpu_health(env=env)
        scratch = Path(tempfile.mkdtemp(prefix="qvd-", dir="/tmp"))
        scratch.chmod(0o755)
        config = json.loads((Path(env["MODEL_DIR"]) / "config.json").read_text())
        vocab = config.get("text_config", config)["vocab_size"]
        use_vmm = probe_vmm_available()
        if not use_vmm and VERIFIER_OUTPUT.is_dir() and args.scope == "full":
            raise InfrastructureError(
                "GPU VMM handoff is unavailable on this host; full-scope runs require a host GPU driver "
                "and container runtime supporting CUDA VMM POSIX file descriptor export "
                "(CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR), SCM_RIGHTS Unix-socket transfer, and "
                "import/mapping by a UID 2000 process in the same container")
        detail["handoff"] = "vmm" if use_vmm else "file-fallback-diagnostic"
        stage = "submission"
        work = scratch / "submission"
        stage_submission(args.submission, work)
        stage = "infrastructure"
        if args.strict:
            lock_root_only(args.submission)
        if args.scope == "full":
            stage = "baseline"
            detail["baseline_tok_s"], sentinel_spec = measure_starter(
                root, scratch, env, out, vocab, use_vmm, deadline)
        with global_memory:
            prev_phase = _run_clock["phase"]
            _run_clock["phase"] = "candidate"
            try:
                stage = "infrastructure"
                if not args.strict:
                    identity_file = CACHE / "source.json"
                    identity = str(Path(args.submission).resolve())
                    fresh = args.clean or not identity_file.exists() or json.loads(identity_file.read_text()) != identity
                    if fresh:
                        for name in ("submission",):
                            path = CACHE / name
                            if path.exists():
                                shutil.rmtree(path)
                        (CACHE / "manifest.json").unlink(missing_ok=True)
                    detail["build_mode"] = "clean" if fresh else "incremental"
                    cached_work = CACHE / "submission"
                    check_cache_tree(cached_work) if cached_work.exists() else None
                    stage_incremental(work, cached_work, CACHE / "manifest.json")
                    identity_file.write_text(json.dumps(identity))
                    work = cached_work
                own_tree(work)
                stage = "build"
                verify_integrity()
                if (work / "vlm_decode" / "build.sh").is_file():
                    with global_memory.peak_window():
                        build_submission(work, env, out, deadline)
                seal_readonly_tree(work)
                purge_uid_tmp(protected=(CACHE.resolve(),))
                stage = "infrastructure"
                verify_integrity()
                stage = "timing"
                timings = benchmark(root, work, env, out, detail, deadline, vocab,
                                    args.suite_names, args.telemetry, bool(args.correctness_names), use_vmm,
                                    args.max_new_tokens, ledger=_run_clock["submission"], memory=global_memory)
                detail["throughput_tok_s"] = timings["throughput_tok_s"]
                detail["determinism"] = timings["determinism"]
                global_memory.check_faults()
                global_memory.check_ceiling()
                if args.correctness_names:
                    if set(timings["per_suite"]) != set(args.suite_names):
                        raise InfrastructureError("trusted benchmark returned incomplete suite results")
                    suite_fidelity = [suite["fidelity"] for suite in timings["per_suite"].values()]
                    detail["near_tie_fraction_max"] = max(r["near_fraction"] for r in suite_fidelity)
                    detail["max_gap"] = max(r["max_gap"] for r in suite_fidelity)
                    detail["correctness"] = "passed" if all(r["passed"] for r in suite_fidelity) else "failed"
                else:
                    detail["correctness"] = "skipped"
                if detail["timing"] != "passed":
                    stage = "timing"
                    raise InfrastructureError("invalid trusted decode measurement")
                if detail["correctness"] == "failed":
                    stage = "correctness"
                    raise SubmissionError("token fidelity failed")
                if args.scope == "full":
                    stage = "sweep"
                    detail["batch_size_sweep"] = batch_size_sweep(
                        root, work, env, out, deadline, vocab, use_vmm, global_memory, 1, detail)
            finally:
                _run_clock["phase"] = prev_phase
        if isinstance(detail.get("gpu_health"), dict):
            detail["gpu_health"]["nvml_fault_monitor"] = global_memory.summary()
        if args.scope == "full":
            stage = "infrastructure"
            verify_starter_drift(root, sentinel_spec, scratch, env, out, vocab, use_vmm, deadline, detail)
            detail["speedup"] = speedup(detail["throughput_tok_s"], detail["baseline_tok_s"])
            detail["baseline_metric"] = speedup(detail["baseline_tok_s"], detail["baseline_tok_s"])
            detail.update(status="valid", invalid=0, reward=float(detail["speedup"]))
        else:
            detail.update(status="diagnostic", invalid=0)
    except Exception as exc:
        is_sub = isinstance(exc, SubmissionError)
        infra = not is_sub
        if stage == "timing" and detail["correctness"] == "failed":
            stage = "correctness"
        detail.update(status="infrastructure_error" if infra else "invalid_submission",
                      failure_stage=stage, reason=f"{type(exc).__name__}: {exc}")
        if not infra:
            detail.update(reward=0, invalid=1)
        if stage in ("timing", "correctness") and detail[stage] == "not_run":
            detail[stage] = "incomplete"
        exit_code = 1 if infra else 0
    finally:
        if global_memory.peak_bytes:
            _record_peak_memory(detail, global_memory.peak_gib)
        if isinstance(detail.get("gpu_health"), dict) and "nvml_fault_monitor" not in detail["gpu_health"]:
            detail["gpu_health"]["nvml_fault_monitor"] = global_memory.summary()
        cleanup = cleanup_errors(("stop candidate processes", kill_candidates),
                                 ("remove grader scratch", lambda: remove_tree(scratch) if scratch else None))
        integrity = cleanup_errors(("verify grader integrity", verify_integrity))
        if integrity or (cleanup and detail["status"] != "invalid_submission"):
            detail.update(status="infrastructure_error", failure_stage="final_cleanup",
                          reason="; ".join([str(detail.get("reason") or ""), *cleanup, *integrity]).strip("; "),
                          speedup=None, invalid=1)
            exit_code = 1
        elif cleanup:
            detail["cleanup_warnings"] = cleanup
        if detail["status"] == "invalid_submission":
            finish_cleanup(("write invalid diagnostics", lambda: write_json(out / "result.json", agent_visible(detail))),
                           established=True)
        else:
            write_json(out / "result.json", agent_visible(detail))
        if detail["status"] not in {"valid", "invalid_submission"}:
            clear_score_files(out)
            if VERIFIER_OUTPUT.is_dir():
                clear_score_files(VERIFIER_OUTPUT)
        else:
            if args.scope == "full":
                write_score_files(out, detail)
            if VERIFIER_OUTPUT != out and VERIFIER_OUTPUT.is_dir() and args.scope == "full":
                write_score_files(VERIFIER_OUTPUT, detail)
    print(json.dumps(agent_visible(detail)), flush=True)
    if args.scope == "partial":
        print(f"{'Correctness not checked. ' if not args.correctness_names else ''}This was a partial run; see result.json. Results: {out}", flush=True)
    if not args.clean:
        print(INCREMENTAL_NOTICE, flush=True)
    return exit_code


def _stage_starter(dest):
    stage_submission(STARTER_SOURCE, dest)
    own_tree(dest)
    return dest


def measure_starter(root, scratch, env, out, vocab, use_vmm, deadline):
    prev_phase = _run_clock["phase"]
    _run_clock["phase"] = "starter"
    work = scratch / "starter"
    try:
        _stage_starter(work)
        starter_out = out / "starter"
        starter_out.mkdir(mode=0o700, exist_ok=True)
        starter_memory = MemorySampler(ceiling_gib=MEMORY_CEILING_GIB, ceiling_error_cls=InfrastructureError)
        with starter_memory:
            timings = benchmark(root, work, env, starter_out, {"mode": "full"},
                                min(deadline, time.monotonic() + STARTER_BUDGET_S), vocab, list(SUITES), False, False,
                                use_vmm, MAX_NEW_TOKENS, ledger=_run_clock["starter"], memory=starter_memory,
                                trusted_worker=True)
        rate = timings["throughput_tok_s"]
        if rate is None or not math.isfinite(rate) or rate <= 0:
            raise ValueError(f"invalid starter throughput {rate!r}")
        sentinel_suite = timings.get("per_suite", {}).get(SENTINEL_SUITE)
        batches = sentinel_suite.get("batches", []) if isinstance(sentinel_suite, dict) else []
        if not batches:
            raise ValueError(f"missing {SENTINEL_SUITE} batch records for post-benchmark sentinel")
        median_batch = sorted(batches, key=lambda b: b["throughput_tok_s"])[len(batches) // 2]
        return rate, {
            "suite": SENTINEL_SUITE,
            "repeat": median_batch.get("repeat"),
            "requests": median_batch["requests"],
            "pre_tok_s": float(median_batch["throughput_tok_s"]),
        }
    except Exception as exc:
        raise InfrastructureError(f"in-run starter measurement failed: {type(exc).__name__}: {exc}") from exc
    finally:
        _run_clock["phase"] = prev_phase
        finish_cleanup(("remove pre-benchmark starter scratch", lambda: remove_tree(work) if work.exists() else None))


def verify_starter_drift(root, sentinel_spec, scratch, env, out, vocab, use_vmm, deadline, detail,
                         max_drift_frac=STARTER_DRIFT_MAX_FRAC, max_retries=STARTER_DRIFT_RETRIES):
    """Post-benchmark starter drift sentinel on the exact pre-benchmark batch-8-high batch.

    Stages a fresh copy from the root-owned, manifest-verified STARTER_SOURCE right before
    execution so candidate code cannot tamper with sentinel code. Compares post-benchmark
    starter throughput to pre-benchmark throughput without modifying baseline_tok_s or
    speedup. Retries once on >5% drift; fails closed as InfrastructureError on persistent drift.
    """
    if not isinstance(sentinel_spec, dict) or not sentinel_spec.get("requests"):
        raise InfrastructureError("missing pre-benchmark starter sentinel specification")
    pre_tok_s = sentinel_spec.get("pre_tok_s")
    if pre_tok_s is None or not math.isfinite(pre_tok_s) or pre_tok_s <= 0:
        raise InfrastructureError(f"invalid pre-benchmark sentinel throughput {pre_tok_s!r}")

    suite_name = sentinel_spec.get("suite", SENTINEL_SUITE)
    requests = sentinel_spec["requests"]
    sentinel_out = out / "starter-sentinel"
    sentinel_out.mkdir(mode=0o700, exist_ok=True)
    telemetry = {
        "suite": suite_name,
        "repeat": sentinel_spec.get("repeat"),
        "pre_tok_s": pre_tok_s,
        "max_drift_frac": max_drift_frac,
        "attempts": [],
        "passed": False,
    }
    detail["starter_drift_sentinel"] = telemetry

    prev_phase = _run_clock["phase"]
    _run_clock["phase"] = "starter"
    sentinel_dir = None
    try:
        verify_integrity()
        sentinel_dir = Path(tempfile.mkdtemp(prefix="starter-sentinel-", dir=str(scratch)))
        sentinel_dir.chmod(0o755)
        work = _stage_starter(sentinel_dir / "starter")
        sentinel_memory = MemorySampler(ceiling_gib=MEMORY_CEILING_GIB, ceiling_error_cls=InfrastructureError)

        def _run_sentinel(req_id, label):
            try:
                return run_one_batch(root, work, env, sentinel_out, deadline, vocab, requests, use_vmm,
                                     sentinel_memory, request_id=req_id, max_new_tokens=MAX_NEW_TOKENS,
                                     trusted_worker=True)
            except Exception as exc:
                raise InfrastructureError(
                    f"post-benchmark starter drift sentinel {label} failed: {type(exc).__name__}: {exc}"
                ) from exc

        with sentinel_memory:
            _run_sentinel(0, "warmup")
            sentinel_memory.check_faults()
            sentinel_memory.check_ceiling()
            telemetry["warmup"] = True
            for attempt in range(1, 1 + max(0, int(max_retries)) + 1):
                tokens, elapsed, _, _, _ = _run_sentinel(attempt, f"attempt {attempt}")
                sentinel_memory.check_faults()
                sentinel_memory.check_ceiling()
                measurement = batch_measurement(sum(len(t) for t in tokens), elapsed)
                post_tok_s = measurement["throughput_tok_s"]
                rel_drift = abs(post_tok_s - pre_tok_s) / pre_tok_s
                passed = rel_drift <= max_drift_frac
                telemetry["attempts"].append({
                    "attempt": attempt,
                    "post_tok_s": post_tok_s,
                    "duration_s": measurement["duration_s"],
                    "rel_drift": rel_drift,
                    "passed": passed,
                    "nvml_fault_monitor": sentinel_memory.summary(),
                })
                if passed:
                    telemetry["passed"] = True
                    return telemetry
        last = telemetry["attempts"][-1]
        raise InfrastructureError(
            f"post-benchmark starter drift sentinel ({suite_name}) exceeded {max_drift_frac:.0%} "
            f"after {len(telemetry['attempts'])} attempt(s): pre={pre_tok_s:.2f} tok/s, "
            f"post={last['post_tok_s']:.2f} tok/s, drift={last['rel_drift']:.2%}"
        )
    finally:
        _run_clock["phase"] = prev_phase
        finish_cleanup(("remove post-benchmark starter sentinel scratch",
                        lambda: remove_tree(sentinel_dir) if sentinel_dir and sentinel_dir.exists() else None))


_VMM_IMPORT_PROBE = """
import os, socket, sys
sys.path.insert(0, "/opt/qvd")
import torch
torch.zeros(1, device="cuda")
import vmm
with socket.socket(fileno=int(sys.argv[1])) as sock:
    sock.settimeout(30)
    msg, fds, _, _ = socket.recv_fds(sock, 64, 1)
if msg != b"vmm" or len(fds) != 1:
    for fd in fds:
        os.close(fd)
    sys.exit(2)
fd = fds[0]
try:
    mapping = vmm.import_fd(fd, int(sys.argv[2]))
finally:
    os.close(fd)
mapping.release()
"""

_VMM_EXPORT_PROBE = """
import os, socket, subprocess, sys
sys.path.insert(0, sys.argv[1])
import torch
torch.zeros(1, device="cuda")
import isolation, vmm
mapping = vmm.allocate(4096)
fd = mapping.export_fd()
parent, child_sock = socket.socketpair()
child = None
try:
    child = isolation.launch(
        [sys.executable, "-I", "-c", sys.argv[2], str(child_sock.fileno()), str(mapping.size)],
        "/opt/qvd", dict(os.environ), subprocess.DEVNULL, (child_sock.fileno(),))
    child_sock.close()
    parent.settimeout(30)
    sent = socket.send_fds(parent, [b"vmm"], [fd])
    if sent != 3:
        sys.exit(3)
    parent.close()
    code = child.wait(timeout=60)
finally:
    try:
        os.close(fd)
    except OSError:
        pass
    parent.close()
    child_sock.close()
    mapping.release()
sys.exit(code)
"""


def probe_vmm_available():
    harness_dir = Path(__file__).resolve().parent
    try:
        proc = subprocess.run([sys.executable, "-I", "-c", _VMM_EXPORT_PROBE, str(harness_dir), _VMM_IMPORT_PROBE],
                              cwd=harness_dir, env=clean_env(), timeout=120,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return proc.returncode == 0
    except Exception:
        return False
    finally:
        kill_candidates()


def startup_failure(out, reason, scope="full"):
    try:
        out = prepare_output(out)
    except (OSError, InfrastructureError) as exc:
        print(f"Cannot safely write failure results: {exc}", file=sys.stderr)
        return
    detail = {"scope": scope, "status": "infrastructure_error", "failure_stage": "startup",
              "reason": reason, "reward": 0.0 if scope == "full" else None,
              "invalid": 1, "throughput_tok_s": None, "speedup": None,
              "near_tie_fraction_max": None, "max_gap": None,
              "peak_gpu_memory_gib": None, "peak_memory_gib": None}
    clear_score_files(out)
    write_json(out / "result.json", agent_visible(detail))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    with COORDINATOR_LOCK.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Validation already running; this invocation has no result.", file=sys.stderr)
            return 1
        try:
            args = parse_args(argv)
        except SystemExit as exc:
            if exc.code and (not argv or argv[0] not in ("quick", "timing")):
                startup_failure(failed_parse_output(argv, Path(__file__).resolve().parents[1]),
                                "invalid evaluation arguments")
            return exc.code
        except Exception as exc:
            startup_failure(failed_parse_output(argv, Path(__file__).resolve().parents[1]), str(exc))
            return 1
        return run(args)


if __name__ == "__main__":
    sys.exit(main())
