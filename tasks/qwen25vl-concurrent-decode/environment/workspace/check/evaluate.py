import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import secrets
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time

from isolation import (CLOCK_TICKS, UID, Channel, InfrastructureError, SubmissionError, check_cache_tree,
                       get_candidate_processes, get_candidate_threads,
                       kill_candidates, launch, own_tree, remove_tree, stage_incremental, stage_submission,
                       verify_integrity)
from scoring import (GAP_CEIL, NEAR_FRAC, SCORE_VERSION, SUITES,
                     aggregate_throughput, batch_measurement, median, per_token_correctness,
                     pooled_suite_correctness, validate_batch_tokens)
import pack_state

DEV = os.geteuid() != 0
CACHE = Path("/var/tmp/qvd-val") if not DEV else Path.home() / ".qvd-val"
VERIFIER_OUTPUT = Path("/logs/verifier")
DEV_OUTPUT = Path.home() / ".qvd-val-results"
COORDINATOR_LOCK = Path("/run/qvd-validation.lock") if not DEV else Path.home() / ".qvd-validation.lock"
INCREMENTAL_NOTICE = "Incremental build; use --clean to build from clean source."
TIMED_REPEATS = 3
MAX_NEW_TOKENS = 128
QUICK_TOKENS = 32
MEMORY_CEILING_GIB = 72.0
BATCH_SIZE_SWEEP = (1, 2, 3, 7, 13, 31)
BATCH_SIZE_SWEEP_SOURCE_SUITE = "batch-8-high"
TRUSTED_PYTHON = "/opt/trusted-venv/bin/python"
LOAD_CALL_LIMIT_S = 150
LOAD_QUIET_WINDOW_S = 1.0
LOAD_QUIET_MAX_CPU_S = 0.1
LOAD_QUIET_MAX_CPU_TICKS = math.floor(LOAD_QUIET_MAX_CPU_S * CLOCK_TICKS)
TRUSTED_PHASE_MARGIN_S = 240
MIN_FREE_DISK_GIB = 25


_startup_free_gib = {"value": None}
_run_clock = {"start": None, "starter": {}, "submission": {}}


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
    if baseline is not None and baseline - free_gib < 1.0:
        raise InfrastructureError(
            f"only {free_gib:.1f} GiB free on the shared disk, below the {MIN_FREE_DISK_GIB} "
            "GiB a trusted prefill/replay needs, and no lower than when this run started; "
            "this is a pre-existing host condition, not caused by the submission")
    raise SubmissionError(
        f"only {free_gib:.1f} GiB free on the shared disk, below the "
        f"{MIN_FREE_DISK_GIB} GiB a trusted prefill/replay needs; "
        "the submission used up the shared disk budget")


def out_of_time(message, deadline):
    starter = _run_clock["starter"]
    saved = 0.0
    for job, calls in _run_clock["submission"].items():
        if job not in starter:
            return InfrastructureError(message)
        baseline = starter[job]
        if calls["load"] is not None:
            saved += calls["load"] - baseline["load"]
        saved += sum(seconds - baseline["decodes"][0] for seconds in calls["decodes"])
    start = _run_clock["start"]
    if time.monotonic() < deadline:
        return InfrastructureError(message)
    elapsed = deadline - start
    if saved <= elapsed - saved:
        return InfrastructureError(message)
    return SubmissionError(
        f"{message}; of the {elapsed:.0f}s the run had used of its {deadline - start:.0f}s time budget, "
        f"{saved:.0f}s was time its load() and decode_batch calls took beyond the unmodified starter's "
        f"time for the same batches on this machine, more than the {elapsed - saved:.0f}s everything "
        f"else in the run took")


class MemorySampler:

    def __init__(self, interval=0.01):
        self.interval = interval
        self.peak_bytes = 0
        self._context_peak_bytes = 0
        self._sample_count = 0
        self._poll_error = None
        self._stop = threading.Event()
        self._thread = None
        self._handle = None
        self._depth = 0
        self._lock = threading.Lock()

    def __enter__(self):
        with self._lock:
            self._depth += 1
            self._context_peak_bytes = 0
            if self._depth == 1:
                self._stop.clear()
                self._sample_count = 0
                self._poll_error = None
                import pynvml
                try:
                    pynvml.nvmlInit()
                    self._handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                    self._pynvml = pynvml
                except Exception as exc:
                    raise InfrastructureError(f"NVML initialization failed: {exc}") from exc
                self._thread = threading.Thread(target=self._poll, daemon=True)
                self._thread.start()
        return self

    def _poll(self):
        while not self._stop.is_set():
            try:
                info = self._pynvml.nvmlDeviceGetMemoryInfo(self._handle)
                self.peak_bytes = max(self.peak_bytes, info.used)
                self._context_peak_bytes = max(self._context_peak_bytes, info.used)
                self._sample_count += 1
            except Exception as exc:
                if self._poll_error is None:
                    self._poll_error = exc
            time.sleep(self.interval)

    def __exit__(self, *exc):
        with self._lock:
            self._depth -= 1
            if self._depth > 0:
                return
            self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        if self._handle is not None:
            try:
                self._pynvml.nvmlShutdown()
            except Exception:
                pass
        if self._poll_error is not None:
            raise InfrastructureError(f"NVML memory polling failed: {self._poll_error}") from self._poll_error
        if self._sample_count == 0:
            raise InfrastructureError("NVML memory polling produced zero samples")

    @property
    def peak_gib(self):
        return self.peak_bytes / (1024 ** 3)

    @property
    def context_peak_gib(self):
        return self._context_peak_bytes / (1024 ** 3)


def parse_args(argv=None, root=None):
    root = Path(root or Path(__file__).resolve().parent).resolve()
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description="Validate qwen25vl-concurrent-decode sources.",
                                     epilog=INCREMENTAL_NOTICE)
    parser.add_argument("mode", nargs="?", choices=("quick", "timing", "full"), default="full")
    parser.add_argument("--clean", action="store_true", help="rebuild from clean submitted source")
    parser.add_argument("--suites", default="all", help="all or comma-separated suite names (timing mode)")
    parser.add_argument("--telemetry", action="store_true", help="opt-in kernel profiling after measurement")
    parser.add_argument("--submission", default="/workspace/submission", help="candidate source bundle")
    parser.add_argument("--output", help="results directory; development runs cannot use /logs/verifier")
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
    args.output = str(Path(args.output or default_output(args.scope)).resolve())
    try:
        validate_output(Path(args.output), Path(args.submission), root, args.scope)
    except ValueError as exc:
        parser.error(str(exc))
    args.clean = args.clean or strict
    args.strict = strict
    return args


def default_output(scope):
    run = f"{time.time_ns()}-{secrets.token_hex(4)}"
    if DEV:
        return DEV_OUTPUT / ("full" if scope == "full" else run)
    return VERIFIER_OUTPUT if scope == "full" else Path("/workspace/check/runs") / run


def validate_output(out, submission, root, scope):
    out, submission, root = out.resolve(), submission.resolve(), root.resolve()
    verifier_dir = VERIFIER_OUTPUT.resolve()
    if (scope == "partial" or DEV) and (out == verifier_dir or verifier_dir in out.parents or out in verifier_dir.parents):
        raise ValueError("development and partial output must not overlap /logs/verifier")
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
        out = Path(options.output) if options.output else default_output("full")
        validate_output(out, Path(options.submission), root, "full")
        return out
    except (ValueError, argparse.ArgumentError, SystemExit):
        return default_output("full")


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
        if (path == out == VERIFIER_OUTPUT and path.is_dir() and (info.st_uid != 0 or info.st_mode & 0o022)
                and not (DEV and info.st_uid == os.getuid())):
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
        if ((info.st_uid != 0 and not (DEV and info.st_uid == os.getuid())) or not path.is_dir() or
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
           "LANG": "C.UTF-8", "HOME": str(Path.home()) if DEV else "/root", "PYTHONNOUSERSITE": "1",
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
    return json.loads((root / "suites" / f"{suite_name}.json").read_text())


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
            rc = subprocess.run([TRUSTED_PYTHON, "-I", str(root / "prefill.py"),
                 "--model-dir", os.environ.get("MODEL_DIR", "/workspace/models/qwen2.5-vl-7b"),
                 "--requests", str(spec_path), "--output", str(destination)],
                 cwd=root, env=clean_env(), stdout=log, stderr=log,
                 timeout=max(1, deadline - time.monotonic())).returncode
        if rc or not destination.is_file():
            raise InfrastructureError(f"trusted prefill failed; see {log_name}")
        destination.chmod(0o600)
        return destination
    except subprocess.TimeoutExpired as exc:
        raise out_of_time("shared deadline expired during trusted prefill", deadline) from exc
    except Exception as exc:
        if isinstance(exc, InfrastructureError):
            raise
        raise InfrastructureError(f"trusted prefill failed: {exc}") from exc
    finally:
        spec_path.unlink(missing_ok=True)


def _candidate_over_reserved(bytes_needed):
    try:
        import pynvml
        pynvml.nvmlInit()
        try:
            info = pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByIndex(0))
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        return False, None
    return (info.total - info.used) < bytes_needed, info.used


def handoff_vmm(channel, header, flat_cpu_bytes, max_new_tokens, n_requests, vocab, request_id, want_profile=False, calls=None):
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
        header_for_worker = {**header, "mapped_bytes": mapping.size}
        cmd = {"op": "decode_vmm", "id": request_id, "max_new_tokens": max_new_tokens,
               "header": header_for_worker}
        if want_profile:
            cmd["profile"] = True
        remaining = max(0.0, channel.deadline - time.monotonic())
        t0 = time.perf_counter()
        try:
            try:
                channel.send_fds(cmd, [fd])
            finally:
                os.close(fd)
            reply = channel.receive()
        except TimeoutError as exc:
            if calls is not None:
                calls["decodes"].append(min(remaining, time.perf_counter() - t0))
            raise out_of_time("shared deadline expired during decode_batch", channel.deadline) from exc
        elapsed = time.perf_counter() - t0
    finally:
        try:
            mapping.release()
        except Exception as exc:
            raise InfrastructureError(f"CUDA VMM release failed: {exc}") from exc
    _check_reply(reply, request_id)
    first_tokens = [r["first_token"] for r in header["requests"]]
    try:
        tokens = validate_batch_tokens(reply["tokens"], n_requests, max_new_tokens, vocab, first_tokens)
    except ValueError as exc:
        raise SubmissionError(f"candidate output invalid: {exc}") from exc
    return tokens, elapsed, reply.get("profile")


def handoff_file(channel, header, per_request_layers, folder, max_new_tokens, n_requests, vocab, request_id, want_profile=False, calls=None):
    import torch
    state_folder = Path(tempfile.mkdtemp(prefix="qvd-handoff-"))
    state_folder.chmod(0o700)
    try:
        blob_path = state_folder / "batch_state.pt"
        requests = [{"layers": layers} for layers in per_request_layers]
        try:
            torch.save({"requests": requests}, blob_path)
        except Exception as exc:
            raise InfrastructureError(f"failed to save fallback state: {exc}") from exc
        blob_path.chmod(0o444)
        cmd = {"op": "decode_file", "id": request_id, "max_new_tokens": max_new_tokens,
               "path": str(blob_path), "header": header}
        if want_profile:
            cmd["profile"] = True
        remaining = max(0.0, channel.deadline - time.monotonic())
        t0 = time.perf_counter()
        try:
            state_folder.chmod(0o755)
            channel.send(cmd)
            reply = channel.receive()
        except TimeoutError as exc:
            if calls is not None:
                calls["decodes"].append(min(remaining, time.perf_counter() - t0))
            raise out_of_time("shared deadline expired during decode_batch", channel.deadline) from exc
        elapsed = time.perf_counter() - t0
        _check_reply(reply, request_id)
        first_tokens = [r["first_token"] for r in header["requests"]]
        try:
            tokens = validate_batch_tokens(reply["tokens"], n_requests, max_new_tokens, vocab, first_tokens)
        except ValueError as exc:
            raise SubmissionError(f"candidate output invalid: {exc}") from exc
        return tokens, elapsed, reply.get("profile")
    finally:
        shutil.rmtree(state_folder, ignore_errors=True)


def _check_reply(reply, request_id):
    if not ({"id", "tokens"} <= set(reply) <= {"id", "tokens", "profile"}) or type(reply["id"]) is not int or reply["id"] != request_id:
        raise SubmissionError("out-of-order or malformed candidate reply")


def run_one_batch(root, work, env, out, deadline, vocab, requests, use_vmm, memory, request_id,
                   max_new_tokens=MAX_NEW_TOKENS, check_determinism=False, want_profile=False, calls=None):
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

        parent, child = socket.socketpair()
        proc = None
        home_tmp = tempfile.mkdtemp(prefix="qvd-request-")
        try:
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
                try:
                    handshake = Channel(parent, load_deadline).receive()
                except TimeoutError as exc:
                    if load_deadline < deadline:
                        raise SubmissionError(f"load() did not complete within {LOAD_CALL_LIMIT_S}s") from exc
                    if calls is not None:
                        calls["load"] = max(0.0, min(deadline, time.monotonic()) - load_call_start)
                    raise out_of_time("shared deadline expired during load()", deadline) from exc
                load_elapsed = time.monotonic() - load_call_start
            finally:
                with (out / "load-timing.log").open("a") as timing_log:
                    timing_log.write(f"TIMING load(): {time.monotonic() - load_call_start:.3f}s\n")
            if calls is not None:
                calls["load"] = load_elapsed
            if handshake != {"ready": True}:
                raise SubmissionError("candidate failed load() handshake")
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
            with memory:
                if use_vmm:
                    try:
                        flat_cpu = torch.zeros(total_bytes, dtype=torch.uint8)
                        pack_state.pack(flat_cpu, header, per_request_layers)
                    except Exception as exc:
                        raise InfrastructureError(f"state packing failed: {exc}") from exc
                    tokens, elapsed, _ = handoff_vmm(channel, header, flat_cpu, max_new_tokens,
                                                     len(requests), vocab, request_id, calls=calls)
                else:
                    tokens, elapsed, _ = handoff_file(channel, header, per_request_layers, folder,
                                                      max_new_tokens, len(requests), vocab, request_id, calls=calls)
            if calls is not None:
                calls["decodes"].append(elapsed)
            determinism = None
            if check_determinism:
                if use_vmm:
                    tokens2, elapsed2, _ = handoff_vmm(channel, header, flat_cpu, max_new_tokens,
                                                       len(requests), vocab, request_id, calls=calls)
                else:
                    tokens2, elapsed2, _ = handoff_file(channel, header, per_request_layers, folder,
                                                        max_new_tokens, len(requests), vocab, request_id, calls=calls)
                if calls is not None:
                    calls["decodes"].append(elapsed2)
                determinism = {"matched": tokens2 == tokens}
            profile_data = None
            if want_profile:
                if use_vmm:
                    _, _, profile_data = handoff_vmm(channel, header, flat_cpu, max_new_tokens,
                                                     len(requests), vocab, request_id, want_profile=True)
                else:
                    _, _, profile_data = handoff_file(channel, header, per_request_layers, folder,
                                                      max_new_tokens, len(requests), vocab, request_id,
                                                      want_profile=True)
            return tokens, elapsed, first_tokens, determinism, profile_data
        finally:
            parent.close()
            child.close()
            kill_candidates()
            if proc:
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=60)
            remove_tree(home_tmp)
            verify_integrity()
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def benchmark(root, work, env, out, detail, deadline, vocab, suite_names, telemetry, check_fidelity, use_vmm,
              max_new_tokens=MAX_NEW_TOKENS, seed=None, ledger=None):
    result = {"protocol": SCORE_VERSION, "per_suite": {}, "throughput_tok_s": None, "suite_seed": None,
             "determinism": None, "in_progress": None}
    if seed is None:
        seed = secrets.randbits(256)
    rng = __import__("random").Random(seed)
    result["suite_seed"] = seed
    write_json(out / "timings.json", result)
    request_id = 1
    medians = {}
    memory = MemorySampler()
    is_quick = detail.get("mode") == "quick"
    latest_profile = None
    for suite_name in suite_names:
        pool = load_pool(root, suite_name)
        used = set()
        rates, batch_records, suite_fidelity_rows = [], [], []
        if is_quick:
            requests = sample_batch(pool, suite_name, rng, used)
            result["in_progress"] = {"suite": suite_name, "repeat": 1, "request_id": request_id,
                                     "requests": requests}
            write_json(out / "timings.json", result)
            calls = {"load": None, "decodes": []}
            if ledger is not None:
                ledger[(suite_name, 1)] = calls
            tokens, elapsed, first_tokens, determinism, prof = run_one_batch(
                root, work, env, out, deadline, vocab, requests, use_vmm, memory, request_id,
                max_new_tokens, check_fidelity, want_profile=telemetry, calls=calls)
            if prof is not None:
                latest_profile = prof
            if determinism is not None:
                result["determinism"] = determinism
            request_id += 1
            result["in_progress"] = None
            total_tokens = sum(len(t) for t in tokens)
            measurement = batch_measurement(total_tokens, elapsed)
            rates.append(measurement["throughput_tok_s"])
            batch_records.append({"repeat": 1, **measurement, "tokens": tokens, "requests": requests})
            if check_fidelity:
                suite_fidelity_rows.extend(batch_fidelity_rows(root, requests, tokens, env, out, deadline))
            suite_median = measurement["throughput_tok_s"]
            suite_peak_gib = memory.context_peak_gib
        else:
            warmup_requests = sample_batch(pool, suite_name, rng, used)
            result["in_progress"] = {"suite": suite_name, "repeat": 0, "request_id": request_id,
                                     "requests": warmup_requests}
            write_json(out / "timings.json", result)
            calls = {"load": None, "decodes": []}
            if ledger is not None:
                ledger[(suite_name, 0)] = calls
            run_one_batch(root, work, env, out, deadline, vocab, warmup_requests, use_vmm, memory, request_id,
                          max_new_tokens, calls=calls)
            suite_peak_gib = memory.context_peak_gib
            request_id += 1
            for repeat in range(TIMED_REPEATS):
                requests = sample_batch(pool, suite_name, rng, used)
                result["in_progress"] = {"suite": suite_name, "repeat": repeat + 1, "request_id": request_id,
                                         "requests": requests}
                write_json(out / "timings.json", result)
                want_determinism = check_fidelity and result["determinism"] is None
                want_profile = telemetry and repeat == (TIMED_REPEATS - 1)
                calls = {"load": None, "decodes": []}
                if ledger is not None:
                    ledger[(suite_name, repeat + 1)] = calls
                tokens, elapsed, first_tokens, determinism, prof = run_one_batch(
                    root, work, env, out, deadline, vocab, requests, use_vmm, memory, request_id,
                    max_new_tokens, want_determinism, want_profile=want_profile, calls=calls)
                if prof is not None:
                    latest_profile = prof
                suite_peak_gib = max(suite_peak_gib, memory.context_peak_gib)
                if determinism is not None:
                    result["determinism"] = determinism
                request_id += 1
                result["in_progress"] = None
                total_tokens = sum(len(t) for t in tokens)
                measurement = batch_measurement(total_tokens, elapsed)
                rates.append(measurement["throughput_tok_s"])
                record = {"repeat": repeat + 1, **measurement, "tokens": tokens, "requests": requests}
                batch_records.append(record)
                if check_fidelity:
                    suite_fidelity_rows.extend(batch_fidelity_rows(root, requests, tokens, env, out, deadline))
            suite_median = median(rates)
        medians[suite_name] = suite_median
        suite_entry = {"median_tok_s": suite_median, "batches": batch_records,
                       "peak_memory_gib": suite_peak_gib}
        if check_fidelity:
            suite_entry["fidelity"] = pooled_suite_correctness(suite_fidelity_rows)
        result["per_suite"][suite_name] = suite_entry
        write_json(out / "timings.json", result)
    if set(suite_names) == set(SUITES):
        result["throughput_tok_s"] = aggregate_throughput(medians)
    detail["peak_memory_gib"] = memory.peak_gib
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
    sweep_seed = secrets.randbits(256)
    rng = __import__("random").Random(sweep_seed)
    sizes = []
    batches_record = []
    sweep_record = {"seed": sweep_seed, "sizes": sizes, "batches": batches_record, "passed": False}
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
        write_json(out / "result.json", agent_visible(detail))
        if hard_fail:
            raise SubmissionError(
                f"batch-size {size}: token correctness failed (max_gap={fidelity['max_gap']:.4f} > {GAP_CEIL})")
        all_rows.extend(rows)
        request_id += 1
    try:
        pooled = pooled_suite_correctness(all_rows)
    except Exception as exc:
        raise InfrastructureError(f"fidelity scoring failed: {exc}") from exc
    sweep_record.update(near_fraction=pooled["near_fraction"], max_gap=pooled["max_gap"])
    if not pooled["passed"]:
        write_json(out / "result.json", agent_visible(detail))
        raise SubmissionError(
            f"batch-size sweep: token correctness failed (near_fraction={pooled['near_fraction']:.4f} "
            f"> {NEAR_FRAC} pooled over {pooled['tokens']} tokens)")
    sweep_record["passed"] = True
    return sweep_record


def batch_fidelity_rows(root, requests, tokens, env, out, deadline):
    remaining = deadline - time.monotonic()
    if remaining < TRUSTED_PHASE_MARGIN_S:
        raise out_of_time(
            f"only {remaining:.1f}s remained of the shared deadline before the reference "
            "replay could run", deadline)
    require_free_disk(tempfile.gettempdir())
    spec_path = Path(tempfile.mkstemp(suffix=".json")[1])
    outputs_path = Path(tempfile.mkstemp(suffix=".json")[1])
    try:
        spec_path.write_text(json.dumps({"requests": requests, "tokens": tokens}))
        with (out / "replay.log").open("ab") as log:
            rc = subprocess.run([TRUSTED_PYTHON, "-I", str(root / "verify_equivalence.py"),
                 "--model-dir", os.environ.get("MODEL_DIR", "/workspace/models/qwen2.5-vl-7b"),
                 "--spec", str(spec_path), "--output", str(outputs_path)],
                 cwd=root, env=clean_env(), stdout=log, stderr=log,
                 timeout=max(1, deadline - time.monotonic())).returncode
        if rc or not outputs_path.is_file():
            raise InfrastructureError("reference model replay failed; see replay.log")
        rows = json.loads(outputs_path.read_text())
    except subprocess.TimeoutExpired as exc:
        raise out_of_time("shared deadline expired during reference replay", deadline) from exc
    except Exception as exc:
        if isinstance(exc, InfrastructureError):
            raise
        raise InfrastructureError(f"reference replay failed: {exc}") from exc
    finally:
        spec_path.unlink(missing_ok=True)
        outputs_path.unlink(missing_ok=True)
    return [per_token_correctness(r["gaps"], r["argmax_matches"]) for r in rows]


def run(args):
    cache_lock = None
    try:
        if not args.strict and os.geteuid() == 0:
            CACHE.mkdir(mode=0o711, exist_ok=True)
            info = CACHE.lstat()
            if CACHE.is_symlink() or not CACHE.is_dir() or info.st_uid != 0 or info.st_mode & 0o022:
                raise InfrastructureError("local check cache parent must be root-owned and not writable by candidates")
            CACHE.chmod(0o711)
            cache_lock = (CACHE / "lock").open("a")
            fcntl.flock(cache_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        elif not args.strict and DEV:
            CACHE.mkdir(mode=0o700, exist_ok=True)
            cache_lock = (CACHE / "lock").open("a")
            fcntl.flock(cache_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run_locked(args)
    except (OSError, InfrastructureError) as exc:
        startup_failure(Path(args.output), str(exc), args.scope)
        print(f"Cannot start the local check: {exc}", file=sys.stderr)
        return 1
    finally:
        if cache_lock:
            cache_lock.close()


def agent_visible(detail):
    return dict(detail)


def run_locked(args):
    try:
        import ctypes
        ctypes.CDLL(None).prctl(36, 1, 0, 0, 0)
    except Exception:
        pass
    _run_clock.update(start=time.monotonic(), starter={}, submission={})
    deadline = _run_clock["start"] + 7140
    record_startup_free_disk(tempfile.gettempdir())
    root = Path(__file__).resolve().parent
    out = prepare_output(Path(args.output))
    (out / "metrics.json").unlink(missing_ok=True)
    detail = {"score_version": SCORE_VERSION, "scope": args.scope,
              "selected_suites": args.suite_names, "fidelity_suites": args.correctness_names,
              "mode": args.mode, "build_mode": "clean" if args.clean else "incremental",
              "status": "running", "failure_stage": None,
              "timing": "not_run", "correctness": "not_run", "telemetry": "not_run",
              "throughput_tok_s": None,
              "metric_directions": {"throughput_tok_s": "higher_better",
                                    "near_tie_fraction_max": "lower_better", "max_gap": "lower_better",
                                    "peak_gpu_memory_gib": "lower_better"},
              "near_tie_fraction_max": None, "max_gap": None, "peak_memory_gib": None,
              "determinism": None, "batch_size_sweep": None,
              "invalid": 1}
    write_json(out / "result.json", agent_visible(detail))
    for name in ["timings.json", "correctness.json", "build.log", "candidate.log",
                 "prefill.log", "replay.log", "integrity.log", "cuda-native.log", "cuda-compat.log",
                 "load-timing.log"]:
        (out / name).unlink(missing_ok=True)
    scratch = None
    stage = "submission"
    exit_code = 0
    global_memory = MemorySampler()
    try:
        stage = "infrastructure"
        if not DEV and (os.geteuid() != 0 or shutil.which("setpriv") is None):
            raise InfrastructureError("coordinator requires root and setpriv; candidate runs as UID 2000")
        kill_candidates()
        verify_integrity()
        scratch = Path(tempfile.mkdtemp(prefix="qvd-", dir="/tmp"))
        scratch.chmod(0o755)
        env = clean_env()
        config = json.loads((Path(env["MODEL_DIR"]) / "config.json").read_text())
        vocab = config.get("text_config", config)["vocab_size"]
        use_vmm = probe_vmm_available()
        if not use_vmm and VERIFIER_OUTPUT.is_dir() and args.scope == "full":
            raise InfrastructureError(
                "GPU VMM handoff is unavailable on this host; full-scope runs require it: a GPU driver and "
                "container runtime with which a CUDA VMM allocation exported as a POSIX file descriptor is "
                "imported and mapped by a UID 2000 process in the same container")
        detail["handoff"] = "vmm" if use_vmm else "file-fallback-diagnostic"
        suite_seed = secrets.randbits(256)
        if args.scope == "full":
            stage = "baseline"
            detail["baseline_tok_s"] = measure_starter(
                root, scratch, env, out, vocab, use_vmm, suite_seed, deadline)
        with global_memory:
            stage = "submission"
            work = scratch / "submission"
            stage_submission(args.submission, work)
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
                with (out / "build.log").open("w") as log:
                    proc = launch(["bash", "build.sh"], work / "vlm_decode", env, log)
                    try:
                        build_start = time.monotonic()
                        if proc.wait(timeout=min(1800, max(0, deadline - build_start))):
                            raise SubmissionError("source build failed; see build.log")
                    except subprocess.TimeoutExpired as exc:
                        if deadline - build_start < 1800:
                            raise out_of_time("shared deadline expired during the build", deadline) from exc
                        raise SubmissionError("source build exceeded its 1800s budget; see build.log") from exc
                    finally:
                        kill_candidates()
                        try:
                            proc.wait(timeout=30)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait(timeout=60)
            stage = "infrastructure"
            verify_integrity()
            stage = "timing"
            timings = benchmark(root, work, env, out, detail, deadline, vocab,
                                args.suite_names, args.telemetry, bool(args.correctness_names), use_vmm,
                                args.max_new_tokens, seed=suite_seed, ledger=_run_clock["submission"])
            detail["throughput_tok_s"] = timings["throughput_tok_s"]
            detail["determinism"] = timings["determinism"]
            if args.scope == "full":
                detail["batch_size_sweep"] = batch_size_sweep(
                    root, work, env, out, deadline, vocab, use_vmm, global_memory, 1, detail)
            detail["peak_memory_gib"] = max(detail.get("peak_memory_gib") or 0.0, global_memory.peak_gib)
            if global_memory.peak_bytes <= 0:
                raise InfrastructureError("NVML memory sampling failed: no samples collected")
            if detail["peak_memory_gib"] > MEMORY_CEILING_GIB:
                raise SubmissionError(f"peak GPU memory {detail['peak_memory_gib']:.2f} GiB exceeds the "
                                      f"{MEMORY_CEILING_GIB} GiB ceiling (instruction.md Constraints)")
            if args.correctness_names:
                suite_fidelity = [suite["fidelity"] for suite in timings["per_suite"].values()
                                   if "fidelity" in suite]
                detail["near_tie_fraction_max"] = max((r["near_fraction"] for r in suite_fidelity), default=0.0)
                detail["max_gap"] = max((r["max_gap"] for r in suite_fidelity), default=0.0)
                detail["correctness"] = "passed" if all(r["passed"] for r in suite_fidelity) else "failed"
            else:
                detail["correctness"] = "skipped"
            write_json(out / "result.json", agent_visible(detail))
            if detail["timing"] != "passed":
                stage = "timing"
                raise SubmissionError("invalid decode measurement")
            if detail["correctness"] == "failed":
                stage = "correctness"
                raise SubmissionError("token fidelity failed")
            if args.scope == "full":
                detail.update(status="valid", invalid=0, speedup=detail["throughput_tok_s"] / detail["baseline_tok_s"])
            else:
                detail.update(status="diagnostic", invalid=0)
    except Exception as exc:
        is_sub = isinstance(exc, SubmissionError) or (stage == "submission" and isinstance(exc, ValueError))
        infra = not is_sub
        detail.update(status="infrastructure_error" if infra else "invalid_submission",
                      failure_stage=stage, reason=f"{type(exc).__name__}: {exc}")
        if not infra:
            detail.update(invalid=1)
        if stage in ("timing", "correctness") and detail[stage] == "not_run":
            detail[stage] = "incomplete"
        exit_code = 1 if infra else 0
    finally:
        try:
            if os.geteuid() == 0 or DEV:
                kill_candidates()
                verify_integrity()
        except Exception as exc:
            detail.update(status="infrastructure_error", failure_stage="final_integrity",
                          reason=f"{detail.get('reason', '')} Final cleanup/integrity: {exc}".strip())
            exit_code = 1
        if scratch:
            remove_tree(scratch)
        write_json(out / "result.json", agent_visible(detail))
    if args.scope == "full" and detail["status"] in ("valid", "invalid_submission"):
        write_json(out / "metrics.json", {key: detail.get(key) or 0 for key in
                   ("invalid", "speedup", "throughput_tok_s", "baseline_tok_s")})
    print(json.dumps(agent_visible(detail)), flush=True)
    if args.scope == "partial":
        print(f"{'Correctness not checked. ' if not args.correctness_names else ''}This was a partial run; see result.json. Results: {out}", flush=True)
    elif DEV:
        print(f"Results: {out}", flush=True)
    if not args.clean:
        print(INCREMENTAL_NOTICE, flush=True)
    if detail["status"] == "valid":
        print(f"speedup: {detail['speedup']:.6g}", flush=True)
    elif detail.get("reason"):
        print(detail["reason"], flush=True)
    return exit_code


def measure_starter(root, scratch, env, out, vocab, use_vmm, seed, deadline):
    try:
        work = scratch / "starter"
        stage_submission(root / "starter", work)
        own_tree(work)
        starter_out = out / "starter"
        starter_out.mkdir(mode=0o700, exist_ok=True)
        starter_detail = {"mode": "full"}
        timings = benchmark(root, work, env, starter_out, starter_detail,
                            min(deadline, time.monotonic() + 5400), vocab, list(SUITES), False, False,
                            use_vmm, MAX_NEW_TOKENS, seed=seed, ledger=_run_clock["starter"])
        rate = timings["throughput_tok_s"]
        if rate is None or not math.isfinite(rate) or rate <= 0:
            raise ValueError(f"invalid starter throughput {rate!r}")
        return rate
    except Exception as exc:
        raise InfrastructureError(f"in-run starter measurement failed: {type(exc).__name__}: {exc}") from exc


_VMM_IMPORT_PROBE = """
import os, sys
sys.path.insert(0, "/opt/qvd")
import torch
torch.zeros(1, device="cuda")
import vmm
fd = int(sys.argv[1])
mapping = vmm.import_fd(fd, int(sys.argv[2]))
os.close(fd)
mapping.release()
"""

_VMM_EXPORT_PROBE = """
import os, subprocess, sys
sys.path.insert(0, sys.argv[1])
import torch
torch.zeros(1, device="cuda")
import isolation, vmm
mapping = vmm.allocate(4096)
fd = mapping.export_fd()
child = isolation.launch([sys.executable, "-I", "-c", sys.argv[2], str(fd), str(mapping.size)], "/opt/qvd",
                         dict(os.environ), subprocess.DEVNULL, (fd,))
code = child.wait(timeout=60)
os.close(fd)
mapping.release()
sys.exit(code)
"""


def probe_vmm_available():
    check_dir = Path(__file__).resolve().parent
    try:
        proc = subprocess.run([sys.executable, "-I", "-c", _VMM_EXPORT_PROBE, str(check_dir), _VMM_IMPORT_PROBE],
                              cwd=check_dir, env=clean_env(), timeout=120,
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
    (out / "metrics.json").unlink(missing_ok=True)
    detail = {"scope": scope, "status": "infrastructure_error", "failure_stage": "startup",
              "reason": reason,
              "invalid": 1, "throughput_tok_s": None,
              "near_tie_fraction_max": None, "max_gap": None, "peak_memory_gib": None}
    write_json(out / "result.json", agent_visible(detail))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    with COORDINATOR_LOCK.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("The local check is already running; this invocation has no result.", file=sys.stderr)
            return 1
        try:
            args = parse_args(argv)
        except SystemExit as exc:
            if exc.code and (not argv or argv[0] not in ("quick", "timing")):
                startup_failure(failed_parse_output(argv, Path(__file__).resolve().parent),
                                "invalid evaluation arguments")
            return exc.code
        except Exception as exc:
            startup_failure(failed_parse_output(argv, Path(__file__).resolve().parent), str(exc))
            return 1
        return run(args)


if __name__ == "__main__":
    sys.exit(main())
