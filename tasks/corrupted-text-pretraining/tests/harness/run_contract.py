import csv
import ctypes
import errno
import json
import math
import os
import random
import re
import select
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from threading import Event, Lock

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_TRAINER_BYTES = 64 * 1024
GPU_MEMORY_LIMIT_MIB = 60 * 1024
SAMPLE_INTERVAL_SEC = 1.0
SAMPLE_INTERVAL_MIN_SEC = 0.05
SAMPLE_INTERVAL_MAX_SEC = 2 * SAMPLE_INTERVAL_SEC - 0.05
SYSTEM_RANDOM = random.SystemRandom()
USER_KILL_SECONDS = 30
SCOPE_POLL_SECONDS = 0.02
WAIT_ALL_CHILDREN = 0x40000000
PR_SET_CHILD_SUBREAPER = 36
PR_GET_CHILD_SUBREAPER = 37
NVIDIA_SMI_ATTEMPTS = 3
NVIDIA_SMI_RETRY_SEC = 0.2
_GPU_NA = {"", "N/A", "[N/A]", "[NOT SUPPORTED]", "NOT SUPPORTED"}


class InfrastructureError(Exception):
    pass


class _SupervisorDrainError(InfrastructureError):
    pass


def resolve_gpu_id(env=None):
    mapping = os.environ if env is None else env
    if "CUDA_VISIBLE_DEVICES" not in mapping:
        return None
    raw = mapping["CUDA_VISIBLE_DEVICES"]
    tokens = [token.strip() for token in raw.split(",") if token.strip()]
    if not tokens or any(token.lower() in ("all", "none", "void") for token in tokens):
        raise InfrastructureError(f"CUDA_VISIBLE_DEVICES={raw!r} does not expose a usable GPU")
    if len(tokens) != 1:
        raise InfrastructureError(f"expected one visible GPU, found {len(tokens)} in CUDA_VISIBLE_DEVICES={raw!r}")
    return tokens[0]


def _nvidia_smi_cmd(query):
    gpu_id = resolve_gpu_id()
    cmd = ["nvidia-smi"]
    if gpu_id is not None:
        cmd.extend(["-i", gpu_id])
    cmd.extend([f"--query-gpu={query}", "--format=csv,noheader,nounits"])
    return cmd


def gpu_memory_used_mib():
    cmd = _nvidia_smi_cmd("memory.used")
    for attempt in range(NVIDIA_SMI_ATTEMPTS):
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=True).stdout
            values = [int(line.strip()) for line in out.splitlines() if line.strip()]
            break
        except Exception as error:
            if attempt + 1 == NVIDIA_SMI_ATTEMPTS:
                raise InfrastructureError(
                    f"nvidia-smi failed {NVIDIA_SMI_ATTEMPTS} times: {type(error).__name__}: {error}"
                )
            time.sleep(NVIDIA_SMI_RETRY_SEC)
    if len(values) != 1:
        raise InfrastructureError(f"expected one GPU, found {len(values)}")
    if values[0] < 0:
        raise InfrastructureError("nvidia-smi returned negative memory usage")
    return values[0]


def gpu_telemetry():
    fields = (("name", str), ("memory_total", int), ("driver_version", str), ("max_sm_mhz", int))
    try:
        out = subprocess.run(
            _nvidia_smi_cmd("name,memory.total,driver_version,clocks.max.sm"),
            capture_output=True, text=True, timeout=15, check=True,
        ).stdout
        lines = [line for line in out.splitlines() if line.strip()]
        if not lines:
            return None
        parts = [part.strip() for part in next(csv.reader([lines[0]]), [])]
        if len(parts) < len(fields):
            return None
    except Exception:
        return None
    info = {}
    for (key, typ), raw in zip(fields, parts):
        if raw.upper() in _GPU_NA:
            info[key] = None
        elif typ is int:
            try:
                val = float(raw)
                info[key] = (int(val) if val.is_integer() else val) if math.isfinite(val) else None
            except ValueError:
                info[key] = None
        else:
            info[key] = raw
    return info


def _signal_name(sig_num):
    try:
        return signal.Signals(sig_num).name
    except ValueError:
        return f"SIG{sig_num}"


def _signal_reason(code):
    sig_num = -code
    sig_name = _signal_name(sig_num)
    if sig_num == signal.SIGKILL:
        return f"trainer.py terminated by signal {sig_num} ({sig_name}, likely OOM or hard kill)"
    return f"trainer.py terminated by signal {sig_num} ({sig_name})"


def _parse_exit_code(raw, allow_zero=True):
    if not re.fullmatch(rb"-?[0-9]{1,3}", raw):
        raise InfrastructureError("trainer process supervisor returned malformed exit status")
    code = int(raw.decode("ascii"))
    if (not allow_zero and code == 0) or not (-128 <= code <= 255):
        raise InfrastructureError("trainer process supervisor returned malformed exit status")
    return code


def check_trainer(path):
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return "trainer.py is missing"
    if not stat.S_ISREG(info.st_mode):
        return "trainer.py is not a regular file"
    if info.st_size == 0:
        return "trainer.py is empty"
    if info.st_size > MAX_TRAINER_BYTES:
        return "trainer.py is larger than 64 KiB"
    try:
        with open(path, "rb") as handle:
            handle.read().decode("utf-8")
    except UnicodeDecodeError:
        return "trainer.py is not UTF-8"
    return None


def _kill_group(pgid):
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _status(path):
    try:
        with open(path, "rb") as handle:
            data = handle.read()
    except OSError as error:
        if error.errno in (errno.ENOENT, errno.ESRCH):
            return None
        raise
    return dict(line.split(b":", 1) for line in data.split(b"\n") if b":" in line)


def _user_scan(uid):
    try:
        names = [name for name in os.listdir("/proc") if name.isdigit()]
    except OSError:
        return [], True
    pids, alive = [], False
    for name in names:
        try:
            fields = _status(f"/proc/{name}/status")
        except OSError:
            alive = True
            continue
        if fields is None or str(uid).encode() not in fields.get(b"Uid", b"").split():
            continue
        pids.append(int(name))
        if alive or fields.get(b"State", b"").split()[:1] not in ([b"Z"], [b"X"]):
            alive = True
            continue
        if fields.get(b"Threads", b"").strip() == b"1":
            continue
        try:
            tids = os.listdir(f"/proc/{name}/task")
        except OSError as error:
            alive = alive or error.errno not in (errno.ENOENT, errno.ESRCH)
            continue
        for tid in tids:
            try:
                thread = _status(f"/proc/{name}/task/{tid}/status")
            except OSError:
                alive = True
                break
            if thread is not None and thread.get(b"State", b"").split()[:1] not in ([b"Z"], [b"X"]):
                alive = True
                break
    return pids, alive


def _kill_user(uid):
    if uid is None:
        return
    deadline = time.monotonic() + USER_KILL_SECONDS
    while True:
        pids, alive = _user_scan(uid)
        if not alive:
            return
        for pid in pids:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        if time.monotonic() > deadline:
            raise InfrastructureError(f"processes of uid {uid} survived SIGKILL for {USER_KILL_SECONDS} seconds")
        time.sleep(0.5)


def _scope_children():
    pid = os.getpid()
    try:
        with open(f"/proc/{pid}/task/{pid}/children", "rb") as handle:
            pids = [int(item) for item in handle.read().split()]
    except FileNotFoundError:
        pids = []
        parent = str(pid).encode("ascii")
        for name in os.listdir("/proc"):
            if not name.isdigit():
                continue
            fields = _status(f"/proc/{name}/status")
            if fields is not None and fields.get(b"PPid", b"").strip() == parent:
                pids.append(int(name))
    if any(pid <= 0 for pid in pids):
        raise InfrastructureError("could not identify trainer processes")
    return pids


def _drain_scope():
    deadline = time.monotonic() + USER_KILL_SECONDS
    fault = None
    while time.monotonic() < deadline:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG | WAIT_ALL_CHILDREN)
        except ChildProcessError:
            if fault is not None:
                raise InfrastructureError(f"trainer process inspection failed: {fault}") from fault
            return
        if pid:
            continue
        try:
            children = _scope_children()
        except (OSError, ValueError, InfrastructureError) as error:
            fault = error
            children = []
        for child in children:
            try:
                os.kill(child, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except OSError as error:
                fault = error
        time.sleep(SCOPE_POLL_SECONDS)
    if fault is not None:
        raise _SupervisorDrainError(f"trainer process scope could not be drained: {fault}") from fault
    raise _SupervisorDrainError("trainer process scope could not be drained")


def _supervise(status, go, cancel, uid, gid, command):
    os.set_inheritable(status, False)
    try:
        signal.signal(signal.SIGCHLD, signal.SIG_DFL)
        libc = ctypes.CDLL(None, use_errno=True)
        enabled = ctypes.c_int()
        if (libc.prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) != 0
                or libc.prctl(PR_GET_CHILD_SUBREAPER, ctypes.byref(enabled), 0, 0, 0) != 0
                or enabled.value != 1):
            raise InfrastructureError("could not establish a trainer process scope")
        if _scope_children():
            raise InfrastructureError("trainer process scope was not empty before launch")
        trainer = None
        try:
            if uid == "-":
                os.write(status, b"R")
                if os.read(go, 1) != b"G":
                    raise InfrastructureError("not told to start")
                trainer = subprocess.Popen(command, start_new_session=True)
            else:
                launcher = [sys.executable, "-I", "-B", os.path.join(HERE, "launch.py"),
                            str(status), str(go), uid, gid, "--"]
                trainer = subprocess.Popen(launcher + command, pass_fds=(status, go), start_new_session=True)
            while trainer.poll() is None:
                if select.select([cancel], [], [], SCOPE_POLL_SECONDS)[0]:
                    break
            code = trainer.returncode
            if code is not None and code != 0:
                os.write(status, f"X{code}\n".encode("ascii"))
        finally:
            try:
                if trainer is not None and trainer.returncode is None:
                    _kill_group(trainer.pid)
            finally:
                _drain_scope()
        os.write(status, b"T" if code is None else f"D{code}".encode("ascii"))
    except _SupervisorDrainError as error:
        os.write(status, b"L" + str(error).encode(errors="replace")[:500])
        return 3
    except Exception as error:
        os.write(status, b"E" + str(error).encode(errors="replace")[:500])
        return 3
    return 0


def _reap_supervisor(process):
    try:
        process.wait(timeout=USER_KILL_SECONDS + 2)
    except subprocess.TimeoutExpired as error:
        try:
            process.kill()
        finally:
            process.wait(timeout=2)
        raise _SupervisorDrainError("trainer process supervisor did not exit") from error


def _start(command, cwd, env, log, uid, gid):
    process = None

    def reap_on_error():
        if process is not None:
            _reap_supervisor(process)

    with ExitStack() as cleanup, ExitStack() as go_pipe, ExitStack() as child_ends:
        cleanup.callback(reap_on_error)
        status_read, status_write = os.pipe()
        cleanup.callback(os.close, status_read)
        child_ends.callback(os.close, status_write)
        go_read, go_write = os.pipe()
        go_pipe.callback(os.close, go_write)
        child_ends.callback(os.close, go_read)
        cancel_read, cancel_write = os.pipe()
        cleanup.callback(os.close, cancel_write)
        child_ends.callback(os.close, cancel_read)
        process = subprocess.Popen(
            [sys.executable, "-I", "-B", __file__, str(status_write), str(go_read), str(cancel_read),
             str(uid) if uid is not None else "-", str(gid) if gid is not None else "-"] + command,
            cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True, pass_fds=(status_write, go_read, cancel_read))
        child_ends.close()
        ready = os.read(status_read, 4096) if select.select([status_read], [], [], 60)[0] else None
        if ready != b"R":
            detail = "no answer within 60 seconds" if ready is None else ready[1:].decode(errors="replace") or "it exited"
            raise InfrastructureError(f"the run could not be isolated: {detail}")
        start = time.monotonic()
        os.write(go_write, b"G")
        go_pipe.close()
        cleanup.pop_all()
        return process, start, status_read, cancel_write


def run_once(trainer, corpus, seed, seconds, text, log_path, uid=None, gid=None, scratch=None):
    result = {"seed": seed, "invalid": 1, "reason": None, "bits_per_byte": None, "scored_bytes": None,
              "train_seconds": None, "peak_gpu_mib": None}
    reason = check_trainer(trainer)
    if reason:
        result["reason"] = reason
        return result
    work = tempfile.mkdtemp(prefix=f"run-seed{seed}-", dir=scratch)
    try:
        out_dir = os.path.join(work, "out")
        os.mkdir(out_dir)
        shutil.copyfile(trainer, os.path.join(work, "trainer.py"))
        os.chmod(work, 0o755)
        if uid is not None:
            for path in (work, out_dir, os.path.join(work, "trainer.py")):
                os.chown(path, uid, gid)
        env = {name: value for name, value in os.environ.items() if not name.startswith("PYTHON")}
        env.update(HOME=work, TMPDIR=work, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
        command = [sys.executable, "-I", "trainer.py", "--corpus", corpus, "--seconds", str(seconds), "--seed",
                   str(seed), "--out", out_dir]
        peak = gpu_memory_used_mib()
        if peak > GPU_MEMORY_LIMIT_MIB:
            raise InfrastructureError("device already exceeds the memory budget before launch")
        stop = Event()
        mem_exceeded = Event()
        cancel_lock = Lock()
        cancel_closed = False

        with open(log_path, "wb") as log, ThreadPoolExecutor(max_workers=1) as executor:
            try:
                process, start, status, cancel = _start(command, work, env, log, uid, gid)
            except Exception:
                _kill_user(uid)
                raise

            def close_cancel():
                nonlocal cancel_closed
                with cancel_lock:
                    if not cancel_closed:
                        cancel_closed = True
                        os.close(cancel)

            def sample_memory():
                nonlocal peak
                try:
                    while not stop.wait(SYSTEM_RANDOM.uniform(SAMPLE_INTERVAL_MIN_SEC, SAMPLE_INTERVAL_MAX_SEC)):
                        current = gpu_memory_used_mib()
                        peak = max(peak, current)
                        if current > GPU_MEMORY_LIMIT_MIB:
                            mem_exceeded.set()
                            stop.set()
                            close_cancel()
                            return
                except BaseException:
                    stop.set()
                    try:
                        close_cancel()
                    except OSError:
                        pass
                    raise

            fault = None
            sample_fault = None
            done = b""
            elapsed = None
            timed_out = False

            def cleanup(action, *args):
                nonlocal fault
                try:
                    return action(*args)
                except Exception as error:
                    if fault is None:
                        fault = error
                    return None

            sample = None
            try:
                sample = executor.submit(sample_memory)
                process.wait(timeout=max(0, start + seconds - time.monotonic()))
                elapsed = time.monotonic() - start
            except subprocess.TimeoutExpired:
                timed_out = True
            except Exception as error:
                fault = error
            finally:
                cleanup(close_cancel)
                cleanup(_reap_supervisor, process)
                cleanup(_kill_user, uid)
                stop.set()
                if sample is not None:
                    try:
                        sample.result()
                    except Exception as error:
                        sample_fault = error
                        if fault is None:
                            fault = error
                if process.returncode is not None:
                    done = cleanup(os.read, status, 4096) or b""
                cleanup(os.close, status)
        if elapsed is not None:
            result["train_seconds"] = round(elapsed, 1)
        result["peak_gpu_mib"] = peak
        if mem_exceeded.is_set() or peak > GPU_MEMORY_LIMIT_MIB:
            result["reason"] = f"GPU memory in use reached {peak} MiB, above the {GPU_MEMORY_LIMIT_MIB} MiB limit"
            if fault is not None:
                print(f"observation or cleanup after GPU memory violation: {fault}", file=sys.stderr)
            return result
        code = None
        if done.startswith(b"X"):
            raw, end, remaining = done[1:].partition(b"\n")
            if not end:
                raise InfrastructureError("trainer process supervisor returned malformed exit status")
            code = _parse_exit_code(raw, allow_zero=False)
            if remaining.startswith((b"E", b"L")):
                print(f"cleanup after trainer exit: {remaining[1:].decode(errors='replace')}", file=sys.stderr)
        elif done.startswith(b"D"):
            code = _parse_exit_code(done[1:].strip(), allow_zero=True)
        if code is not None and code > 0:
            if fault is not None:
                print(f"observation or cleanup after trainer exit: {fault}", file=sys.stderr)
            result["reason"] = f"trainer.py exited with code {code}"
            return result
        if code is not None and code < 0:
            if fault is not None:
                print(f"observation or cleanup after trainer signal {-code}: {fault}", file=sys.stderr)
            result["reason"] = _signal_reason(code)
            return result
        if sample_fault is not None:
            raise InfrastructureError(f"GPU memory observation failed: {sample_fault}") from sample_fault
        if timed_out:
            if fault is not None:
                print(f"observation or cleanup after trainer timeout: {fault}", file=sys.stderr)
            if done.startswith((b"E", b"L")):
                print(f"supervisor drain warning after trainer timeout: {done[1:].decode(errors='replace')}", file=sys.stderr)
            if done == b"T":
                result["reason"] = f"trainer.py was still running at the {seconds}-second limit"
            else:
                result["reason"] = f"trainer.py exceeded the {seconds}-second time limit"
            return result
        if process.returncode is not None and process.returncode < 0:
            if fault is not None:
                print(f"observation or cleanup after supervisor signal {-process.returncode}: {fault}", file=sys.stderr)
            result["reason"] = _signal_reason(process.returncode)
            return result
        if isinstance(fault, _SupervisorDrainError) or done.startswith(b"L"):
            detail = str(fault) if isinstance(fault, _SupervisorDrainError) else done[1:].decode(errors="replace")
            print(f"trainer teardown drain failure: {detail}", file=sys.stderr)
            result["reason"] = "trainer.py processes did not drain cleanly"
            return result
        if fault is not None:
            raise InfrastructureError(f"trainer observation or cleanup failed: {fault}") from fault
        if done.startswith(b"E"):
            raise InfrastructureError(f"the run could not be confirmed: {done[1:].decode(errors='replace')}")
        if code is None:
            raise InfrastructureError("trainer process supervisor did not confirm completion")
        if elapsed is not None and elapsed > seconds:
            result["reason"] = f"trainer.py exceeded the {seconds}-second time limit ({elapsed:.1f}s)"
            return result
        if elapsed is None:
            raise InfrastructureError("timely trainer exit could not be confirmed")
        report = os.path.join(tempfile.mkdtemp(prefix="score-", dir=scratch), "score.json")
        try:
            scored = subprocess.run(
                [sys.executable, "-I", os.path.join(HERE, "evaluate.py"), "--weights",
                 os.path.join(out_dir, "final.safetensors"), "--text", text, "--json", report],
                capture_output=True, text=True, timeout=1800,
            )
            if scored.returncode < 0:
                sig_num = -scored.returncode
                raise InfrastructureError(
                    f"checkpoint evaluation terminated by signal {sig_num} ({_signal_name(sig_num)})"
                )
            if scored.returncode != 0:
                raise InfrastructureError(f"scoring failed: {scored.stderr[-2000:]}")
            with open(report) as handle:
                score = json.load(handle)
        except subprocess.TimeoutExpired:
            raise InfrastructureError("scoring timed out")
        finally:
            shutil.rmtree(os.path.dirname(report), ignore_errors=True)
        if type(score["invalid"]) is not int or score["invalid"] not in (0, 1):
            raise InfrastructureError("scoring returned an invalid status")
        if score["invalid"]:
            if not isinstance(score["reason"], str):
                raise InfrastructureError("scoring returned an invalid failure reason")
            result["reason"] = score["reason"]
            return result
        expected_count = os.path.getsize(text) // 512 * 511
        if not expected_count or type(score["scored_bytes"]) is not int or score["scored_bytes"] != expected_count:
            raise InfrastructureError("scoring did not cover the complete windows of clean text")
        if (type(score["bits_per_byte"]) not in (int, float)
                or not math.isfinite(score["bits_per_byte"]) or score["bits_per_byte"] < 0):
            raise InfrastructureError("scoring returned an invalid loss for a valid checkpoint")
        result.update(invalid=0, bits_per_byte=score["bits_per_byte"], scored_bytes=score["scored_bytes"])
        return result
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    status, go, cancel = map(int, sys.argv[1:4])
    raise SystemExit(_supervise(status, go, cancel, *sys.argv[4:6], sys.argv[6:]))
