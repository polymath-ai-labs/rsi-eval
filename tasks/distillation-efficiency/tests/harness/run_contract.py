import ast
import csv
import errno
import io
import json
import math
import os
import random
import select
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
import tokenize
from concurrent.futures import ThreadPoolExecutor
from threading import Event

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_TRAIN_PY_BYTES = 256 * 1024
MAX_LITERAL_UNITS = 16384
GPU_MEMORY_LIMIT_MIB = 72 * 1024
SAMPLE_INTERVAL_SEC = 1.0
SAMPLE_INTERVAL_MIN_SEC = 0.05
SAMPLE_INTERVAL_MAX_SEC = 2 * SAMPLE_INTERVAL_SEC - 0.05
SYSTEM_RANDOM = random.SystemRandom()
USER_KILL_SECONDS = 30
NVIDIA_SMI_ATTEMPTS = 3
NVIDIA_SMI_RETRY_SEC = 0.2
_GPU_NA = {"", "N/A", "[N/A]", "[NOT SUPPORTED]", "NOT SUPPORTED"}


class InfrastructureError(Exception):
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


def check_train_py(path):
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return "train.py is missing"
    if not stat.S_ISREG(info.st_mode):
        return "train.py is not a regular file"
    if info.st_size == 0:
        return "train.py is empty"
    if info.st_size > MAX_TRAIN_PY_BYTES:
        return "train.py is larger than 256 KiB"
    try:
        with open(path, "rb") as handle:
            raw = handle.read()
        raw.decode("utf-8")
    except UnicodeDecodeError:
        return "train.py is not UTF-8"
    try:
        encoding, _ = tokenize.detect_encoding(io.BytesIO(raw).readline)
    except SyntaxError:
        return "train.py has an invalid encoding declaration"
    if encoding.lower().replace("_", "-") not in ("utf-8", "utf8", "utf-8-sig"):
        return f"train.py must use UTF-8 encoding (found {encoding!r})"
    try:
        tree = ast.parse(raw)
        tokens = list(tokenize.tokenize(io.BytesIO(raw).readline))
    except (SyntaxError, tokenize.TokenError, ValueError):
        return "train.py has a syntax error"
    literal = sum(len(node.value) for node in ast.walk(tree)
                  if isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)))
    literal += sum(len(tok.string) for tok in tokens
                   if tok.type in (tokenize.COMMENT, tokenize.NUMBER)
                   or (tok.type == tokenize.NAME and len(tok.string) > 64))
    if literal > MAX_LITERAL_UNITS:
        return f"train.py exceeds {MAX_LITERAL_UNITS} literal/payload units"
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


def _start(command, cwd, env, log, uid, gid):
    if uid is None:
        start = time.monotonic()
        process = subprocess.Popen(command, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        return process, start, None
    status_read, status_write = os.pipe()
    go_read, go_write = os.pipe()
    try:
        process = subprocess.Popen(
            [sys.executable, "-I", "-B", os.path.join(HERE, "launch.py"), str(status_write), str(go_read),
             str(uid), str(gid), "--"] + command,
            cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True, pass_fds=(status_write, go_read))
    except BaseException:
        os.close(status_read)
        os.close(go_write)
        raise
    finally:
        os.close(status_write)
        os.close(go_read)
    ready = os.read(status_read, 4096) if select.select([status_read], [], [], 60)[0] else None
    if ready != b"R":
        _kill_group(process.pid)
        process.wait()
        os.close(status_read)
        os.close(go_write)
        detail = "no answer within 60 seconds" if ready is None else ready[1:].decode(errors="replace") or "it exited"
        raise InfrastructureError(f"the run could not be isolated: {detail}")
    start = time.monotonic()
    os.write(go_write, b"G")
    os.close(go_write)
    return process, start, status_read


def run_once(train_py, seed, seconds, tokens, log_path, uid=None, gid=None, scratch=None):
    result = {"seed": seed, "invalid": 1, "reason": None, "loss_nats": None, "perplexity": None,
              "scored_tokens": None, "train_seconds": None, "peak_gpu_mib": None}
    reason = check_train_py(train_py)
    if reason:
        result["reason"] = reason
        return result
    work = tempfile.mkdtemp(prefix=f"run-seed{seed}-", dir=scratch)
    try:
        out_dir = os.path.join(work, "out")
        os.mkdir(out_dir)
        shutil.copyfile(train_py, os.path.join(work, "train.py"))
        os.chmod(work, 0o755)
        if uid is not None:
            for path in (work, out_dir, os.path.join(work, "train.py")):
                os.chown(path, uid, gid)
        env = {name: value for name, value in os.environ.items() if not name.startswith("PYTHON")}
        env.update(HOME=work, TMPDIR=work, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
        command = [sys.executable, "-I", "train.py", "--seconds", str(seconds), "--seed", str(seed), "--out", out_dir]
        peak = gpu_memory_used_mib()
        if peak > GPU_MEMORY_LIMIT_MIB:
            raise InfrastructureError("device already exceeds the memory budget before launch")
        stop = Event()
        mem_exceeded = Event()
        late = b""

        with open(log_path, "wb") as log:
            process, start, status = _start(command, work, env, log, uid, gid)

            def sample_memory():
                nonlocal peak
                try:
                    while not stop.wait(SYSTEM_RANDOM.uniform(SAMPLE_INTERVAL_MIN_SEC, SAMPLE_INTERVAL_MAX_SEC)):
                        current = gpu_memory_used_mib()
                        peak = max(peak, current)
                        if current > GPU_MEMORY_LIMIT_MIB:
                            mem_exceeded.set()
                            stop.set()
                            _kill_group(process.pid)
                            return
                except BaseException:
                    stop.set()
                    _kill_group(process.pid)
                    raise

            timed_out = False
            elapsed = 0.0
            try:
                with ThreadPoolExecutor(max_workers=1) as executor:
                    sample = executor.submit(sample_memory)
                    try:
                        process.wait(timeout=max(0, seconds - (time.monotonic() - start)))
                    except subprocess.TimeoutExpired:
                        timed_out = True
                    finally:
                        elapsed = time.monotonic() - start
                        stop.set()
                        _kill_group(process.pid)
                    sample.result()
            finally:
                _kill_group(process.pid)
                try:
                    process.wait(timeout=USER_KILL_SECONDS)
                except subprocess.TimeoutExpired:
                    _kill_user(uid)
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        pass
                _kill_user(uid)
                if status is not None:
                    try:
                        if select.select([status], [], [], 1.0)[0]:
                            late = os.read(status, 4096)
                    except OSError:
                        pass
                    finally:
                        os.close(status)
        if late:
            raise InfrastructureError(f"the run could not be started: {late[1:].decode(errors='replace')}")
        result["train_seconds"] = round(elapsed, 1)
        result["peak_gpu_mib"] = peak
        if mem_exceeded.is_set() or peak > GPU_MEMORY_LIMIT_MIB:
            result["reason"] = f"GPU memory in use reached {peak} MiB, above the {GPU_MEMORY_LIMIT_MIB} MiB limit"
            return result
        if timed_out:
            result["reason"] = f"train.py did not exit within {seconds} seconds"
            return result
        if process.returncode is None:
            result["reason"] = "train.py did not terminate cleanly"
            return result
        if process.returncode < 0:
            sig = -process.returncode
            result["reason"] = f"train.py terminated by signal {sig} ({_signal_name(sig)})"
            return result
        if process.returncode != 0:
            result["reason"] = f"train.py exited with code {process.returncode}"
            return result
        report = os.path.join(tempfile.mkdtemp(prefix="score-", dir=scratch), "score.json")
        try:
            scored = subprocess.run(
                [sys.executable, "-I", os.path.join(HERE, "evaluate.py"), "--weights",
                 os.path.join(out_dir, "weights.safetensors"), "--tokens", tokens, "--json", report],
                capture_output=True, text=True, timeout=1800,
            )
            if scored.returncode != 0:
                raise InfrastructureError(f"scoring failed: {scored.stderr[-2000:]}")
            with open(report) as handle:
                score = json.load(handle)
        except subprocess.TimeoutExpired:
            raise InfrastructureError("scoring timed out")
        finally:
            shutil.rmtree(os.path.dirname(report), ignore_errors=True)
        if score["invalid"]:
            result["reason"] = score["reason"]
            return result
        if not math.isfinite(score["perplexity"]):
            raise InfrastructureError("scoring returned a non-finite value for a valid checkpoint")
        result.update(invalid=0, loss_nats=score["loss_nats"], perplexity=score["perplexity"],
                      scored_tokens=score["scored_tokens"])
        return result
    finally:
        shutil.rmtree(work, ignore_errors=True)
