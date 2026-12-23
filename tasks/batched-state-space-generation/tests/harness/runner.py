import argparse
from contextlib import contextmanager
import ctypes
import errno
import fcntl
import functools
import hashlib
import json
import math
import mmap
import os
import re
import resource
import secrets
import select
import shutil
import signal
import socket
import stat
import statistics
import struct
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

THREAD_ENV = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
os.environ.update(THREAD_ENV)

import numpy as np

HERE = Path(__file__).resolve().parent
TESTS_ROOT = Path("/tests")
sys.path.insert(0, str(HERE))
import common
import gpuhealth

RESULTS_DIR = Path("/workspace/check/results")
METRIC_NAME = "geomean_speedup_vs_starter"
UNACCOUNTABLE = "unaccountable"
PYTHON = "/opt/venv/bin/python"
JUDGE = HERE / "judge.py"
RLIMIT_NPROC = 1024
WORKER_THREADS = "4"
WORKLOADS = ("W1", "W2", "W3")
PACKAGE_DIR = "engine"
BUILD_DIR = "build"
PATH_MAX = 4096
SUBMISSION_MAX_FILES = 1000
SUBMISSION_MAX_BYTES = 16 << 20
SOURCE_SUFFIXES = {".py", ".cu", ".cuh", ".h", ".hh", ".hpp", ".c", ".cc", ".cpp", ".cxx", ".sh", ".md", ".txt",
                   ".json", ".toml", ".yaml", ".yml", ".cmake", ".in", ".cfg", ".ini", ".triton"}
SOURCE_NAMES = {"Makefile", "CMakeLists.txt"}
SHARED_TMP = ("/tmp", "/var/tmp", "/dev/shm")
RUN_LIMIT_S = 10800
RESULT_RESERVE_S = 120
CLEANUP_LIMIT_S = 120
PERSIST_RESERVE_S = 30
CGROUP_ROOT = Path("/sys/fs/cgroup")
GIB = 1 << 30
LIMITS = {
    "init_s": 90.0,
    "starter_init_s": 300.0,
    "run_factor": 3.0,
    "starter_run_s": 1800.0,
    "build_s": 600.0,
    "build_disk_bytes": 4_000_000_000,
    "run_disk_bytes": 16 * GIB,
    "gpu_mem_bytes": common.GPU_MEM_LIMIT_GIB * GIB,
    "host_mem_bytes": 32 * GIB,
    "starter_pair_rel": 0.05,
    "gpu_settle_s": 60.0,
    "gpu_settle_bytes": 512 << 20,
    "poll_s": 1e-4,
    "clock_duration_s": 2.5,
    "clock_floor": 0.80,
    "clock_benign_floor": 0.60,
}
TOOLCHAIN_ENV = {
    "CUDA_HOME": "/usr/local/cuda",
    "CUTLASS_DIR": "/opt/cutlass",
    "CPATH": "/opt/cutlass/include:/opt/cutlass/tools/util/include",
    "LIBRARY_PATH": "/usr/local/cuda/lib64/stubs",
    "LD_LIBRARY_PATH": "/usr/local/cuda/lib64",
    "TORCH_CUDA_ARCH_LIST": "9.0a",
    "MAX_JOBS": "4",
    "HF_HUB_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
}


class InfraError(Exception):
    pass


class HostUnfit(InfraError):

    def __init__(self, check, reason, **measured):
        super().__init__(f"{check}: {reason}")
        self.check, self.reason, self.measured = check, reason, measured


class SubmissionError(Exception):
    pass


class _DeadlineExpired(BaseException):

    def __init__(self, error):
        self.error = error


@contextmanager
def wall_deadline(deadline, error, *, cleanup=False):
    started = time.monotonic()
    if deadline <= started:
        raise error
    old_handler = signal.getsignal(signal.SIGALRM)
    old_timer = signal.setitimer(signal.ITIMER_REAL, 0)

    def expired(*_):
        raise _DeadlineExpired(error)

    handler = expired
    if not cleanup and old_timer[0] and old_timer[0] < deadline - started:
        deadline = started + old_timer[0]
        handler = old_handler
    signal.signal(signal.SIGALRM, handler)
    signal.setitimer(signal.ITIMER_REAL, deadline - started)
    try:
        try:
            yield
            if time.monotonic() >= deadline:
                handler(signal.SIGALRM, None)
        except _DeadlineExpired as timeout:
            if timeout.error is error:
                raise error from None
            raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)
        remaining = old_timer[0] - (time.monotonic() - started)
        if old_timer[0] and remaining > 0:
            signal.setitimer(signal.ITIMER_REAL, remaining, old_timer[1])


def log(msg=""):
    try:
        print(msg, flush=True)
    except (OSError, ValueError):
        pass


RELAY_CAP = 4 << 20
LOG_TAIL = 4096
_RELAY = """
import os, sys
cap, sent, ok = int(sys.argv[1]), 0, True
out = os.open(sys.argv[2], os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)


def put(b):
    while b:
        b = b[os.write(out, b):]


while True:
    data = os.read(0, 1 << 16)
    if not data:
        break
    if ok and sent < cap:
        chunk = data[:cap - sent]
        sent += len(chunk)
        try:
            put(chunk)
            if sent >= cap:
                put(b"\\n[output over the cap; the rest is dropped]\\n")
        except OSError:
            ok = False  # keep draining so the worker never blocks or gets a broken pipe
"""


def start_relay(path):
    r, w = os.pipe()
    try:
        relay = subprocess.Popen([PYTHON, "-I", "-S", "-B", "-c", _RELAY, str(RELAY_CAP), str(path)], stdin=r,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    except BaseException:
        os.close(w)
        raise
    finally:
        os.close(r)
    return w, relay


def log_tail(path, label, n=LOG_TAIL):
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - n))
            data = f.read()
    except OSError:
        return
    if data.strip():
        log(f"   --- last {len(data)} of {size} bytes of {label} output ---")
        log(data.decode(errors="backslashreplace").rstrip())
        log("   ---")


def _preexec(cpus):
    def run():
        libc = ctypes.CDLL(None, use_errno=True)
        PR_SET_PDEATHSIG, PR_SET_DUMPABLE, PR_SET_NO_NEW_PRIVS = 1, 4, 38
        libc.prctl(PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0)
        libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0)
        libc.prctl(PR_SET_DUMPABLE, 1, 0, 0, 0)
        resource.setrlimit(resource.RLIMIT_NPROC, (RLIMIT_NPROC, RLIMIT_NPROC))
        if cpus:
            os.sched_setaffinity(0, cpus)
        try:
            with open("/proc/self/oom_score_adj", "w") as f:
                f.write("1000")
        except OSError:
            pass
    return run


def _status_uids(raw):
    uids, state, threads = [], b"?", 1
    for line in raw.split(b"\n"):
        if line.startswith(b"Uid:"):
            uids = line.split()[1:]
        elif line.startswith(b"State:"):
            state = line.split()[1][:1] if len(line.split()) > 1 else b"?"
        elif line.startswith(b"Threads:"):
            try:
                threads = int(line.split()[1])
            except (IndexError, ValueError):
                pass
    return uids, state, threads


def uid_pids(uid):
    pids = []
    want = str(uid).encode()
    for entry in os.listdir("/proc"):
        if entry.isdigit():
            try:
                status = Path(f"/proc/{entry}/status").read_bytes()
            except (FileNotFoundError, ProcessLookupError):
                continue
            except OSError as e:
                raise InfraError(f"/proc/{entry}/status could not be read: {e}") from e
            uids, state, threads = _status_uids(status)
            if want in uids and (uid == 0 or b"0" not in uids) and (state not in (b"Z", b"X") or threads > 1):
                pids.append(int(entry))
    return pids


def proc_state(stat_bytes):
    i = stat_bytes.rfind(b")")
    return stat_bytes[i + 2:i + 3]


def kill_uid(uid, timeout=10.0, fail=InfraError):
    deadline = time.monotonic() + timeout
    while True:
        pids = uid_pids(uid)
        if not pids:
            return
        for pid in pids:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if time.monotonic() > deadline:
            raise fail(f"processes of uid {uid} survived SIGKILL for {timeout:.0f} s: {pids}")
        time.sleep(0.05)


def reap_orphans(uids):
    want = {str(u).encode() for u in uids}
    me = os.getpid()
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            status = Path(f"/proc/{entry}/status").read_bytes()
        except OSError:
            continue
        uids_, state, _ = _status_uids(status)
        ppid = ([line.split()[1] for line in status.split(b"\n") if line.startswith(b"PPid:") and line.split()[1:]]
                or [b"0"])[-1]
        if state == b"Z" and int(ppid) == me and want & set(uids_):
            try:
                os.waitpid(int(entry), os.WNOHANG)
            except ChildProcessError:
                pass


def mount_points():
    mounts = set()
    for line in Path("/proc/self/mounts").read_text().splitlines():
        fields = line.split()
        if len(fields) < 3 or fields[2] in {"proc", "sysfs", "cgroup2", "cgroup", "devpts"}:
            continue
        mount = re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), fields[1])
        if not mount.startswith("/"):
            raise InfraError(f"invalid mount point in /proc/self/mounts: {mount!r}")
        mounts.add(mount)
    return sorted(mounts, key=lambda p: (-len(Path(p).parts), p))


PROTECTED = []
SEALED = []
FIND_ENV = {**os.environ, "LC_ALL": "C"}
FIND_ARG_BYTES = 1 << 17


def _patterns(skip=()):
    return [re.sub(r"([*?\[\]\\])", r"\\\1", os.path.realpath(p)) for p in [*PROTECTED, *SEALED, *skip]]


def _prune(skip=()):
    out = []
    for pat in _patterns(skip):
        out += ["!", "-path", pat, "!", "-path", pat + "/*"]
    return out


def _skip(skip=()):
    tests = [t for pat in _patterns(skip) for t in ("-o", "-path", pat)][1:]
    return ["(", *tests, ")", "-prune", "-o"] if tests else []


def uid_owns_files(uid, skip=()):
    head = _skip(skip)
    for mount in mount_points():
        r = subprocess.run(["/usr/bin/find", mount, "-xdev", *head, "-user", str(uid), "-print", "-quit"],
                           capture_output=True, text=True, errors="backslashreplace", env=FIND_ENV)
        if r.stdout.strip():
            return r.stdout.strip().splitlines()[0]
    return ""


def _sysv_rows(table):
    try:
        header, *rows = Path(f"/proc/sysvipc/{table}").read_text().splitlines()
    except OSError:
        return None
    cols = header.split()
    return [dict(zip(cols, row.split())) for row in rows]


SYSV = (("shm", "shmid", "-m"), ("sem", "semid", "-s"), ("msg", "msqid", "-q"))
SYSV_PROBE_IDS = 1 << 20


_PROBE = r"""
import ctypes, errno, struct, sys
libc = ctypes.CDLL(None, use_errno=True)
buf = ctypes.create_string_buffer(512)
table, uid, cap, upto_last = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4] == "1"
call = {"shm": lambda i, c: libc.shmctl(i, c, buf), "sem": lambda i, c: libc.semctl(i, 0, c, buf),
        "msg": lambda i, c: libc.msgctl(i, c, buf)}[table]
info, offset = {"shm": (14, 0), "sem": (19, 28), "msg": (12, 0)}[table]
if call(0, info) < 0:
    if ctypes.get_errno() == errno.ENOSYS:
        sys.exit(0)
    sys.exit(f"{table}: the object count could not be read (errno {ctypes.get_errno()})")
total, found, i = struct.unpack_from("<i", buf, offset)[0], 0, 0
while i <= total if upto_last else found < total:
    if i >= cap:
        sys.exit(f"{table}: ids below {cap} do not cover the table ({found} objects found, count {total})")
    if call(i, 2) == 0:
        found += 1
        owner, creator = struct.unpack_from("<I", buf, 4)[0], struct.unpack_from("<I", buf, 12)[0]
        if uid in (owner, creator):
            print(i, owner)
    elif ctypes.get_errno() in (errno.EACCES, errno.EPERM):
        found += 1
    i += 1
"""


def _probe_ids(table, uid):
    upto_last = "1" if table == "shm" and gvisor() else "0"
    r = subprocess.run([PYTHON, "-I", "-S", "-B", "-c", _PROBE, table, str(uid), str(SYSV_PROBE_IDS), upto_last],
                       capture_output=True, text=True, timeout=120, user=uid, group=uid, extra_groups=[])
    if r.returncode != 0:
        raise InfraError(f"the System V probe failed: {r.stderr.strip()[-300:]}")
    return [(int(a), int(b)) for a, b in (line.split() for line in r.stdout.splitlines())]


def sysv_objects(uid):
    out = {}
    for table, id_column, _ in SYSV:
        rows = _sysv_rows(table)
        if rows is None:
            out[table] = _probe_ids(table, uid)
        else:
            out[table] = [(int(f[id_column]), int(f.get("uid", uid))) for f in rows
                          if str(uid) in (f.get("uid"), f.get("cuid")) and id_column in f]
    return out


KEYCTL_CLEAR, KEY_SPEC_USER_KEYRING, KEY_SPEC_USER_SESSION_KEYRING = 7, -4, -5
KEYCTL_SYSCALL = {"x86_64": 250, "aarch64": 219}
KEYRING_CLEAR = r"""
import ctypes, platform, sys
nr = %(numbers)r.get(platform.machine())
if nr is None:
    sys.exit(0)
libc = ctypes.CDLL(None, use_errno=True)
for ring in %(rings)r:
    libc.syscall(ctypes.c_long(nr), ctypes.c_int(%(clear)d), ctypes.c_long(ring), ctypes.c_long(0),
                 ctypes.c_long(0), ctypes.c_long(0))
"""


def clear_keyring(uid):
    code = KEYRING_CLEAR % {
        "numbers": KEYCTL_SYSCALL,
        "clear": KEYCTL_CLEAR,
        "rings": (KEY_SPEC_USER_KEYRING, KEY_SPEC_USER_SESSION_KEYRING),
    }
    try:
        subprocess.run([PYTHON, "-I", "-S", "-B", "-c", code], timeout=30, user=uid, group=uid, extra_groups=[],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        pass


def scrub_uid(uid):
    clear_keyring(uid)
    commands = [["/usr/bin/find", mount, "-xdev", *_skip(), "-user", str(uid)] for mount in mount_points()]
    for cmd in commands:
        tops = subprocess.run([*cmd, "-print0", "-prune"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                              env=FIND_ENV).stdout.split(b"\0")[:-1]
        start = 0
        while start < len(tops):
            end, size = start + 1, len(tops[start])
            while end < len(tops) and size + len(tops[end]) < FIND_ARG_BYTES:
                size += len(tops[end]) + 1
                end += 1
            subprocess.run(["/usr/bin/find", *tops[start:end], "-xdev", *_prune(), "-user", str(uid), "-delete"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=FIND_ENV)
            start = end
    for cmd in commands:
        remaining = subprocess.run([*cmd, "-print", "-quit"], capture_output=True, text=True,
                                   errors="backslashreplace", env=FIND_ENV)
        if remaining.returncode or remaining.stdout.strip():
            raise InfraError(f"could not scrub uid {uid} on {cmd[1]}: "
                             f"{remaining.stdout.strip() or remaining.stderr.strip()}")
    flags = {table: flag for table, _, flag in SYSV}
    for table, objs in sysv_objects(uid).items():
        for ident, owner in objs:
            subprocess.run(["/usr/bin/ipcrm", flags[table], str(ident)], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, user=owner, group=owner, extra_groups=[])
    left = {t: o for t, o in sysv_objects(uid).items() if o}
    if left:
        raise InfraError(f"System V objects of uid {uid} survived the scrub: {left}")


NVIDIA_SMI = next((p for p in ("/usr/bin/nvidia-smi", "/usr/local/nvidia/bin/nvidia-smi") if os.path.exists(p)),
                  "/usr/bin/nvidia-smi")


@functools.lru_cache(maxsize=4)
def _resolve_gpu_id(env_val):
    try:
        uuid = gpuhealth.resolve_target_uuid(cuda_visible_devices=env_val)
        if uuid:
            return uuid
    except Exception:
        pass
    if env_val and env_val.strip():
        return next((tok.strip() for tok in env_val.split(",") if tok.strip()), None)
    return None


def _nvidia_smi_cmd(*args):
    gpu_id = _resolve_gpu_id(os.environ.get("CUDA_VISIBLE_DEVICES"))
    return [NVIDIA_SMI, *(["-i", gpu_id] if gpu_id else ()), *args]


def gpu_compute_pids():
    try:
        res = subprocess.run(_nvidia_smi_cmd("--query-compute-apps=pid", "--format=csv,noheader"),
                             capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise HostUnfit("gpu", f"nvidia-smi failed: {e}") from e
    if res.returncode != 0:
        raise HostUnfit("gpu", f"nvidia-smi failed: {res.stderr.strip()}")
    return [int(p) for p in res.stdout.split() if p.strip().isdigit()]


def gpu_state():
    try:
        res = subprocess.run(_nvidia_smi_cmd("--query-gpu=clocks.sm,clocks.max.sm,temperature.gpu,"
                                             "clocks_throttle_reasons.active", "--format=csv,noheader"),
                             capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return res.stdout.strip().splitlines()[0] if res.returncode == 0 and res.stdout.strip() else None


def wait_gpu_idle(timeout=60.0):
    deadline = time.monotonic() + timeout
    while gpu_compute_pids():
        if time.monotonic() > deadline:
            raise InfraError(f"GPU still has compute processes after cleanup: {gpu_compute_pids()}")
        time.sleep(0.5)


class Freezer:

    def __init__(self, role, uid, mem_cap=None):
        self.uid = uid
        self.path = None
        self.leader = None
        self.memory_max = "no worker cgroup"
        self.fail = SubmissionError if role.startswith("submission") else InfraError
        try:
            if (CGROUP_ROOT / "cgroup.controllers").exists():
                p = CGROUP_ROOT / f"ssm-run-{role}-{secrets.token_hex(4)}"
                p.mkdir()
                if (p / "cgroup.freeze").exists():
                    self.path = p
                    self.memory_max = self._memory_max(p, mem_cap)
                else:
                    p.rmdir()
        except OSError:
            self.path = None
        self.mode = "cgroup" if self.path else "sigstop"

    @staticmethod
    def _memory_max(p, cap):
        if not cap:
            return "no cap"
        if not (p / "memory.max").exists():
            try:
                if "memory" in (CGROUP_ROOT / "cgroup.controllers").read_text().split() and \
                        "memory" not in (CGROUP_ROOT / "cgroup.subtree_control").read_text().split():
                    (CGROUP_ROOT / "cgroup.subtree_control").write_text("+memory")
            except OSError as e:
                return f"memory controller not enabled ({e.strerror})"
        if not (p / "memory.max").exists():
            return "memory controller not available"
        try:
            (p / "memory.max").write_text(str(int(cap)))
        except OSError as e:
            return f"memory.max write failed ({e.strerror})"
        return f"memory.max {int(cap)}"

    def add(self, pid):
        self.leader = pid
        if self.path:
            (self.path / "cgroup.procs").write_text(str(pid))

    def oom_kills(self):
        try:
            for line in (self.path / "memory.events").read_text().splitlines():
                if line.startswith("oom_kill "):
                    return int(line.split()[1])
        except (OSError, TypeError, ValueError):
            pass
        return 0

    def freeze(self, timeout=10.0, leader_alive=False):
        deadline = time.monotonic() + timeout
        if self.path:
            (self.path / "cgroup.freeze").write_text("1")
            while b"frozen 1" not in (self.path / "cgroup.events").read_bytes():
                if time.monotonic() > deadline:
                    raise self.fail("the worker's processes did not stop within %.0f s" % timeout)
                time.sleep(0.0002)
            return
        first = True
        while True:
            moved = False
            pids = uid_pids(self.uid)
            if first and leader_alive and self.leader is not None and self.leader not in pids:
                try:
                    os.kill(self.leader, 0)
                    alive = proc_state(Path(f"/proc/{self.leader}/stat").read_bytes()) not in (b"Z", b"X")
                except (OSError, ProcessLookupError):
                    alive = False
                if alive:
                    raise InfraError(f"the process scan does not see the worker (pid {self.leader})")
            first = False
            for pid in pids:
                try:
                    states = [proc_state(Path(f"/proc/{pid}/stat").read_bytes())]
                    try:
                        for task in os.listdir(f"/proc/{pid}/task"):
                            states.append(proc_state(Path(f"/proc/{pid}/task/{task}/stat").read_bytes()))
                    except (PermissionError, FileNotFoundError):
                        pass
                    if any(st not in (b"T", b"t", b"Z", b"X") for st in states):
                        os.kill(pid, signal.SIGSTOP)
                        moved = True
                except (FileNotFoundError, ProcessLookupError):
                    moved = True
            if not moved:
                return
            if time.monotonic() > deadline:
                raise self.fail("the worker's processes did not stop within %.0f s" % timeout)

    def thaw(self):
        if self.path:
            (self.path / "cgroup.freeze").write_text("0")
            return
        for pid in uid_pids(self.uid):
            try:
                os.kill(pid, signal.SIGCONT)
            except ProcessLookupError:
                pass

    def close(self):
        if self.path:
            try:
                if (self.path / "cgroup.kill").exists():
                    (self.path / "cgroup.kill").write_text("1")
                (self.path / "cgroup.freeze").write_text("0")
                deadline = time.monotonic() + 60
                while (self.path / "cgroup.procs").read_bytes().strip() or \
                        b"populated 1" in (self.path / "cgroup.events").read_bytes():
                    if time.monotonic() > deadline:
                        raise self.fail("the worker cgroup still has processes after cgroup.kill")
                    time.sleep(0.1)
                while True:
                    try:
                        self.path.rmdir()
                        break
                    except OSError as e:
                        if e.errno != errno.EBUSY or time.monotonic() > deadline:
                            raise
                        time.sleep(0.2)
            except OSError as e:
                raise InfraError(f"could not remove the worker cgroup: {e}")


class _LineHelper:

    name = "helper"

    def _init_lines(self):
        self._buf = b""
        self.over = None
        self.throttle = None
        self.error = None

    def _lines(self, timeout):
        fd = self.proc.stdout.fileno()
        out = []
        deadline = time.monotonic() + timeout
        while True:
            left = max(0.0, deadline - time.monotonic())
            ready, _, _ = select.select([fd], [], [], left)
            if not ready:
                break
            data = os.read(fd, 65536)
            if not data:
                if not self.error:
                    self.error = f"{self.name} exited (status {self.proc.poll()})"
                break
            self._buf += data
            if len(self._buf) > (1 << 20):
                self.error = f"{self.name} sent an oversized reply"
                break
            if b"\n" in self._buf:
                break
        while b"\n" in self._buf:
            raw, self._buf = self._buf.split(b"\n", 1)
            line = raw.decode(errors="replace").strip()
            if line.startswith("over "):
                self.over = self.over or line[5:]
            elif line.startswith("throttle "):
                self.throttle = self.throttle or line[9:]
            elif line.startswith("error"):
                self.error = self.error or line[6:]
            else:
                out.append(line)
        return out

    def events(self):
        self._pending = getattr(self, "_pending", []) + self._lines(0)

    def raise_error(self):
        raise HostUnfit("sampler", f"{self.name}: {self.error}")

    def _ask(self, cmd, timeout=30):
        if self.error:
            self.raise_error()
        try:
            self.proc.stdin.write(cmd.encode() + b"\n")
            self.proc.stdin.flush()
        except OSError as e:
            raise HostUnfit("sampler", f"{self.name} is gone ({e}; status {self.proc.poll()})")
        deadline = time.monotonic() + timeout
        pending = getattr(self, "_pending", [])
        while True:
            if self.error:
                self.raise_error()
            if pending:
                self._pending = pending[1:]
                return pending[0]
            left = deadline - time.monotonic()
            if left <= 0:
                raise HostUnfit("sampler", f"{self.name} did not answer {cmd!r}")
            pending = self._lines(left)

    def close(self):
        try:
            self.proc.stdin.write(b"quit\n")
            self.proc.stdin.flush()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()


class GpuMemory(_LineHelper):

    name = "the GPU memory sampler"

    def __init__(self):
        self._init_lines()
        self.proc = subprocess.Popen([PYTHON, "-I", "-s", "-B", str(HERE / "gpumem.py")], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, env=dict(os.environ), start_new_session=True)
        try:
            lines = []
            deadline = time.monotonic() + 120
            while not lines and not self.error and time.monotonic() < deadline:
                lines = self._lines(deadline - time.monotonic())
            if self.error or not lines or not lines[0].startswith("ready "):
                raise HostUnfit("sampler", f"GPU memory sampler did not start: {self.error or lines}")
            self.base = int(lines[0].split()[1])
        except BaseException:
            self.close()
            raise

    def watch(self, uid, cap):
        self.over = None
        self.throttle = None
        if self._ask(f"watch {uid} {int(cap)}") != "ok":
            raise HostUnfit("sampler", "GPU memory sampler gave an unexpected reply")

    def throttle_start(self):
        self.throttle = None
        if self._ask("throttle_start") != "ok":
            raise HostUnfit("sampler", "GPU memory sampler gave an unexpected reply to throttle_start")

    def throttle_stop(self):
        line = self._ask("throttle_stop")
        if not line.startswith("throttle_status "):
            raise HostUnfit("sampler", f"GPU memory sampler gave an unexpected reply: {line}")
        try:
            return json.loads(line[len("throttle_status "):])
        except ValueError as e:
            raise HostUnfit("sampler", f"GPU memory sampler sent unreadable throttle status: {e}") from e

    def peak(self):
        line = self._ask("peak")
        if not line.startswith("peak "):
            raise HostUnfit("sampler", f"GPU memory sampler gave an unexpected reply: {line}")
        return [int(x) for x in line.split()[1:4]]

    def now(self):
        line = self._ask("now")
        if not line.startswith("now "):
            raise HostUnfit("sampler", f"GPU memory sampler gave an unexpected reply: {line}")
        return int(line.split()[1])


class MemWatch(_LineHelper):

    name = "the host memory watcher"

    def __init__(self, uid, mem_cap, disk_cap, disk_dirs=(), shmem_in_anon=0, disk_every=2.0, cgroup=None,
                 fail=InfraError):
        self.fail = fail
        self._init_lines()
        cmd = [PYTHON, "-I", "-s", "-B", str(HERE / "memwatch.py"), str(uid), str(int(mem_cap)), str(int(disk_cap)),
               "--mode", "auto", "--shmem-in-anon", str(shmem_in_anon), "--disk-every", str(disk_every)]
        for d in disk_dirs:
            cmd += ["--disk-dir", str(d)]
        if cgroup:
            cmd += ["--cgroup", str(cgroup)]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=dict(os.environ),
                                     start_new_session=True)
        try:
            lines = []
            deadline = time.monotonic() + 60
            while not lines and not self.error and time.monotonic() < deadline:
                lines = self._lines(deadline - time.monotonic())
            if self.error or not lines or not lines[0].startswith("ready "):
                raise HostUnfit("sampler", f"the host memory watcher did not start: {self.error or lines}")
            self.mode = lines[0].split()[1]
            self.source = lines[0].split(" ", 2)[2] if lines[0].count(" ") >= 2 else self.mode
        except BaseException:
            self.close()
            raise

    def raise_error(self):
        if self.over:
            raise self.fail(over_message(self.over))
        if self.error.startswith(f"RuntimeError: {UNACCOUNTABLE}:"):
            raise self.fail(f"the engine's own processes could not be accounted for: {self.error}")
        super().raise_error()

    def leader(self, pid):
        if self._ask(f"leader {pid}") != "ok":
            raise HostUnfit("sampler", "the host memory watcher gave an unexpected reply")

    def hold(self):
        if self._ask("hold") != "ok":
            raise HostUnfit("sampler", "the host memory watcher gave an unexpected reply")

    def peak(self):
        line = self._ask("peak")
        if not line.startswith("peak "):
            raise HostUnfit("sampler", f"the host memory watcher gave an unexpected reply: {line}")
        mem, disk, unreadable, scans, view, rss, lost = (int(x) for x in line.split()[1:])
        return {"host_mem_peak": mem, "disk_peak": disk, "free_space_lost_peak": lost, "unreadable": unreadable, "scans": scans,
                "process_view_peak": view, "rss_fallback": rss}


def stage_tree(src_dir, role, skip_top=()):
    src = Path(src_dir)
    root = Path(tempfile.mkdtemp(prefix=f"ssm-pkg-{role}-", dir="/opt"))
    os.chmod(root, 0o755)
    try:
        _copy_checked(src, root, skip_top)
    except BaseException:
        shutil.rmtree(root, ignore_errors=True)
        raise
    for dirpath, dirnames, filenames in os.walk(root):
        for d in dirnames:
            os.chmod(os.path.join(dirpath, d), 0o555)
        os.chown(dirpath, 0, 0)
        for f in filenames:
            os.chown(os.path.join(dirpath, f), 0, 0)
    os.chmod(root, 0o555)
    return root


def _copy_checked(src, root, skip_top=()):
    if os.path.islink(src):
        raise SubmissionError(f"{src} is a symbolic link")
    for dirpath, dirnames, filenames in os.walk(src, followlinks=False):
        rel = Path(dirpath).relative_to(src)
        dirnames[:] = sorted(d for d in dirnames if d != "__pycache__" and not (rel == Path(".") and d in skip_top))
        for name in dirnames + sorted(filenames):
            st = os.lstat(os.path.join(dirpath, name))
            if stat.S_ISLNK(st.st_mode):
                raise SubmissionError(f"{rel / name} is a symbolic link")
            if name in dirnames:
                if not stat.S_ISDIR(st.st_mode):
                    raise SubmissionError(f"{rel / name} is not a directory")
                os.mkdir(root / rel / name, 0o755)
                continue
            if rel == Path(".") and name in skip_top:
                continue
            if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
                raise SubmissionError(f"{rel / name} is not a regular file with one link")
            fd = os.open(os.path.join(dirpath, name), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            try:
                fst = os.fstat(fd)
                if not stat.S_ISREG(fst.st_mode) or (fst.st_dev, fst.st_ino) != (st.st_dev, st.st_ino):
                    raise SubmissionError(f"{rel / name} changed while it was staged")
                with os.fdopen(os.dup(fd), "rb") as fin, open(root / rel / name, "wb") as fout:
                    shutil.copyfileobj(fin, fout)
            finally:
                os.close(fd)
            os.chmod(root / rel / name, 0o555 if st.st_mode & 0o111 else 0o444)


def stage_worker_code():
    root = Path(tempfile.mkdtemp(prefix="ssm-worker-", dir="/opt"))
    for name in ("worker.py", "channel.py", "common.py"):
        shutil.copy(HERE / name, root / name)
        os.chmod(root / name, 0o444)
    os.chmod(root, 0o555)
    return root


def sealed_memfd(name, size):
    fd = os.memfd_create(name, os.MFD_ALLOW_SEALING)
    os.ftruncate(fd, size)
    fcntl.fcntl(fd, fcntl.F_ADD_SEALS, fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_GROW | fcntl.F_SEAL_SEAL)
    return fd


def libcuda_dir():
    try:
        out = subprocess.run(["/sbin/ldconfig", "-p"], capture_output=True, timeout=30).stdout.decode(errors="replace")
        for line in out.splitlines():
            if "libcuda.so.1" in line and os.path.exists(line.split()[-1]):
                return os.path.dirname(line.split()[-1])
    except (OSError, subprocess.SubprocessError):
        pass
    for d in os.environ.get("LD_LIBRARY_PATH", "").split(":") + [
            "/usr/local/nvidia/lib64", "/usr/local/nvidia/lib", "/usr/lib/x86_64-linux-gnu", "/usr/lib64", "/lib64"]:
        if d and os.path.exists(os.path.join(d, "libcuda.so.1")):
            return d
    return None


LIBCUDA_DIR = libcuda_dir()


def worker_env(home):
    env = {
        "OPENBLAS_NUM_THREADS": WORKER_THREADS, "OMP_NUM_THREADS": WORKER_THREADS, "MKL_NUM_THREADS": WORKER_THREADS,
        "PATH": "/opt/venv/bin:/usr/local/cuda/bin:/usr/bin:/bin",
        "HOME": str(home),
        "TMPDIR": str(home / "tmp"),
        "TRITON_CACHE_DIR": str(home / "triton"),
        "TORCHINDUCTOR_CACHE_DIR": str(home / "inductor"),
        "CUDA_CACHE_PATH": str(home / "cuda"),
        "TORCH_EXTENSIONS_DIR": str(home / "extensions"),
        "XDG_CACHE_HOME": str(home / ".cache"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "LANG": "C.UTF-8",
        **TOOLCHAIN_ENV,
    }
    if LIBCUDA_DIR:
        env["LD_LIBRARY_PATH"] = env["LD_LIBRARY_PATH"] + ":" + LIBCUDA_DIR
        env["TRITON_LIBCUDA_PATH"] = LIBCUDA_DIR
    for key in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES"):
        if key in os.environ:
            env[key] = os.environ[key]
    return env


def make_home(role, uid):
    home = Path(tempfile.mkdtemp(prefix=f"ssm-home-{role}-", dir="/tmp"))
    os.chmod(home, 0o700)
    (home / "tmp").mkdir()
    for p in (home, home / "tmp"):
        os.chown(p, uid, uid)
    return home


def parse_reply(data):
    if not isinstance(data, bytes) or not data or len(data) > (1 << 16):
        return None
    try:
        reply = json.loads(data, parse_int=lambda t: None, parse_float=lambda t: None, parse_constant=lambda t: None)
        if not isinstance(reply, dict) or type(reply.get("ok")) is not bool or set(reply) - {"ok", "error"}:
            return None
        if "error" in reply and not isinstance(reply["error"], str):
            return None
        return reply
    except (ValueError, RecursionError, TypeError, MemoryError):
        return None


COMPILED_MAGIC = (b"\x7fELF", b"\x50\xed\x55\xba", b"!<arch>", b"\x7fCUBIN")


def is_source(path):
    if path.name not in SOURCE_NAMES and path.suffix not in SOURCE_SUFFIXES:
        return False
    with open(path, "rb") as f:
        return not f.read(8).startswith(COMPILED_MAGIC)


class Records:

    def __init__(self, requests):
        self.max_new = {r["id"]: int(r["max_new_tokens"]) for r in requests}
        self.state = dict.fromkeys(self.max_new, 1)
        self.spans = {rid: [] for rid in self.max_new}
        self.open = len(self.state)
        self.off = 0
        self.n_records = 0

    def feed(self, priv, pos):
        state = self.state
        off = self.off
        try:
            while off + 12 <= pos:
                kind, rid, n = struct.unpack_from("<iii", priv, off)
                st = state.get(rid)
                if kind == common.KIND_EMIT:
                    if n < 0 or n > common.RING_CAP // 4:
                        return f"an emit record for request {rid} has a length of {n}"
                    end = off + 12 + 4 * n
                    if end > pos:
                        break
                    if st is None:
                        return f"tokens were emitted for request id {rid}, which is not in the batch"
                    if st == 2:
                        return f"tokens were emitted for request {rid} after its finish"
                    if n:
                        self.spans[rid].append((off // 4 + 3, n))
                    off = end
                elif kind == common.KIND_FINISH:
                    if st is None:
                        return f"finish was called for request id {rid}, which is not in the batch"
                    if st == 2:
                        return f"request {rid} was finished twice"
                    if n != 0:
                        return f"a finish record for request {rid} has a length of {n}"
                    state[rid] = 2
                    self.open -= 1
                    off += 12
                else:
                    return f"an output record of unknown kind {kind}"
                self.n_records += 1
        finally:
            self.off = off
        return ""

    def outputs(self, priv):
        words = np.frombuffer(priv, dtype=np.int32)
        out, err = {}, ""
        for rid, spans in self.spans.items():
            toks = np.concatenate([words[a:a + n] for a, n in spans]) if spans else np.zeros(0, np.int32)
            if not err:
                if toks.size == 0:
                    err = f"request {rid} finished without any token"
                elif toks.size > self.max_new[rid]:
                    err = f"request {rid} has {toks.size} tokens, over its max_new_tokens of {self.max_new[rid]}"
                elif int(toks.min()) < 0 or int(toks.max()) >= common.VOCAB:
                    err = f"request {rid}: a token id is outside 0..{common.VOCAB - 1}"
            out[rid] = toks.tolist()
        return out, err


class Worker:

    def __init__(self, role, uid, logs_dir, mem_cap):
        self.role, self.uid = role, uid
        self.proc = None
        self.saved_msg = None
        self.home = make_home(role, uid)
        self.freezer = Freezer(role, uid, mem_cap)
        self.sock, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self.req_fd = sealed_memfd(f"ssm-requests-{role}", common.REQ_BYTES)
        self.req = mmap.mmap(self.req_fd, common.REQ_BYTES, flags=mmap.MAP_SHARED,
                             prot=mmap.PROT_READ | mmap.PROT_WRITE)
        np.frombuffer(self.req, dtype=np.uint8).fill(0)
        self.ring_fd = sealed_memfd(f"ssm-ring-{role}", common.RING_BYTES)
        self.ring = mmap.mmap(self.ring_fd, common.RING_BYTES, flags=mmap.MAP_SHARED,
                              prot=mmap.PROT_READ | mmap.PROT_WRITE)
        np.frombuffer(self.ring, dtype=np.uint8).fill(0)
        self.head = np.frombuffer(self.ring, dtype=np.int64, count=2)
        self.log_path = Path(logs_dir) / f"{role}.log"
        self._child = child

    def spawn(self, package_parent, worker_dir, model_dir, cpus):
        role, uid, child = self.role, self.uid, self._child
        env = worker_env(self.home)
        ro_fd = os.open(f"/proc/self/fd/{self.req_fd}", os.O_RDONLY)
        out_w, self.relay = start_relay(self.log_path)
        try:
            self.t_spawn = time.monotonic()
            self.proc = subprocess.Popen(
                [PYTHON, "-I", "-s", "-B", str(worker_dir / "worker.py"), str(package_parent), str(child.fileno()),
                 role, str(model_dir), str(ro_fd), str(self.ring_fd)],
                pass_fds=[child.fileno(), ro_fd, self.ring_fd], env=env, cwd=str(self.home), user=uid, group=uid,
                extra_groups=[], preexec_fn=_preexec(cpus), stdin=subprocess.DEVNULL, stdout=out_w, stderr=out_w,
            )
        finally:
            os.close(out_w)
            os.close(ro_fd)
            child.close()
        self.freezer.add(self.proc.pid)

    def start(self):
        try:
            self.sock.send(b"start")
        except OSError as e:
            raise InfraError(f"could not start the {self.role} worker: {e}") from e

    def message(self):
        if self.saved_msg is not None:
            return self.saved_msg
        self.saved_msg = self._read_message()
        return self.saved_msg

    def _read_message(self):
        try:
            data = self.sock.recv(1 << 16, socket.MSG_DONTWAIT)
        except (BlockingIOError, InterruptedError):
            return None
        except OSError:
            return {"ok": False, "error": "the connection to the worker failed"}
        if not data:
            return {"ok": False, "error": f"worker exited (status {self.proc.poll()})"}
        return parse_reply(data) or {"ok": False, "error": "the worker sent an unreadable reply"}

    def terminate(self, fail):
        if self.proc is not None:
            try:
                self.proc.kill()
            except ProcessLookupError:
                pass
        kill_uid(self.uid, fail=fail)

    def close(self):
        self.sock.close()
        try:
            self._child.close()
        except OSError:
            pass
        self.freezer.close()
        if self.proc is not None:
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                raise InfraError(f"the {self.role} worker could not be reaped")
        del self.head
        for buf, fd in ((self.req, self.req_fd), (self.ring, self.ring_fd)):
            try:
                buf.close()
            except BufferError:
                pass
            os.close(fd)
        scrub_uid(self.uid)
        if getattr(self, "relay", None) is not None:
            try:
                self.relay.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.relay.kill()
                self.relay.wait()
        shutil.rmtree(self.home, ignore_errors=True)


def load_sets(sets_dir, names, workloads):
    out = {}
    for wl in workloads:
        for name in names:
            path = Path(sets_dir) / wl / f"{name}.json"
            d = json.loads(path.read_text())
            reqs = d["requests"]
            if d.get("workload") != wl or d.get("set") != name or not 1 <= len(reqs) <= common.MAX_REQUESTS:
                raise InfraError(f"{path}: unexpected header or request count")
            seen = set()
            for r in reqs:
                ok = (type(r["id"]) is int and 0 <= r["id"] < 2 ** 31 and r["id"] not in seen
                      and type(r["seed"]) is int and 0 <= r["seed"] < 2 ** 64
                      and type(r["max_new_tokens"]) is int and r["max_new_tokens"] >= 1
                      and type(r["eos_stops"]) is bool and isinstance(r["stop"], list)
                      and all(isinstance(s, str) and s for s in r["stop"])
                      and 1 <= len(r["prompt"]) <= common.MAX_PROMPT
                      and all(type(t) is int and 0 <= t < common.VOCAB for t in r["prompt"]))
                if not ok:
                    raise InfraError(f"{path}: request {r.get('id')!r} is malformed")
                seen.add(r["id"])
            out[(wl, name)] = reqs
    return out


class Session:
    def __init__(self, args):
        self.run_deadline = time.monotonic() + args.run_limit_s
        self.args = args
        self.workloads = ("W2",) if args.quick else WORKLOADS
        names = [n for n in args.set_names.split(",") if n]
        if not names:
            raise InfraError("no request sets were named")
        self.set_names = names[:1] if args.quick else names
        self.sets = load_sets(args.sets, self.set_names, self.workloads)
        self.encoded = {k: common.encode_requests(v) for k, v in self.sets.items()}
        self.store = Path(tempfile.mkdtemp(prefix="ssm-run-store-", dir="/opt"))
        os.chmod(self.store, 0o700)
        SEALED.append(self.store)
        self.outputs_dir = self.store / "outputs"
        self.logs_dir = self.store / "logs"
        for d in (self.outputs_dir, self.logs_dir):
            d.mkdir(mode=0o700)
        self.details = {"runs": {}, "libcuda_dir": LIBCUDA_DIR, "quick": bool(args.quick),
                        "sets": list(self.set_names), "workloads": list(self.workloads)}
        self.staged = [self.store]
        self.submission_started = False
        self.cand_error = None
        self.restore_submission = None
        self.hidden_trees = []
        self.gpu_mem = None
        self.shmem_in_anon = 0
        self.done_outputs = []
        cpus = sorted(os.sched_getaffinity(0))
        self.all_cpus = set(cpus)
        self.parent_cpus = {cpus[-1]} if len(cpus) >= 2 else set(cpus)
        self.worker_cpus = set(cpus[:-1]) if len(cpus) >= 2 else set(cpus)
        self.priv = np.empty(common.RING_CAP, dtype=np.uint8)
        self.priv.fill(0)

    def run_once(self, phase, uid, package_parent, wl, set_name, init_limit, run_limit, fail):
        reqs = self.sets[(wl, set_name)]
        key = f"{set_name}/{wl}/{phase}"
        info = self.details["runs"].setdefault(key, {})
        info["batch"] = f"{set_name} {wl} {phase}"
        info["gpu_before"] = gpu_state()
        is_sub = phase.startswith("submission")
        if is_sub:
            self.submission_started = True
        w = mw = None
        primary = None
        result = None
        try:
            if self.gpu_mem:
                self.gpu_mem.watch(uid, LIMITS["gpu_mem_bytes"])
            w = Worker(phase, uid, self.logs_dir, LIMITS["host_mem_bytes"])
            info["freeze"] = w.freezer.mode
            mw = MemWatch(uid, LIMITS["host_mem_bytes"], LIMITS["run_disk_bytes"], shmem_in_anon=self.shmem_in_anon,
                          cgroup=w.freezer.path, fail=fail)
            info.update(memory_watch=mw.mode, memory_source=mw.source, memory_max=w.freezer.memory_max)
            w.spawn(package_parent, self.worker_dir, self.args.model, self.worker_cpus)
            mw.leader(w.proc.pid)
            w.start()
            err = self._wait_ready(w, mw, init_limit)
            if not err:
                info["init_s"] = round(time.monotonic() - w.t_spawn, 3)
                result, err = self._serve(w, mw, reqs, wl, set_name, run_limit, info)
            if err:
                raise fail(f"{set_name} {wl} {phase}: {err}")
        except BaseException as error:
            primary = error
            raise
        finally:
            over = ""
            if w is not None or mw is not None:
                try:
                    over = self._close_run(w, mw, uid, fail, info, primary)
                except Exception as ce:
                    if primary is None:
                        raise
                    log(f"note: cleanup after {phase} failed as well: {ce}")
                    self.details.setdefault("cleanup_errors", []).append(f"{key}: {ce}")
                if w is not None and w.proc is not None and (is_sub or primary is not None):
                    log_tail(w.log_path, f"{set_name} {wl} {phase}")
            if over and (primary is None or type(primary) in (SubmissionError, InfraError)):
                raise fail(f"{info['batch']}: {over}")
        seconds, outputs, ntok = result
        log(f"   {set_name} {wl} {phase}: {seconds:.3f} s, {ntok} tokens; init {info.get('init_s', 0):.1f} s, GPU peak "
            f"{info.get('gpu_peak_gib', 0):.2f} GiB, host peak {info.get('host_mem_peak_gib', 0):.2f} GiB; GPU before "
            f"[{info.get('gpu_before')}], after [{info.get('gpu_after')}]")
        return seconds, outputs

    def _events(self, w, mw):
        mw.events()
        if mw.error:
            mw.raise_error()
        if mw.over:
            return over_message(mw.over)
        if self.gpu_mem:
            self.gpu_mem.events()
            if self.gpu_mem.error:
                raise HostUnfit("sampler", f"GPU memory sampling failed: {self.gpu_mem.error}")
            if self.gpu_mem.throttle:
                raise HostUnfit("gpu_throttle", f"sustained GPU throttling during run: {self.gpu_mem.throttle}")
            if self.gpu_mem.over:
                return f"GPU memory reached {int(self.gpu_mem.over) / GIB:.2f} GiB, over the " \
                       f"{LIMITS['gpu_mem_bytes'] / GIB:.0f} GiB limit"
        msg = w.message()
        if msg is not None:
            if msg.get("ok"):
                return "serve() returned before every request was finished"
            return "serve() raised:\n" + msg.get("error", "")
        if w.proc.poll() is not None:
            return f"the worker exited (status {w.proc.poll()})"
        return ""

    def _wait_ready(self, w, mw, limit):
        deadline = w.t_spawn + limit
        while w.head[1] == 0:
            err = self._events(w, mw)
            if err:
                return f"before channel.poll(): {err}"
            if time.monotonic() > deadline:
                return f"channel.poll() was not called within {limit:.0f} s of the process start"
            time.sleep(0.001)
        return ""

    def _serve(self, w, mw, reqs, wl, set_name, limit, info):
        rec = Records(reqs)
        staged = self.encoded[(wl, set_name)]
        priv = self.priv
        src = np.frombuffer(w.ring, dtype=np.uint8)
        head = w.head
        go = np.frombuffer(w.req, dtype=np.int64, count=1)
        poll_s = LIMITS["poll_s"]
        err = ""
        last = 0
        if self.gpu_mem:
            self.gpu_mem.throttle_start()
        t0 = time.monotonic()
        w.req[8:8 + len(staged)] = staged
        go[0] = 1
        deadline = t0 + limit
        idle = 0
        while True:
            pos = int(head[0])
            if pos != last:
                if pos < last or pos > common.RING_CAP or pos % 4:
                    err = f"the output write position moved to {pos} (from {last})"
                    break
                priv[last:pos] = src[common.RING_HEADER + last:common.RING_HEADER + pos]
                last = pos
                err = rec.feed(priv, pos)
                if err or rec.open == 0:
                    break
                if time.monotonic() > deadline:
                    err = f"not every request finished within the limit of {limit:.1f} s"
                    break
                continue
            idle += 1
            if idle & 7 == 0:
                if time.monotonic() > deadline:
                    err = f"not every request finished within the limit of {limit:.1f} s"
                    break
                err = self._events(w, mw)
                if err:
                    capped = mw.over or (self.gpu_mem is not None and self.gpu_mem.over)
                    if int(head[0]) != last and not capped:
                        err = ""
                        continue
                    break
            time.sleep(poll_s)
        alive = w.proc.poll() is None
        try:
            w.freezer.freeze(leader_alive=alive)
        except OSError as e:
            raise InfraError(f"stopping the worker failed: {e}") from e
        pos = int(head[0])
        if not err:
            if pos < last or pos > common.RING_CAP or pos % 4:
                err = f"the output write position moved to {pos} (from {last})"
            else:
                priv[last:pos] = src[common.RING_HEADER + last:common.RING_HEADER + pos]
        t_end = time.monotonic()
        seconds = t_end - t0
        info["run_s"] = round(seconds, 4)
        tstat = None
        if self.gpu_mem:
            tstat = self.gpu_mem.throttle_stop()
            info["gpu_throttle"] = tstat
        info["gpu_after"] = gpu_state()
        if tstat is not None and tstat.get("tripped"):
            raise HostUnfit("gpu_throttle", f"sustained GPU throttling during run: {tstat['reason']}",
                            throttle=tstat)
        if err:
            return None, err
        err = rec.feed(priv, pos)
        if not err and rec.off != pos:
            err = "the last output record is incomplete"
        if not err:
            err = self._after_last_finish(w, rec, priv, src, head, pos)
        mw.hold()
        if err:
            return None, err
        outputs, err = rec.outputs(priv[:pos])
        if err:
            return None, err
        ntok = sum(len(v) for v in outputs.values())
        info.update(tokens=ntok, records=rec.n_records, output_bytes=pos)
        return (seconds, outputs, ntok), ""

    def _after_last_finish(self, w, rec, priv, src, head, pos, grace=1.0):
        try:
            w.freezer.thaw()
        except OSError as e:
            raise InfraError(f"resuming the worker failed: {e}") from e
        deadline = time.monotonic() + grace
        msg = None
        while time.monotonic() < deadline:
            msg = w.message()
            if msg is not None or w.proc.poll() is not None:
                break
            time.sleep(0.005)
        try:
            w.freezer.freeze(leader_alive=w.proc.poll() is None)
        except OSError as e:
            raise InfraError(f"stopping the worker failed: {e}") from e
        now = int(head[0])
        if not np.array_equal(src[common.RING_HEADER:common.RING_HEADER + pos], priv[:pos]):
            return "the output changed after the last request finished (it was still being written)"
        if now != pos:
            if now < pos or now > common.RING_CAP or now % 4:
                return f"the output write position moved to {now} after the last finish"
            extra = np.empty(now, dtype=np.uint8)
            extra[:pos] = priv[:pos]
            extra[pos:now] = src[common.RING_HEADER + pos:common.RING_HEADER + now]
            return rec.feed(extra, now) or "output records were written after the last finish"
        if msg is not None and not msg.get("ok"):
            return "serve() raised after the last finish:\n" + msg.get("error", "")
        return ""

    def _close_run(self, w, mw, uid, fail, info, primary):
        over = ""
        sampler_error = None
        if w is not None and w.freezer.oom_kills():
            over = f"host memory reached the {LIMITS['host_mem_bytes'] / GIB:.0f} GiB limit (the worker cgroup's " \
                   "memory.max made the kernel kill it)"
            info["oom_kill"] = True
        try:
            with self.cleanup_guard():
                if mw is not None:
                    try:
                        peaks = mw.peak()
                        info.update(host_mem_peak_gib=round(peaks["host_mem_peak"] / GIB, 3),
                                    disk_peak_gib=round(peaks["disk_peak"] / GIB, 3),
                                    free_space_lost_peak_gib=round(peaks["free_space_lost_peak"] / GIB, 3),
                                    unreadable_processes=peaks["unreadable"], memory_scans=peaks["scans"],
                                    process_view_peak_gib=round(peaks["process_view_peak"] / GIB, 3),
                                    rss_fallback_processes=peaks["rss_fallback"])
                        if mw.over and not over:
                            over = over_message(mw.over)
                    finally:
                        mw.close()
                if self.gpu_mem:
                    charged, device, procs = self.gpu_mem.peak()
                    info.update(gpu_peak_gib=round(charged / GIB, 3), gpu_device_peak_gib=round(device / GIB, 3),
                                gpu_process_peak_gib=round(procs / GIB, 3))
                    if charged > LIMITS["gpu_mem_bytes"] and not over:
                        over = f"GPU memory reached {charged / GIB:.2f} GiB, over the " \
                               f"{LIMITS['gpu_mem_bytes'] / GIB:.0f} GiB limit"
        except Exception as e:
            sampler_error = e
        finally:
            with self.cleanup_guard(termination=True):
                if w is not None:
                    w.terminate(fail)
                else:
                    kill_uid(uid, fail=fail)
            with self.cleanup_guard():
                if w is not None:
                    w.close()
                reap_orphans((self.args.worker_uid, self.args.starter_uid))
        if sampler_error is not None:
            raise sampler_error
        with self.cleanup_guard():
            self.wait_gpu_back(fail)
        return over

    def wait_gpu_back(self, fail):
        if not self.gpu_mem:
            return
        deadline = time.monotonic() + LIMITS["gpu_settle_s"]
        while True:
            pids = gpu_compute_pids()
            used = self.gpu_mem.now()
            if not pids and used <= LIMITS["gpu_settle_bytes"]:
                return
            if time.monotonic() > deadline:
                raise fail(f"the GPU was not back to its state before the run {LIMITS['gpu_settle_s']:.0f} s after it"
                           f" ended: compute processes {pids}, {used / GIB:.2f} GiB of device memory in use")
            time.sleep(0.25)

    def cleanup_guard(self, *, termination=False):
        now = time.monotonic()
        deadline = min(now + CLEANUP_LIMIT_S, self.run_deadline - PERSIST_RESERVE_S)
        return wall_deadline(deadline, InfraError("worker cleanup timed out"), cleanup=True)

    def starter_run(self, phase, wl, set_name):
        try:
            seconds, _ = self.run_once(phase, self.args.starter_uid, self.starter_root, wl, set_name,
                                       LIMITS["starter_init_s"], LIMITS["starter_run_s"], InfraError)
            if not math.isfinite(seconds) or seconds <= 0:
                raise InfraError(f"unusable starter time {seconds!r}")
            return seconds
        except InfraError as e:
            if self.submission_started:
                e.starter_after_submission = True
            raise

    def submission_run(self, wl, set_name, limit):
        seconds, outputs = self.run_once("submission", self.args.worker_uid, self.submission_root / PACKAGE_DIR, wl,
                                         set_name, LIMITS["init_s"], limit, SubmissionError)
        self.store_outputs(wl, set_name, outputs)
        return seconds

    def store_outputs(self, wl, set_name, outputs):
        d = self.outputs_dir / wl
        try:
            d.mkdir(mode=0o700, exist_ok=True)
            rec = {"out": {str(k): v for k, v in outputs.items()}, "finished": sorted(outputs), "anomalies": []}
            (d / f"{set_name}.json").write_text(json.dumps(rec))
        except OSError as e:
            raise HostUnfit("output_storage", f"the verifier could not store output: {e.strerror}") from e
        self.done_outputs.append((wl, set_name))

    def check_submission(self, sub):
        for p in (sub, sub / PACKAGE_DIR, sub / PACKAGE_DIR / "ssm_engine"):
            if p.is_symlink():
                raise SubmissionError(f"{p} is a symbolic link; symbolic links are not accepted")
        if not (sub / PACKAGE_DIR / "ssm_engine" / "__init__.py").is_file():
            raise SubmissionError(f"{sub}/{PACKAGE_DIR}/ssm_engine/__init__.py is missing")
        n_files = 0
        for dirpath, dirnames, filenames in os.walk(sub, followlinks=False):
            top = Path(dirpath) == sub
            for name in dirnames + filenames:
                p = Path(dirpath) / name
                if top and name == BUILD_DIR:
                    continue
                if p.is_symlink() or not (p.is_file() or p.is_dir()):
                    raise SubmissionError(f"submission contains {p}, which is not a regular file or directory"
                                          " (symbolic links are not accepted)")
            dirnames[:] = [d for d in dirnames if d != "__pycache__" and not (top and d == BUILD_DIR)]
            for name in filenames:
                p = Path(dirpath) / name
                if top and name == BUILD_DIR:
                    continue
                n_files += 1
                if not is_source(p):
                    raise SubmissionError(f"submission contains {p}, which is not a source or text file (allowed: "
                                          "Makefile, CMakeLists.txt and " + ", ".join(sorted(SOURCE_SUFFIXES)) + ")")
        if n_files > SUBMISSION_MAX_FILES:
            raise SubmissionError(f"submission holds {n_files} files, over the {SUBMISSION_MAX_FILES}-file limit")
        res = subprocess.run(["/usr/bin/du", "-sb", "--exclude=__pycache__", f"--exclude=./{BUILD_DIR}", "--", "."],
                             capture_output=True, text=True, timeout=600, cwd=str(sub))
        if res.returncode != 0:
            raise SubmissionError(f"could not measure the submission: {res.stderr.strip()[-500:]}")
        size = int(res.stdout.split()[0])
        if size > SUBMISSION_MAX_BYTES:
            raise SubmissionError(f"submission is {size / 2**20:.1f} MiB, over the 16 MiB limit")

    def build(self, root):
        uid = self.args.worker_uid
        out = root / BUILD_DIR
        out.mkdir(mode=0o755)
        os.chown(out, uid, uid)
        ph = self.details.setdefault("build", {})
        if (root / "build.sh").is_file():
            self.submission_started = True
            log("== build (build.sh)")
            self._run_build(root, out, uid, ph)
        self._seal_build(out, ph)
        SEALED.append(root)
        with self.cleanup_guard():
            scrub_uid(uid)
        return root

    def _seal_build(self, out, ph):
        try:
            bad = subprocess.run(["/usr/bin/find", str(out), "(", "-type", "l", "-o", "(", "!", "-type", "f", "!",
                                  "-type", "d", ")", "-o", "(", "-type", "f", "-links", "+1", ")", ")", "-print",
                                  "-quit"], capture_output=True, text=True, errors="backslashreplace", timeout=600)
            if bad.returncode != 0 or bad.stdout.strip():
                raise SubmissionError("the built submission was not accepted: build/ holds "
                                      f"{bad.stdout.strip() or bad.stderr.strip()[-300:]}, which is not a directory or "
                                      "a regular file with one link (symbolic links are not accepted)")
            stack = [str(out)]
            while stack:
                d = stack.pop()
                with os.scandir(d) as it:
                    for e in it:
                        p = os.path.join(d, e.name)
                        if len(os.fsencode(p)) >= PATH_MAX:
                            raise SubmissionError(f"the built submission was not accepted: build/ holds a path of "
                                                  f"{PATH_MAX} bytes or more")
                        if e.is_dir(follow_symlinks=False):
                            stack.append(p)
            res = subprocess.run(["/usr/bin/du", "-sPb", "--", str(out)], capture_output=True, text=True, timeout=600)
            if res.returncode != 0:
                raise SubmissionError(f"could not measure build/: {res.stderr.strip()[-500:]}")
            size = int(res.stdout.split()[0])
            ph["build_dir_bytes"] = size
            if size > LIMITS["build_disk_bytes"]:
                raise SubmissionError(f"build/ holds {size / 1e9:.3g} GB, over the "
                                      f"{LIMITS['build_disk_bytes'] / 1e9:.3g} GB limit")
            for cmd in (["/usr/bin/chown", "-R", "-h", "0:0", str(out)], ["/usr/bin/chmod", "-R", "a-w,a+rX", str(out)]):
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
                if r.returncode != 0:
                    raise SubmissionError(f"could not make build/ read-only: {r.stderr.strip()[-300:]}")
        except SubmissionError:
            raise
        except Exception as e:
            raise SubmissionError(f"could not check build/: {type(e).__name__}: {e}")

    def _run_build(self, pkg, out, uid, ph):
        home = make_home("build", uid)
        env = worker_env(home)
        limit = LIMITS["build_s"]
        mw = None
        proc = None
        primary = None
        try:
            if self.gpu_mem:
                self.gpu_mem.watch(uid, LIMITS["gpu_mem_bytes"])
            mw = MemWatch(uid, LIMITS["host_mem_bytes"], LIMITS["build_disk_bytes"], disk_dirs=[out],
                          shmem_in_anon=self.shmem_in_anon, disk_every=1.0, fail=SubmissionError)
            ph["memory_watch"] = mw.mode
            out_w, relay = start_relay(self.logs_dir / "build.log")
            t0 = time.monotonic()
            try:
                proc = subprocess.Popen(["/bin/bash", "build.sh"], cwd=str(pkg), env=env, user=uid, group=uid,
                                        extra_groups=[], preexec_fn=_preexec(self.worker_cpus),
                                        stdin=subprocess.DEVNULL, stdout=out_w, stderr=out_w, start_new_session=True)
            finally:
                os.close(out_w)
            mw.leader(proc.pid)
            rc, why = None, ""
            while True:
                rc = proc.poll()
                if rc is not None:
                    break
                mw.events()
                if mw.error:
                    mw.raise_error()
                if mw.over:
                    why = over_message(mw.over, during="build.sh")
                    break
                if self.gpu_mem:
                    self.gpu_mem.events()
                    if self.gpu_mem.error:
                        raise HostUnfit("sampler", f"GPU memory sampling failed during build.sh: {self.gpu_mem.error}")
                    if self.gpu_mem.over:
                        why = f"device memory reached {int(self.gpu_mem.over) / GIB:.2f} GiB during build.sh, over " \
                              f"the {LIMITS['gpu_mem_bytes'] / GIB:.0f} GiB limit"
                        break
                if time.monotonic() - t0 > limit:
                    why = f"build.sh did not finish within {limit:.0f} s"
                    break
                time.sleep(0.05)
            ph["build_s"] = round(time.monotonic() - t0, 3)
            peaks = mw.peak()
            ph.update(host_mem_peak_gib=round(peaks["host_mem_peak"] / GIB, 3),
                      disk_peak_gb=round(peaks["disk_peak"] / 1e9, 3),
                      free_space_lost_peak_gb=round(peaks["free_space_lost_peak"] / 1e9, 3))
            if mw.over and not why:
                why = over_message(mw.over, during="build.sh")
            if self.gpu_mem:
                charged = self.gpu_mem.peak()[0]
                ph["peak_gpu_mem_gib"] = round(charged / GIB, 3)
                if charged > LIMITS["gpu_mem_bytes"] and not why:
                    why = f"device memory reached {charged / GIB:.2f} GiB during build.sh, over the " \
                          f"{LIMITS['gpu_mem_bytes'] / GIB:.0f} GiB limit"
            if not why and rc != 0:
                why = f"build.sh exited with status {rc}"
        except BaseException as e:
            primary = e
            raise
        finally:
            try:
                try:
                    if mw is not None:
                        with self.cleanup_guard():
                            mw.close()
                finally:
                    with self.cleanup_guard(termination=True):
                        kill_uid(uid, fail=SubmissionError)
                        reap_orphans((uid,))
                with self.cleanup_guard():
                    if proc is not None:
                        try:
                            relay.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            relay.kill()
                    shutil.rmtree(home, ignore_errors=True)
                    self.wait_gpu_back(SubmissionError)
            except Exception as ce:
                if primary is None:
                    raise
                log(f"note: cleanup after build.sh failed as well: {ce}")
            log_tail(self.logs_dir / "build.log", "build.sh")
        if why:
            raise SubmissionError(why)

    def _check_tests_lock(self):
        prep = TESTS_ROOT / "prep"
        if prep.exists() or prep.is_symlink():
            raise HostUnfit("tests_lock", f"{prep} must not exist at runtime")
        for p in (TESTS_ROOT, HERE, Path(self.args.sets), Path(self.args.spec), Path(self.args.starter)):
            try:
                st = os.stat(p)
            except OSError as e:
                raise HostUnfit("tests_lock", f"cannot stat verifier path {p}: {e}") from e
            mode = stat.S_IMODE(st.st_mode)
            if st.st_uid != 0 or (mode & 0o077) != 0:
                raise HostUnfit(
                    "tests_lock",
                    f"verifier path {p} has unsafe owner/mode (uid={st.st_uid}, mode={oct(mode)}; "
                    "expected uid=0 and mode & 0o077 == 0)",
                )

    def prepare(self):
        self._check_tests_lock()
        sub = Path(self.args.submission)
        try:
            self.check_submission(sub)
        except SubmissionError:
            raise
        except Exception as e:
            raise SubmissionError(f"could not check the submission tree: {type(e).__name__}: {e}")
        try:
            self.submission_root = stage_tree(sub, "submission", skip_top=(BUILD_DIR,))
        except SubmissionError as e:
            raise SubmissionError(f"the submission was not accepted: {e}")
        except Exception as e:
            raise SubmissionError(f"could not copy the submission: {type(e).__name__}: {e}")
        self.staged.append(self.submission_root)
        PROTECTED.append(os.path.realpath(sub))
        self.worker_dir = stage_worker_code()
        self.staged.append(self.worker_dir)
        try:
            self.starter_root = stage_tree(self.args.starter, "starter")
        except SubmissionError as e:
            raise InfraError(f"could not stage the starter: {e}") from e
        self.staged.append(self.starter_root)
        SEALED.extend((self.worker_dir, self.starter_root))
        if not (self.starter_root / "ssm_engine" / "__init__.py").is_file():
            raise InfraError(f"{self.args.starter} holds no ssm_engine package")
        st = sub.stat()
        self.restore_submission = (sub, st.st_uid, st.st_gid, st.st_mode & 0o7777)
        self.close_to_workers(sub)
        os.chown(sub, 0, 0)
        os.chmod(sub, 0o700)
        for uid in (self.args.worker_uid, self.args.starter_uid):
            kill_uid(uid)
            scrub_uid(uid)
        try:
            self.gpu_mem = GpuMemory()
        except HostUnfit:
            raise
        except Exception as e:
            raise HostUnfit("sampler", f"NVML is unavailable: {e}")
        if gvisor():
            try:
                r = subprocess.run([PYTHON, "-I", "-s", "-B", str(HERE / "memwatch.py"), "--probe-shmem"],
                                   capture_output=True, text=True, timeout=60)
                self.shmem_in_anon = int(r.stdout.split()[-1])
            except (OSError, subprocess.SubprocessError, ValueError, IndexError) as e:
                raise HostUnfit("sampler", f"the shared-memory probe failed: {e}")
        self.details["shmem_in_anon"] = self.shmem_in_anon

    def close_to_workers(self, sub):
        keep = {os.path.realpath(self.args.model), os.path.realpath(sub)}
        entries = []
        dirs = ["/workspace"] if os.path.isdir("/workspace") else []
        while dirs:
            d = dirs.pop()
            for name in sorted(os.listdir(d)):
                p = os.path.join(d, name)
                real = os.path.realpath(p)
                if real in keep:
                    continue
                if any(k.startswith(real + "/") for k in keep) and os.path.isdir(p) and not os.path.islink(p):
                    dirs.append(p)
                else:
                    entries.append(p)
        for d in SHARED_TMP:
            try:
                entries += [os.path.join(d, name) for name in sorted(os.listdir(d))]
            except OSError:
                pass
        workers = {self.args.worker_uid, self.args.starter_uid}
        for p in entries:
            try:
                st = os.lstat(p)
                if stat.S_ISLNK(st.st_mode) or st.st_uid in workers or not st.st_mode & 0o007:
                    continue
                os.chmod(p, stat.S_IMODE(st.st_mode) & 0o7770)
            except FileNotFoundError:
                continue
            self.hidden_trees.append((p, stat.S_IMODE(st.st_mode), st.st_ino))
        self.details["closed_to_workers"] = len(self.hidden_trees)

    def model_stamp(self):
        out = []
        for p in sorted(Path(self.args.model).rglob("*")):
            if p.is_file():
                st = p.stat()
                out.append((str(p), st.st_size, st.st_mtime_ns, st.st_ino, st.st_mode))
        return out

    def closing_failed_twice(self, what, pair):
        self.details.setdefault("closing_failures", []).append({"batch": pair["key"], "what": what})
        raise HostUnfit("starter_closing", what)

    def closing_pass(self, pair):
        wl, name = pair["wl"], pair["set"]
        try:
            pair["t"].append(self.starter_run("starter_pass_2", wl, name))
            return False
        except HostUnfit:
            raise
        except InfraError as first:
            log(f"== the starter's closing pass failed ({first}); repeating it once in a fresh worker")
            self.details.setdefault("closing_first_failure", {})[pair["key"]] = str(first)
            try:
                pair["t"].append(self.starter_run("starter_pass_3", wl, name))
            except HostUnfit:
                raise
            except InfraError as second:
                self.closing_failed_twice(f"the starter's closing pass failed twice ({first}; then {second})", pair)
            return True

    def check_starter_pair(self, pair, repeated=False):
        rel = LIMITS["starter_pair_rel"]

        def drift():
            qa, qb = 1.0 / pair["t"][0], 1.0 / pair["t"][1]
            share = (qa - qb) / ((qa + qb) / 2) / rel
            return share < -1, share > 1, round(share, 3)

        slow_first, slow_later, share = drift()
        first_slow_vs_pass_2 = slow_first or repeated
        shares = self.details.setdefault("starter_pair_share", {}).setdefault(pair["key"], [])
        shares.append(share)
        if (slow_first or slow_later) and not repeated:
            log("== the starter passes differ by more than the allowed amount; repeating the closing pass once in a"
                " fresh worker")
            try:
                pair["t"][1] = self.starter_run("starter_pass_3", pair["wl"], pair["set"])
            except HostUnfit:
                raise
            except InfraError as e:
                if slow_first:
                    raise
                self.closing_failed_twice(f"the starter's closing pass was slow by more than {rel:.0%} and then "
                                          f"failed ({e})", pair)
            slow_first, slow_later, share = drift()
            shares.append(share)
        slow_first = slow_first and first_slow_vs_pass_2
        if slow_first:
            raise HostUnfit("starter_pair", "the starter's pass before the submission was slower than its pass after it"
                            " by more than the allowed amount", batch=pair["key"], share=share, rel_limit=rel,
                            times=[round(t, 4) for t in pair["t"]])
        if slow_later:
            self.details.setdefault("starter_closing", {})[pair["key"]] = {
                "share": share, "times": [round(t, 4) for t in pair["t"]]}
            self.closing_failed_twice(f"the starter ran slower after the submission than before it by more than "
                                      f"{rel:.0%}, twice", pair)

    def leftovers(self, files=True):
        found = []
        try:
            if uid_pids(self.args.worker_uid):
                found.append(f"processes of uid {self.args.worker_uid}")
        except OSError:
            pass
        try:
            if files:
                path = uid_owns_files(self.args.worker_uid)
                if path:
                    found.append(f"files of uid {self.args.worker_uid} (for example {path})")
        except (OSError, InfraError):
            pass
        try:
            if gpu_compute_pids():
                found.append("GPU compute processes")
        except InfraError:
            pass
        try:
            if self.gpu_mem:
                for _ in range(20):
                    used = self.gpu_mem.now()
                    if used <= 2 * GIB:
                        break
                    time.sleep(0.5)
                if used > 2 * GIB:
                    found.append(f"{used / GIB:.1f} GiB of device memory above the level before the runs")
        except InfraError:
            pass
        return ", ".join(found)

    def check_gpu_idle(self):
        try:
            with gpuhealth.nvml_device() as (nvml, handle):
                res = gpuhealth.check_gpu_idle(nvml, handle)
        except HostUnfit:
            raise
        except Exception as e:
            raise HostUnfit("gpu_busy", f"pre-run GPU idle check failed: {e}") from e
        self.details["gpu_idle_check"] = res
        if not res["ok"]:
            raise HostUnfit("gpu_busy", res["reason"], **res)

    def clock_sample(self, duration_s=LIMITS["clock_duration_s"], floor=LIMITS["clock_floor"],
                     benign_floor=LIMITS["clock_benign_floor"]):
        try:
            res = subprocess.run(
                [sys.executable, "-I", "-s", "-B", str(HERE / "clockcheck.py"),
                 str(duration_s), str(floor), str(benign_floor)],
                capture_output=True, text=True, timeout=180, preexec_fn=self._all_cpus,
            )
            if res.returncode != 0:
                raise HostUnfit("clock", f"the SM clock check exited {res.returncode}: {res.stderr.strip()[-500:]}")
            return json.loads(res.stdout.strip().splitlines()[-1])
        except HostUnfit:
            raise
        except (OSError, subprocess.SubprocessError, ValueError, IndexError) as e:
            raise HostUnfit("clock", f"the SM clock check failed: {e}") from e

    def _all_cpus(self):
        os.sched_setaffinity(0, self.all_cpus)

    def clock_check(self, floor=LIMITS["clock_floor"], benign_floor=LIMITS["clock_benign_floor"],
                    attempts=2, key="sm_clock"):
        seen = []
        for _ in range(attempts):
            m = self.clock_sample(duration_s=LIMITS["clock_duration_s"], floor=floor, benign_floor=benign_floor)
            seen.append(m)
            wait_gpu_idle()
            if m.get("ok", m["ratio"] >= floor):
                break
        self.details[key] = seen
        last = seen[-1]
        if not last.get("ok", last["ratio"] >= floor):
            detail = f" (faults: {last['fault_reasons']})" if last.get("fault_reasons") else ""
            if last.get("throttle_reason"):
                detail += f" ({last['throttle_reason']})"
            raise HostUnfit(
                "clock",
                f"the SM clock under load is {last['ratio']:.3f} of its maximum ({last.get('median_mhz')} / "
                f"{last['max_mhz']} MHz), below the {floor:.2f} floor{detail}",
                attempts=seen,
            )

    def judge(self, pairs):
        wait_gpu_idle()
        self.wait_gpu_back(InfraError)
        by_set = {}
        for wl, name in pairs:
            by_set.setdefault(name, []).append(wl)
        stats = {}
        for name, wls in by_set.items():
            out = self.store / f"judge-{name}.json"
            cmd = [PYTHON, "-I", "-B", str(JUDGE), "--sets", str(self.args.sets), "--set-names", name,
                   "--workloads", ",".join(wls), "--outputs", str(self.outputs_dir), "--spec", str(self.args.spec),
                   "--model", str(self.args.model), "--consts", str(self.args.consts), "--out", str(out)]
            env = {"PATH": "/opt/venv/bin:/usr/bin:/bin", "HOME": str(self.store), "PYTHONDONTWRITEBYTECODE": "1",
                   "LANG": "C.UTF-8", **THREAD_ENV,
                   **{k: os.environ[k] for k in ("CUDA_VISIBLE_DEVICES",) if k in os.environ}}
            if LIBCUDA_DIR:
                env.update(LD_LIBRARY_PATH=LIBCUDA_DIR, TRITON_LIBCUDA_PATH=LIBCUDA_DIR)
            log(f"== token check: {name} {','.join(wls)}")
            limit = max(60.0, self.run_deadline - RESULT_RESERVE_S - time.monotonic())
            t0 = time.monotonic()
            try:
                res = subprocess.run(cmd, stdout=sys.stdout, stderr=sys.stderr, env=env, timeout=limit,
                                     preexec_fn=self._all_cpus)
            except subprocess.TimeoutExpired:
                raise HostUnfit("harness_exception", f"the token check did not finish within {limit:.0f} s")
            except OSError as e:
                raise HostUnfit("harness_exception", f"the token check could not start: {e}")
            self.details.setdefault("judge_s", {})[name] = round(time.monotonic() - t0, 1)
            try:
                rep = json.loads(out.read_text())
                valid, reason = rep["valid"], rep.get("reason", "")
                if type(valid) is not bool or not isinstance(reason, str):
                    raise ValueError("unexpected result fields")
            except (OSError, ValueError, KeyError, TypeError) as e:
                raise HostUnfit("harness_exception", f"the token check exited {res.returncode} without a usable "
                                f"result ({type(e).__name__}: {e})")
            if res.returncode != 0:
                raise HostUnfit("harness_exception", f"the token check exited with status {res.returncode}")
            stats[name] = rep.get("workloads", {})
            if not valid:
                return {"valid": False, "reason": f"token check ({name}): {reason}", "workloads": stats}
        wait_gpu_idle()
        return {"valid": True, "reason": "", "workloads": stats}

    def run(self):
        a = self.args
        self.details["inputs"] = {
            "sets_sha256": {f"{w}/{n}": hashlib.sha256((Path(a.sets) / w / f"{n}.json").read_bytes()).hexdigest()
                            for w, n in self.sets},
            "consts_sha256": hashlib.sha256(Path(a.consts).read_bytes()).hexdigest(),
            "spec_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in sorted(Path(a.spec).glob("*.py"))},
        }
        stamp = self.model_stamp()
        self.prepare()
        self.check_gpu_idle()
        self.clock_check()
        started = time.monotonic()
        with wall_deadline(started + LIMITS["build_s"] + 2 * CLEANUP_LIMIT_S + 60,
                           SubmissionError("the build did not finish within its limit")):
            self.build(self.submission_root)
        if not (self.submission_root / PACKAGE_DIR / "ssm_engine" / "__init__.py").is_file():
            raise SubmissionError(f"{PACKAGE_DIR}/ssm_engine/__init__.py is missing after the build")
        timings = {wl: [] for wl in self.workloads}
        self.details["timing"] = {}
        for name in self.set_names:
            for wl in self.workloads:
                log(f"== {name} {wl}")
                pair = {"key": f"{name}/{wl}", "wl": wl, "set": name, "t": []}
                try:
                    pair["t"].append(self.starter_run("starter_pass_1", wl, name))
                except HostUnfit:
                    raise
                except InfraError as first:
                    log(f"== the starter's first pass failed ({first}); repeating it once in a fresh worker")
                    self.details.setdefault("first_pass_failure", {})[pair["key"]] = str(first)
                    pair["t"].append(self.starter_run("starter_pass_1_repeat", wl, name))
                limit = LIMITS["run_factor"] * pair["t"][0]
                self.details["timing"].setdefault(pair["key"], {})["limit_s"] = round(limit, 3)
                cand = None
                try:
                    cand = self.submission_run(wl, name, limit)
                except SubmissionError as e:
                    self.cand_error = self.cand_error or str(e)
                if not a.quick:
                    repeated = self.closing_pass(pair)
                    self.check_starter_pair(pair, repeated=repeated)
                if self.cand_error:
                    raise SubmissionError(self.cand_error)
                if not math.isfinite(cand) or cand <= 0:
                    raise InfraError(f"unusable run time {cand!r}")
                base = statistics.fmean(pair["t"])
                ratio = base / cand
                timings[wl].append((base, cand))
                self.details["timing"][pair["key"]].update(
                    starter_s=[round(t, 4) for t in pair["t"]], submission_s=round(cand, 4), ratio=round(ratio, 5))
                log(f"   {name} {wl}: starter {' / '.join(f'{t:.3f}' for t in pair['t'])} s, submission {cand:.3f} s,"
                    f" ratio {ratio:.4f}")
        if self.model_stamp() != stamp:
            raise InfraError("the model files changed during the run")
        if self.gpu_mem:
            self.gpu_mem.peak()
        rep = self.judge(self.done_outputs)
        self.details["checks"] = rep["workloads"]
        if not rep["valid"]:
            raise SubmissionError(rep["reason"])
        return timings

    def score(self, timings):
        def aggregate(column):
            per = {wl: statistics.median(pair[0] / pair[column] for pair in pairs)
                   for wl, pairs in timings.items()}
            for wl, v in per.items():
                if not math.isfinite(v) or v <= 0:
                    raise InfraError(f"unusable ratio for {wl}: {v!r}")
            speedup = per["W2"] if self.args.quick else math.exp(statistics.fmean(math.log(v) for v in per.values()))
            return speedup, per

        baseline, _ = aggregate(0)
        speedup, per = aggregate(1)
        self.details["speedup"] = {"per_workload": {k: round(v, 5) for k, v in per.items()}, "S": round(speedup, 5)}
        return {"invalid": 0, "speedup": speedup, "baseline_metric": baseline,
                **{f"{wl.lower()}_speedup": per.get(wl, 0.0) for wl in WORKLOADS}}


def over_message(line, during=""):
    parts = line.split()
    where = f" during {during}" if during else ""
    try:
        if parts[0] == "memory":
            return f"host memory reached {int(parts[1]) / GIB:.2f} GiB{where}, over the " \
                   f"{LIMITS['host_mem_bytes'] / GIB:.0f} GiB limit (measured by {parts[2]})"
        if parts[0] == "disk":
            if during:
                return f"files written{where} reached {int(parts[1]) / 1e9:.3g} GB, over the " \
                       f"{LIMITS['build_disk_bytes'] / 1e9:.3g} GB limit"
            return f"files written during the run reached {int(parts[1]) / GIB:.2f} GiB, over the " \
                   f"{LIMITS['run_disk_bytes'] / GIB:.0f} GiB limit"
    except (IndexError, ValueError):
        pass
    return f"a resource limit was crossed{where}: {line}"


def gvisor():
    if "gvisor" in os.uname().release.lower():
        return True
    try:
        own = Path("/proc/self/status").read_bytes()
    except OSError:
        return False
    return not os.path.exists("/proc/self/smaps_rollup") and b"RssAnon" not in own


def reopen(entries):
    for p, mode, ino in entries:
        try:
            st = os.lstat(p)
        except FileNotFoundError:
            continue
        if st.st_ino == ino and not stat.S_ISLNK(st.st_mode):
            os.chmod(p, mode)


RESULT_FILES = ("reward.json", "reward.json.tmp", "metric.json", "metric.json.tmp",
                "details.json", "environment_unsupported.json")


def mark_host_unfit(path_dir, check, reason, measured=None, trace=""):
    for name in ("reward.json", "reward.json.tmp", "metric.json", "metric.json.tmp"):
        try:
            (path_dir / name).unlink()
        except FileNotFoundError:
            pass
    (path_dir / "environment_unsupported.json").write_text(
        json.dumps({"reason": f"{check}: {reason}", "check": check, "measured": measured or {},
                    "traceback": trace[-4000:]}) + "\n")


def clear_results(path_dir):
    path_dir.mkdir(parents=True, exist_ok=True)
    os.chown(path_dir, 0, 0)
    os.chmod(path_dir, 0o700)
    for name in RESULT_FILES:
        p = path_dir / name
        if p.is_dir() and not p.is_symlink():
            shutil.rmtree(p)
        elif p.exists() or p.is_symlink():
            p.unlink()


def persist(path_dir, result, details):
    try:
        write_results(path_dir, result, details)
        return 0
    except OSError as e:
        log(f"the result could not be written: {e}")
        try:
            (path_dir / "reward.json").unlink(missing_ok=True)
        except OSError:
            pass
        safe_mark(path_dir, "result_write", f"the result could not be written: {e}", trace=traceback.format_exc())
        return 3


def safe_mark(path_dir, check, reason, measured=None, trace=""):
    try:
        mark_host_unfit(path_dir, check, reason, measured, trace)
    except OSError as e:
        log(f"note: environment_unsupported.json could not be written either: {e}")


def reward_record(result, details):
    if result["invalid"]:
        why = " ".join(str(details.get("error") or "invalid submission").split())
        return ({"reward": 0},
                {"metric_name": METRIC_NAME, "baseline_metric": None, "metric_value": None, "direction": "higher",
                 "reason": why if len(why) <= 300 else why[:140] + " ... " + why[-155:]})
    s = float(result["speedup"])
    if not math.isfinite(s) or s <= 0:
        raise InfraError(f"unusable speedup {s!r}")
    baseline = result["baseline_metric"]
    return ({"reward": s},
            {"metric_name": METRIC_NAME, "baseline_metric": baseline, "metric_value": s, "direction": "higher", "reason": None})


def write_results(path_dir, result, details):
    rew, met = reward_record(result, details)
    mtmp = path_dir / "metric.json.tmp"
    mtmp.write_text(json.dumps(met))
    os.replace(mtmp, path_dir / "metric.json")
    tmp = path_dir / "reward.json.tmp"
    tmp.write_text(json.dumps(rew))
    os.replace(tmp, path_dir / "reward.json")
    try:
        (path_dir / "details.json").write_text(json.dumps(details, indent=1, default=str))
    except (OSError, ValueError, TypeError) as e:
        log(f"note: details.json could not be written: {e}")


def main():
    global RESULTS_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", required=True, help="directory holding W1/<set>.json, W2/<set>.json, W3/<set>.json")
    ap.add_argument("--set-names", required=True, help="comma-separated set names")
    ap.add_argument("--spec", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--consts", required=True)
    ap.add_argument("--starter", required=True, help="the directory holding the starter's ssm_engine/ package")
    ap.add_argument("--submission", required=True)
    ap.add_argument("--worker-uid", type=int, default=2000)
    ap.add_argument("--starter-uid", type=int, default=2001)
    ap.add_argument("--quick", action="store_true", help="W2 of the first set only, one starter pass")
    ap.add_argument("--write-results", action="store_true")
    ap.add_argument("--run-limit-s", type=float, default=RUN_LIMIT_S, help=argparse.SUPPRESS)
    ap.add_argument("--results-dir", default=str(RESULTS_DIR), help=argparse.SUPPRESS)
    args = ap.parse_args()
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="backslashreplace")
    if os.geteuid() != 0:
        log("the harness must run as root")
        return 1
    RESULTS_DIR = Path(args.results_dir)
    ctypes.CDLL(None).prctl(36, 1, 0, 0, 0)
    if args.write_results:
        clear_results(RESULTS_DIR)
    run_deadline = time.monotonic() + args.run_limit_s
    try:
        with wall_deadline(run_deadline - RESULT_RESERVE_S,
                           HostUnfit("run_deadline", "session initialization exceeded the run's wall-time allowance")):
            ev = Session(args)
            ev.run_deadline = run_deadline
            os.sched_setaffinity(0, ev.parent_cpus)
    except Exception as e:
        log(f"setup failed: {type(e).__name__}: {e}")
        if args.write_results:
            check = e.check if isinstance(e, HostUnfit) else "infrastructure"
            safe_mark(RESULTS_DIR, check, str(e), trace=traceback.format_exc())
        return 3
    code = 1
    try:
        code = run_all(ev, args)
    finally:
        try:
            with wall_deadline(min(time.monotonic() + CLEANUP_LIMIT_S,
                                   run_deadline - PERSIST_RESERVE_S),
                               HostUnfit("run_cleanup", "final cleanup exceeded its wall-time allowance"),
                               cleanup=True):
                for uid in (args.worker_uid, args.starter_uid):
                    kill_uid(uid)
                if ev.restore_submission:
                    sub, uid, gid, mode = ev.restore_submission
                    os.chown(sub, uid, gid)
                    os.chmod(sub, mode)
                reopen(ev.hidden_trees)
                if ev.gpu_mem:
                    ev.gpu_mem.close()
                if args.write_results:
                    os.chmod(RESULTS_DIR, 0o755)
        except Exception as e:
            trace = traceback.format_exc()
            log(f"note: final cleanup failed: {e}")
            ev.details.setdefault("cleanup_errors", []).append(str(e))
            invalid = ev.details.get("result", {}).get("invalid", False)
            if code == 0 and not invalid:
                code = 3
                if args.write_results:
                    check = e.check if isinstance(e, HostUnfit) else "infrastructure"
                    safe_mark(RESULTS_DIR, check, str(e), trace=trace)
            elif code == 0 and args.write_results:
                code = persist(RESULTS_DIR, ev.details["result"], ev.details)
        try:
            with wall_deadline(min(time.monotonic() + CLEANUP_LIMIT_S, run_deadline - PERSIST_RESERVE_S),
                               InfraError("removing the staged copies timed out"), cleanup=True):
                for root in ev.staged:
                    shutil.rmtree(root, ignore_errors=True)
        except Exception as e:
            log(f"note: removing the staged copies failed: {e}")
        try:
            with wall_deadline(min(time.monotonic() + CLEANUP_LIMIT_S, run_deadline - PERSIST_RESERVE_S),
                               InfraError("the final scrub timed out"), cleanup=True):
                for uid in (args.worker_uid, args.starter_uid):
                    scrub_uid(uid)
        except Exception as e:
            log(f"note: the final scrub failed: {e}")
        if args.write_results and code not in (0, 3):
            for name in ("reward.json", "reward.json.tmp", "metric.json", "metric.json.tmp", "details.json"):
                try:
                    (RESULTS_DIR / name).unlink(missing_ok=True)
                except OSError:
                    pass
            try:
                os.chmod(RESULTS_DIR, 0o755)
            except OSError:
                pass
    return code


def run_all(ev, args):
    zero = {"invalid": 1, "speedup": 0.0, "w1_speedup": 0.0, "w2_speedup": 0.0, "w3_speedup": 0.0}
    try:
        with wall_deadline(ev.run_deadline - RESULT_RESERVE_S,
                           HostUnfit("run_deadline", "the run exceeded its wall-time allowance")):
            timings = ev.run()
            result = ev.score(timings)
    except SubmissionError as e:
        log(f"\nINVALID SUBMISSION: {e}")
        result = dict(zero)
        ev.details["error"] = ev.cand_error or str(e)
    except Exception as e:
        trace = traceback.format_exc()
        own = ev.cand_error
        left = ""
        decided = (isinstance(e, HostUnfit) and e.check in ("sampler", "starter_closing", "starter_pair",
                                                             "harness_exception", "clock", "output_storage",
                                                             "gpu_busy", "gpu_throttle")) \
            or getattr(e, "starter_after_submission", False)
        if ev.submission_started and not own and not decided:
            try:
                with wall_deadline(min(time.monotonic() + CLEANUP_LIMIT_S, ev.run_deadline - PERSIST_RESERVE_S),
                                   InfraError("submission leftover check timed out")):
                    left = ev.leftovers()
            except Exception:
                left = ""
        host_degraded = isinstance(e, HostUnfit) and e.check in ("starter_pair", "starter_closing", "gpu_throttle")
        if ev.submission_started and (own or left) and not host_degraded:
            why = own or f"{e} (the submission left {left} behind)"
            log(f"\nINVALID SUBMISSION: {why}")
            result = dict(zero)
            ev.details["error"] = why
            ev.details["failure_after_submission"] = trace[-4000:]
        else:
            if isinstance(e, HostUnfit):
                check, reason = e.check, e.reason
            elif isinstance(e, InfraError):
                check, reason = "infrastructure", str(e) or type(e).__name__
            else:
                check, reason = "harness_exception", f"{type(e).__name__}: {e}"
            log(f"\nNOT THE SUBMISSION'S FAILURE ({check}), no result written: {reason}\n{trace}")
            if check == "harness_exception" and not ev.submission_started:
                return 1
            if args.write_results:
                safe_mark(RESULTS_DIR, check, reason, getattr(e, "measured", None), trace)
            return 3
    ev.details["result"] = result
    if result["invalid"]:
        log("\nResult: invalid")
    else:
        per = ", ".join(f"{wl} {result[wl.lower() + '_speedup']:.4f}" for wl in ev.workloads)
        log(f"\nResult: valid; speedup {result['speedup']:.4f} ({per})")
    if args.write_results:
        return persist(RESULTS_DIR, result, ev.details)
    return 0


if __name__ == "__main__":
    sys.exit(main())
