import ctypes
import errno
import json
import math
import os
import pwd
import re
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_contract import (
    InfrastructureError,
    MAX_TRAIN_PY_BYTES,
    check_train_py,
    gpu_telemetry,
    run_once,
)

SEEDS = (101, 202)
SECONDS = 1800
SUBMISSION = "/workspace/submission"
HIDDEN = "/opt/heldout/hidden.bin"
OUT = "/logs/verifier"
AGENT_FILES = "/logs/artifacts"
SCRATCH = "/var/lib/run-scratch"
RUN_USER = "submission"
METRIC_NAME = "heldout_perplexity_mean_over_2_seeds"
PSEUDO_FILESYSTEMS = ("proc", "sysfs", "cgroup", "cgroup2", "devpts", "securityfs", "debugfs", "tracefs", "bpf",
                      "configfs", "fusectl", "pstore", "binfmt_misc", "autofs", "nsfs")
SYSV_CALLS = {"shm": ("shmget", "shmctl", 14, 15, 13), "sem": ("semget", "semctl", 19, 20, 18),
              "msg": ("msgget", "msgctl", 12, 13, 11)}
SYSV_SECONDS = 300
REMOVE_AS_OWNER = """
import ctypes, sys
libc = ctypes.CDLL(None, use_errno=True)
for item in sys.argv[1:]:
    kind, number = item.split(":")
    ctypes.set_errno(0)
    head = (int(number), 0) if kind == "sem" else (int(number),)
    done = getattr(libc, kind + "ctl")(*head, 0, None) == 0
    print(item, 0 if done else ctypes.get_errno(), flush=True)
"""


def remove_as_owner(items, uid, gid):
    try:
        result = subprocess.run([sys.executable, "-I", "-S", "-c", REMOVE_AS_OWNER, *items], user=uid, group=gid,
                                extra_groups=[], env={}, cwd="/", stdin=subprocess.DEVNULL, capture_output=True,
                                text=True, timeout=120)
    except (OSError, subprocess.SubprocessError) as error:
        raise InfrastructureError(f"could not remove System V objects of uid {uid}: {error}") from error
    return dict(line.rsplit(" ", 1) for line in result.stdout.splitlines() if " " in line)


def sysv_scan(kind, uid, gid, deadline):
    libc = ctypes.CDLL(None, use_errno=True)
    create, name, info, stat_any, stat_one = SYSV_CALLS[kind]
    get, call = getattr(libc, create), getattr(libc, name)
    buf = ctypes.create_string_buffer(512)

    def control(number, cmd):
        ctypes.set_errno(0)
        head = (ctypes.c_int(number), ctypes.c_int(0)) if kind == "sem" else (ctypes.c_int(number),)
        return call(*head, ctypes.c_int(cmd), ctypes.c_void_p(ctypes.addressof(buf)))

    def pass_over(by_index, numbers):
        ids, hidden, seen = [], [], False
        for number in numbers:
            if time.monotonic() > deadline:
                raise InfrastructureError(f"could not list System V {kind} objects within {SYSV_SECONDS} seconds")
            found = control(number, stat_any)
            if found < 0 and ctypes.get_errno() == errno.EINVAL:
                found = control(number, stat_one)
            if found < 0:
                error = ctypes.get_errno()
                if error in (errno.EACCES, errno.EPERM) and not by_index:
                    hidden.append(number)
                elif error not in (errno.EINVAL, errno.EIDRM):
                    raise InfrastructureError(f"could not read System V {kind} {number}: {os.strerror(error)}")
                continue
            object_id = found if by_index else number
            seen = seen or object_id == marker
            owner, creator = struct.unpack_from("=4xI4xI", buf)
            if object_id != marker and uid in (owner, creator):
                ids.append(object_id)
        return ids, hidden, seen

    ctypes.set_errno(0)
    size = (ctypes.c_size_t(1),) if kind == "shm" else (ctypes.c_int(1),) if kind == "sem" else ()
    marker = get(ctypes.c_int(0), *size, ctypes.c_int(0o1000 | 0o600))
    if marker < 0:
        error = ctypes.get_errno()
        if error == errno.ENOSYS:
            return [], []
        highest = control(0, info)
        if error != errno.ENOSPC or highest < 0:
            raise InfrastructureError(f"could not list System V {kind} objects: marker: {os.strerror(error)}")
        ids, hidden, _ = pass_over(True, range(highest + 1))
        remove_as_owner([f"{kind}:{number}" for number in ids + hidden], uid, gid)
        ctypes.set_errno(0)
        marker = get(ctypes.c_int(0), *size, ctypes.c_int(0o1000 | 0o600))
        if marker < 0:
            raise InfrastructureError(f"could not list System V {kind} objects: marker: {os.strerror(ctypes.get_errno())}")
    try:
        highest = control(0, info)
        for by_index, numbers in ((True, range(max(highest, 0) + 1)), (False, range(marker + 1))):
            ids, hidden, seen = pass_over(by_index, numbers)
            if seen:
                return ids, hidden
        raise InfrastructureError(f"could not list System V {kind} objects: root's marker {marker} was not found")
    finally:
        control(marker, 0)


def purge_user_ipc(uid, gid):
    deadline = time.monotonic() + SYSV_SECONDS
    found = {kind: sysv_scan(kind, uid, gid, deadline) for kind in SYSV_CALLS}
    items = [f"{kind}:{number}" for kind, (ids, hidden) in found.items() for number in ids + hidden]
    if not items:
        return
    codes = remove_as_owner(items, uid, gid)
    gone = {"0", str(errno.EINVAL), str(errno.EIDRM)}
    foreign = set()
    for kind, (ids, hidden) in found.items():
        for number in ids + hidden:
            item, code = f"{kind}:{number}", codes.get(f"{kind}:{number}")
            if number in hidden and code in (str(errno.EPERM), str(errno.EACCES)):
                foreign.add(item)
            elif code not in gone:
                raise InfrastructureError(f"could not remove System V {item} of uid {uid}: {code}")
    for kind in SYSV_CALLS:
        ids, hidden = sysv_scan(kind, uid, gid, deadline)
        left = [str(number) for number in ids] + [str(number) for number in hidden if f"{kind}:{number}" not in foreign]
        if left:
            raise InfrastructureError(f"could not remove System V {kind} objects of uid {uid}: {', '.join(left)}")


def _is_readonly_mount(path):
    try:
        return bool(os.statvfs(path).f_flag & getattr(os, "ST_RDONLY", 1))
    except OSError:
        return True


def purge_user_files(uid):
    roots = [] if _is_readonly_mount("/") else ["/"]
    with open("/proc/mounts", "rb") as handle:
        for line in handle:
            parts = line.split()
            if len(parts) < 4:
                continue
            encoded_mount, kind, opts = parts[1], os.fsdecode(parts[2]), set(os.fsdecode(parts[3]).split(","))
            mount = os.fsdecode(re.sub(rb"\\([0-7]{3})", lambda m: bytes([int(m[1], 8)]), encoded_mount))
            if (kind not in PSEUDO_FILESYSTEMS and "ro" not in opts
                    and mount not in ("/", "/proc", "/sys") and mount not in roots
                    and not mount.startswith(("/proc/", "/sys/"))
                    and os.path.isdir(mount) and not _is_readonly_mount(mount)):
                roots.append(mount)
    for root in roots:
        search = ["find", root, "-xdev", "-user", str(uid)]
        removed = subprocess.run([*search, "-delete"], capture_output=True)
        checked = subprocess.run([*search, "-print0", "-quit"], capture_output=True)
        if checked.returncode:
            raise InfrastructureError(f"could not verify cleanup under {root}: {os.fsdecode(checked.stderr[-500:])}")
        if checked.stdout:
            leftover = os.fsdecode(checked.stdout.split(b"\x00", 1)[0])
            raise InfrastructureError(f"could not remove {leftover}: {os.fsdecode(removed.stderr[-500:])}")


def purge_user_state(uid, gid):
    try:
        purge_user_ipc(uid, gid)
    finally:
        purge_user_files(uid)


def close_root_only(path):
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return
    try:
        if not stat.S_ISDIR(info.st_mode):
            if not os.path.ismount(path):
                os.unlink(path)
            return
        handle = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            st = os.fstat(handle)
            if (st.st_uid, st.st_gid) != (0, 0):
                os.fchown(handle, 0, 0)
            if stat.S_IMODE(st.st_mode) & 0o077:
                os.fchmod(handle, 0o700)
        finally:
            os.close(handle)
    except OSError as error:
        raise InfrastructureError(f"could not make {path} root-only: {error}") from error


def _is_finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def write(value, reason, details):
    names = ("details.json", "metric.json", "reward.json")
    pending = []
    try:
        for name in names:
            Path(OUT, name).unlink(missing_ok=True)
        if reason is None:
            if not _is_finite_number(value) or value <= 0:
                raise InfrastructureError("invalid metric value")
            metric_value = float(value)
            reward = metric_value
        else:
            if not isinstance(reason, str) or not reason or value is not None:
                raise InfrastructureError("invalid failure record")
            metric_value = None
            reward = 0
        if not _is_finite_number(reward):
            raise InfrastructureError("invalid reward type or value")
        outputs = {
            "details.json": details,
            "metric.json": {"metric_name": METRIC_NAME, "metric_value": metric_value, "baseline_metric": None,
                            "direction": "lower", "reason": reason},
            "reward.json": {"reward": reward},
        }
        for name, payload in outputs.items():
            fd, path = tempfile.mkstemp(prefix=".result-", dir=OUT)
            pending.append((path, os.path.join(OUT, name)))
            with os.fdopen(fd, "w") as handle:
                json.dump(payload, handle, allow_nan=False)
                handle.flush()
                os.fsync(handle.fileno())
        for source, target in pending:
            os.replace(source, target)
        fd = os.open(OUT, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except BaseException:
        for path in [os.path.join(OUT, name) for name in names] + [p for p, _ in pending]:
            Path(path).unlink(missing_ok=True)
        raise


def restore_submission(directory, target):
    try:
        info = os.lstat(directory)
    except FileNotFoundError:
        return "train.py is missing"
    except OSError as error:
        raise InfrastructureError(f"could not inspect {directory}: {error}") from error
    if not stat.S_ISDIR(info.st_mode):
        return "train.py is missing"
    try:
        folder = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError as error:
        raise InfrastructureError(f"could not open {directory}: {error}") from error
    try:
        try:
            info = os.stat("train.py", dir_fd=folder, follow_symlinks=False)
        except FileNotFoundError:
            return "train.py is missing"
        if not stat.S_ISREG(info.st_mode):
            return "train.py is not a regular file"
        if info.st_size > MAX_TRAIN_PY_BYTES:
            return "train.py is larger than 256 KiB"
        handle = os.open("train.py", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=folder)
        try:
            opened = os.fstat(handle)
            if (opened.st_dev, opened.st_ino) != (info.st_dev, info.st_ino) or not stat.S_ISREG(opened.st_mode):
                raise InfrastructureError("submission changed while it was read")
            data = b""
            while len(data) <= MAX_TRAIN_PY_BYTES:
                chunk = os.read(handle, MAX_TRAIN_PY_BYTES + 1 - len(data))
                if not chunk:
                    break
                data += chunk
        finally:
            os.close(handle)
    except InfrastructureError:
        raise
    except OSError as error:
        raise InfrastructureError(f"could not read {directory}/train.py: {error}") from error
    finally:
        os.close(folder)
    if len(data) != info.st_size:
        raise InfrastructureError("submission changed while it was read")
    Path(target).write_bytes(data)
    return check_train_py(target)


def measure(train_py, user):
    runs = []
    try:
        for seed in SEEDS:
            purge_user_state(user.pw_uid, user.pw_gid)
            run = run_once(train_py, seed, SECONDS, HIDDEN, os.path.join(OUT, f"train_seed{seed}.log"),
                           uid=user.pw_uid, gid=user.pw_gid, scratch=SCRATCH)
            runs.append(run)
            print(json.dumps(run), flush=True)
            if run["invalid"]:
                break
    finally:
        already_unscored = sys.exc_info()[0] is not None
        attributed_failure = bool(runs and runs[-1]["invalid"])
        try:
            purge_user_state(user.pw_uid, user.pw_gid)
        except Exception as error:
            if not already_unscored and not attributed_failure:
                raise
            print(f"post-run cleanup also failed: {error}", file=sys.stderr)
    details = {"seconds": SECONDS, "runs": runs}
    failed = [run for run in runs if run["invalid"]]
    if failed:
        return details, f"seed {failed[0]['seed']}: {failed[0]['reason']}"
    perplexity = sum(run["perplexity"] / len(runs) for run in runs)
    if not math.isfinite(perplexity):
        raise InfrastructureError("non-finite mean perplexity from valid runs")
    details["perplexity"] = perplexity
    details["loss_nats_mean"] = sum(run["loss_nats"] for run in runs) / len(runs)
    return details, None


def main():
    os.makedirs(OUT, exist_ok=True)
    os.chown(OUT, 0, 0)
    os.chmod(OUT, 0o700)
    close_root_only(AGENT_FILES)
    for name in ("reward.json", "metric.json", "details.json"):
        path = os.path.join(OUT, name)
        if os.path.lexists(path):
            os.unlink(path)
    gpu = gpu_telemetry()
    user = pwd.getpwnam(RUN_USER)
    private = "/var/lib/submitted"
    shutil.rmtree(private, ignore_errors=True)
    os.makedirs(private, mode=0o700, exist_ok=True)
    os.chmod(private, 0o700)
    train_py = os.path.join(private, "train.py")
    reason = restore_submission(SUBMISSION, train_py)
    close_root_only(SUBMISSION)
    if reason:
        write(None, reason, {"seconds": SECONDS, "runs": [], "gpu": gpu})
        return 0
    for path, size in ((HIDDEN, 4096000), ("/workspace/data/pool.bin", 20000000)):
        if os.stat(path).st_size != size:
            raise InfrastructureError(f"incorrect size for required tokens: {path}")
    for name in ("config.json", "model.safetensors", "tokenizer.json", "vocab.json", "merges.txt",
                 "tokenizer_config.json", "generation_config.json"):
        if not stat.S_ISREG(os.stat(os.path.join("/workspace/teacher", name)).st_mode):
            raise InfrastructureError(f"missing required teacher asset: {name}")
    shutil.rmtree(SCRATCH, ignore_errors=True)
    os.makedirs(SCRATCH, mode=0o711, exist_ok=True)
    os.chmod(SCRATCH, 0o711)
    details, reason = measure(train_py, user)
    details["gpu"] = gpu
    if reason is not None:
        write(None, reason, details)
        return 0
    write(details["perplexity"], None, details)
    return 0


if __name__ == "__main__":
    try:
        code = main()
    except BaseException as error:
        for name in ("reward.json", "metric.json", "details.json"):
            path = os.path.join(OUT, name)
            if os.path.lexists(path):
                os.unlink(path)
        if isinstance(error, SystemExit):
            raise
        if isinstance(error, InfrastructureError):
            print(f"infrastructure error: {error}", file=sys.stderr)
            code = 3
        else:
            print(f"unexpected verifier error: {type(error).__name__}: {error}", file=sys.stderr)
            code = 2
    raise SystemExit(code)
