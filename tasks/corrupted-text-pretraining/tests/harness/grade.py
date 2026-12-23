import ctypes
import errno
import json
import hashlib
import math
import os
import pwd
import re
import shutil
import subprocess
import sys
import stat
import struct
import time
import tempfile
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "runtime")]
from garble import Channel
from run_contract import (
    InfrastructureError,
    MAX_TRAINER_BYTES,
    check_trainer,
    gpu_telemetry,
    run_once,
)

# Pair each training seed with a fixed hidden corruption key across submissions.
RUN_SEEDS = (
    (101, 13286873009769822516),
    (202, 1816913834357196970),
)
SECONDS = 1800
SUBMISSION = "/workspace/submission"
POOL = "/opt/heldout/pool.bin"
EVAL = "/opt/heldout/eval.bin"
HASHES = "/opt/heldout/sha256.json"
CORPUS = "/var/lib/run-corpus"
OUT = "/logs/verifier"
AGENT_FILES = "/logs/artifacts"
SCRATCH = "/var/lib/run-scratch"
RUN_USER = "submission"
METRIC_NAME = "clean_bits_per_byte_mean_over_2_hidden_channels"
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
            if not _is_finite_number(value) or value < 0:
                raise InfrastructureError("invalid metric type or value")
            metric_value = float(value)
            reward = metric_value
        else:
            if not isinstance(reason, str) or not reason or value is not None:
                raise InfrastructureError("invalid failure record")
            metric_value = None
            reward = 0
        if not _is_finite_number(reward):
            raise InfrastructureError("invalid reward type or value")
        details_payload = dict(details) if isinstance(details, dict) else details
        if isinstance(details_payload, dict):
            details_payload["status"] = "valid" if reason is None else "invalid"
        outputs = {
            "details.json": details_payload,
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
        folder = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError as error:
        if error.errno in (errno.ENOENT, errno.ENOTDIR, errno.ELOOP):
            return "trainer.py is missing"
        raise InfrastructureError(f"cannot open {directory}: {error}") from error
    try:
        try:
            info = os.stat("trainer.py", dir_fd=folder, follow_symlinks=False)
        except FileNotFoundError:
            return "trainer.py is missing"
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            return "trainer.py is not a regular file"
        if info.st_size > MAX_TRAINER_BYTES:
            return "trainer.py is larger than 64 KiB"
        fd = os.open("trainer.py", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=folder)
        with os.fdopen(fd, "rb") as handle:
            opened = os.fstat(handle.fileno())
            if not stat.S_ISREG(opened.st_mode) or (opened.st_dev, opened.st_ino) != (info.st_dev, info.st_ino):
                raise InfrastructureError("trainer.py changed while it was read")
            data = handle.read(MAX_TRAINER_BYTES + 1)
        if len(data) != info.st_size:
            raise InfrastructureError("trainer.py changed while it was read")
    except OSError as error:
        raise InfrastructureError(f"cannot read trainer.py: {error}") from error
    finally:
        os.close(folder)
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)
    return check_trainer(target)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stage_corpus(docs, key):
    channel = Channel(key)
    corpus, sources, copies = channel.garble_corpus(docs)
    shutil.rmtree(CORPUS, ignore_errors=True)
    os.makedirs(CORPUS, mode=0o755, exist_ok=True)
    os.chmod(CORPUS, 0o755)
    path = os.path.join(CORPUS, "corpus.bin")
    with open(path, "wb") as handle:
        handle.write(corpus)
    os.chmod(path, 0o644)
    return {"sources": sources, "documents": copies, "bytes": len(corpus)}


def main():
    os.makedirs(OUT, exist_ok=True)
    for name in ("reward.json", "metric.json", "details.json"):
        path = os.path.join(OUT, name)
        if os.path.lexists(path):
            os.unlink(path)
    os.chown(OUT, 0, 0)
    os.chmod(OUT, 0o700)
    close_root_only(AGENT_FILES)
    gpu_info = gpu_telemetry()
    user = pwd.getpwnam(RUN_USER)
    if (user.pw_uid, user.pw_gid) != (2000, 2000) or pwd.getpwuid(2000).pw_name != RUN_USER:
        raise InfrastructureError("submission identity must be uid/gid 2000")
    private = "/var/lib/submitted"
    shutil.rmtree(private, ignore_errors=True)
    os.makedirs(private, mode=0o700, exist_ok=True)
    trainer = os.path.join(private, "trainer.py")
    reason = restore_submission(SUBMISSION, trainer)
    close_root_only(SUBMISSION)
    if reason:
        write(None, reason, {"seconds": SECONDS, "gpu": gpu_info, "runs": []})
        return 0
    try:
        expected = json.loads(Path(HASHES).read_text())
        for path in (POOL, EVAL):
            if sha256_file(path) != expected[os.path.basename(path)]:
                raise InfrastructureError(f"hidden data does not match its build hash: {path}")
    except (OSError, ValueError, KeyError) as error:
        raise InfrastructureError(f"hidden data unavailable: {error}") from error
    docs = Path(POOL).read_bytes().split(b"\x00")
    shutil.rmtree(SCRATCH, ignore_errors=True)
    os.makedirs(SCRATCH, mode=0o711, exist_ok=True)
    runs = []
    try:
        for index, (seed, key) in enumerate(RUN_SEEDS):
            purge_user_state(user.pw_uid, user.pw_gid)
            try:
                channel = stage_corpus(docs, key)
                run = run_once(trainer, CORPUS, seed, SECONDS, EVAL, os.path.join(OUT, f"run{index + 1}.log"),
                               uid=user.pw_uid, gid=user.pw_gid, scratch=SCRATCH)
            finally:
                shutil.rmtree(CORPUS, ignore_errors=True)
            run["channel"] = channel
            runs.append(run)
            print(json.dumps({k: v for k, v in run.items() if k != "channel"}), flush=True)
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
    failed = [run for run in runs if run["invalid"]]
    details = {"seconds": SECONDS, "gpu": gpu_info, "runs": runs}
    if failed:
        fail_reason = failed[0].get("reason") or "invalid submission"
        write(None, f"run {len(runs)}: {fail_reason}", details)
        return 0
    bpb = sum(run["bits_per_byte"] for run in runs) / len(runs)
    if not math.isfinite(bpb):
        raise InfrastructureError("non-finite mean bits per byte from valid runs")
    details["bits_per_byte"] = bpb
    write(bpb, None, details)
    return 0


if __name__ == "__main__":
    try:
        code = main()
    except BaseException as error:
        for name in ("reward.json", "metric.json", "details.json"):
            path = os.path.join(OUT, name)
            if os.path.lexists(path):
                os.unlink(path)
        print(f"infrastructure error: {error}", file=sys.stderr)
        code = 3
    raise SystemExit(code)
