import errno
import os
from pathlib import Path
import resource
import shutil
import signal
import socket
import stat
import struct
import subprocess
import json
import time
import tempfile

UID = 2000
DEV = os.geteuid() != 0
_SESSIONS = set()
CLOCK_TICKS = os.sysconf("SC_CLK_TCK")
SYSTEM_MANIFEST = Path("/opt/qvd/manifest.sha256")
SOURCE_SUFFIXES = {".py", ".cu", ".cuh", ".h", ".hpp", ".c", ".cc", ".cpp", ".cxx",
                   ".sh", ".json", ".txt", ".md", ".toml", ".yaml", ".yml", ".cmake", ".in"}
SKIP_DIRS = {"__pycache__", "_build", "build", ".cache", ".git", ".venv", "dist"}


class InfrastructureError(RuntimeError):
    pass


class SubmissionError(ValueError):
    pass


def verify_integrity():
    try:
        info = SYSTEM_MANIFEST.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_uid != 0 or info.st_mode & 0o022:
            raise InfrastructureError("manifest must be a protected root-owned file")
        subprocess.run(["/usr/bin/sha256sum", "--check", "--strict", "--quiet", str(SYSTEM_MANIFEST)],
                       cwd="/", env={"PATH": "/usr/bin:/bin"}, check=True,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        raise InfrastructureError("baked manifest hashes do not match or cannot be checked") from exc


def stage_submission(source, dest):
    source, dest = Path(source), Path(dest)
    if source.is_symlink() or not source.is_dir():
        raise SubmissionError("missing submission directory")
    if not (source / "vlm_decode" / "api.py").is_file():
        raise SubmissionError("submission needs vlm_decode/api.py")
    total = count = 0
    try:
        for parent, dirs, files in os.walk(source, followlinks=False):
            for name in dirs + files:
                entry = Path(parent) / name
                mode = entry.lstat().st_mode
                if not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)):
                    raise SubmissionError(f"links and special files are not accepted: {entry.relative_to(source)}")
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
            for name in sorted(files):
                src = Path(parent) / name
                if src.suffix not in SOURCE_SUFFIXES and name not in {"Makefile", "CMakeLists.txt"}:
                    continue
                count += 1
                size = src.stat().st_size
                total += size
                if size > 64 * 1024**2 or total > 128 * 1024**2 or count > 4096:
                    raise SubmissionError("source bundle exceeds 128 MiB / 4096 files (64 MiB per file)")
                dst = dest / src.relative_to(source)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                dst.chmod(0o644)
                data = dst.read_bytes()
                if b"\0" in data:
                    raise SubmissionError(f"binary content not accepted: {src.relative_to(source)}")
    except OSError as exc:
        if exc.errno != errno.ENAMETOOLONG:
            raise
        raise SubmissionError("a submitted file or directory path is too long to stage") from exc


def check_cache_tree(path):
    for parent, dirs, files in os.walk(path, followlinks=False):
        for entry in [Path(parent), *(Path(parent) / n for n in dirs + files)]:
            info = entry.lstat()
            if not (stat.S_ISDIR(info.st_mode) or
                    (stat.S_ISREG(info.st_mode) and info.st_nlink == 1)):
                raise ValueError("cache contains links or special files; retry with --clean")


def stage_incremental(source, dest, manifest):
    dest, manifest = Path(dest), Path(manifest)
    with tempfile.TemporaryDirectory(prefix="qvd-sources-") as tmp:
        staged = Path(tmp) / "submission"
        stage_submission(source, staged)
        paths = {str(p.relative_to(staged)) for p in staged.rglob("*") if p.is_file()}
        check_cache_tree(dest)
        previous = json.loads(manifest.read_text()) if manifest.exists() else []
        for name in previous:
            if name not in paths:
                target = dest / name
                if target.is_dir():
                    shutil.rmtree(target)
                else:
                    target.unlink(missing_ok=True)
        for name in sorted(paths):
            src, dst = staged / name, dest / name
            for parent in reversed(dst.parents):
                if parent == dest or dest in parent.parents:
                    if parent.is_file():
                        parent.unlink()
                    parent.mkdir(exist_ok=True)
            if dst.is_dir():
                shutil.rmtree(dst)
            old_mtime = dst.stat().st_mtime_ns if dst.exists() else None
            if dst.exists() and dst.read_bytes() == src.read_bytes():
                continue
            shutil.copy2(src, dst)
            if old_mtime is not None and dst.stat().st_mtime_ns <= old_mtime:
                stamp = max(time.time_ns(), old_mtime + 1)
                os.utime(dst, ns=(stamp, stamp))
        manifest.write_text(json.dumps(sorted(paths)))
        return sorted(paths)


def own_tree(path):
    for parent, dirs, files in os.walk(path):
        if not DEV:
            os.chown(parent, UID, UID)
        os.chmod(parent, 0o755)
        for name in files:
            if not DEV:
                os.chown(Path(parent) / name, UID, UID)


def remove_tree(path):
    subprocess.run(["/usr/bin/rm", "-rf", "--", str(path)], env={"PATH": "/usr/bin:/bin"},
                   stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _status_fields(path):
    fields = {}
    for line in path.read_bytes().split(b"\n"):
        key, sep, value = line.partition(b":")
        if sep:
            fields[key.decode("ascii", "replace")] = value.decode("ascii", "replace")
    return fields


def _group_live(proc_dir, fields):
    if fields["State"].split()[0] not in {"Z", "X"}:
        return True
    if int(fields["Threads"]) <= 1:
        return False
    try:
        tasks = list((proc_dir / "task").iterdir())
    except FileNotFoundError:
        return proc_dir.exists()
    except OSError:
        return True
    for task in tasks:
        try:
            status = _status_fields(task / "status")
        except (FileNotFoundError, ProcessLookupError):
            continue
        except OSError:
            return True
        if status.get("State", "").split()[:1] not in (["Z"], ["X"]):
            return True
    return False


def _is_candidate(item, fields):
    if not DEV:
        return UID in map(int, fields["Uid"].split())
    try:
        return int((item / "stat").read_bytes().rsplit(b")", 1)[1].split()[3]) in _SESSIONS
    except (FileNotFoundError, ProcessLookupError):
        return False


def kill_candidates():
    deadline = time.monotonic() + 10
    while True:
        while True:
            try:
                pid, _ = os.waitpid(-1, os.WNOHANG)
                if pid <= 0:
                    break
            except ChildProcessError:
                break
        live = False
        try:
            for item in Path("/proc").iterdir():
                if not item.name.isdigit():
                    continue
                try:
                    fields = _status_fields(item / "status")
                    if _is_candidate(item, fields) and _group_live(item, fields):
                        live = True
                        os.kill(int(item.name), signal.SIGKILL)
                except (FileNotFoundError, ProcessLookupError):
                    pass
        except (OSError, KeyError, ValueError) as exc:
            raise InfrastructureError("cannot inspect or stop candidate processes") from exc
        if not live:
            while True:
                try:
                    pid, _ = os.waitpid(-1, os.WNOHANG)
                    if pid <= 0:
                        break
                except ChildProcessError:
                    break
            return
        if time.monotonic() >= deadline:
            raise InfrastructureError("candidate processes survived cleanup")
        time.sleep(0.01)


def get_candidate_processes():
    pids = []
    threads = {}
    for item in Path("/proc").iterdir():
        if not item.name.isdigit():
            continue
        try:
            fields = _status_fields(item / "status")
        except (FileNotFoundError, ProcessLookupError):
            continue
        try:
            if _is_candidate(item, fields) and _group_live(item, fields):
                pid = int(item.name)
                pids.append(pid)
                threads[pid] = int(fields["Threads"])
        except (KeyError, ValueError, IndexError) as exc:
            raise InfrastructureError("cannot inspect candidate processes") from exc
    return pids, threads


def get_candidate_threads(pid):
    results = []
    task_dir = Path(f"/proc/{pid}/task")
    if not task_dir.is_dir():
        if Path(f"/proc/{pid}").exists():
            raise InfrastructureError("cannot inspect candidate threads")
        return results
    for tid_dir in task_dir.iterdir():
        if not tid_dir.name.isdigit():
            continue
        try:
            comm = (tid_dir / "comm").read_bytes().decode("utf-8", "replace").strip()
            stat_line = (tid_dir / "stat").read_bytes()
        except (FileNotFoundError, ProcessLookupError):
            continue
        try:
            fields = stat_line[stat_line.rindex(b")") + 2:].split()
            results.append((int(tid_dir.name), comm, int(fields[11]) + int(fields[12])))
        except (ValueError, IndexError) as exc:
            raise InfrastructureError("cannot inspect candidate threads") from exc
    return results


def limits():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1024**3, 1024**3))
    resource.setrlimit(resource.RLIMIT_NOFILE, (1024, 1024))
    if not DEV:
        resource.setrlimit(resource.RLIMIT_NPROC, (1024, 1024))


def launch(args, work, env, log, pass_fds=()):
    if DEV:
        proc = subprocess.Popen(args, cwd=work, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                pass_fds=pass_fds, start_new_session=True, preexec_fn=limits)
        _SESSIONS.add(proc.pid)
        return proc
    return subprocess.Popen(
        ["setpriv", "--reuid=2000", "--regid=2000", "--clear-groups",
         "--no-new-privs", "--bounding-set=-all", "--inh-caps=-all", "--ambient-caps=-all", *args],
        cwd=work, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
        pass_fds=pass_fds, start_new_session=True, preexec_fn=limits)


class Channel:
    def __init__(self, sock, deadline):
        self.sock = sock
        self.deadline = deadline

    def timeout(self):
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("candidate did not respond before the deadline; see candidate.log")
        self.sock.settimeout(remaining)

    def send(self, obj):
        data = json.dumps(obj, allow_nan=False).encode()
        self.timeout()
        try:
            self.sock.sendall(struct.pack("!I", len(data)) + data)
        except (BrokenPipeError, ConnectionResetError) as exc:
            raise SubmissionError("candidate exited before receiving its command; see candidate.log") from exc

    def send_fds(self, obj, fds):
        data = json.dumps(obj, allow_nan=False).encode()
        self.timeout()
        try:
            socket.send_fds(self.sock, [struct.pack("!I", len(data)) + data], fds)
        except (BrokenPipeError, ConnectionResetError) as exc:
            raise SubmissionError("candidate exited before receiving its command; see candidate.log") from exc

    def exact(self, length):
        data = bytearray()
        while len(data) < length:
            self.timeout()
            try:
                chunk = self.sock.recv(length - len(data))
            except ConnectionResetError as exc:
                raise SubmissionError("candidate exited or closed the response channel; see candidate.log") from exc
            if not chunk:
                raise SubmissionError("candidate exited or closed the response channel; see candidate.log")
            data.extend(chunk)
        return bytes(data)

    def receive(self):
        length = struct.unpack("!I", self.exact(4))[0]
        if length > 1_000_000:
            raise SubmissionError("oversized candidate response")
        try:
            obj = json.loads(self.exact(length))
        except (ValueError, RecursionError) as exc:
            raise SubmissionError(f"candidate response is not valid JSON: {exc}") from exc
        if not isinstance(obj, dict):
            raise SubmissionError("candidate response must be an object")
        return obj

    def receive_fds(self, maxfds=4):
        self.timeout()
        msg, fds, _, _ = socket.recv_fds(self.sock, 8_000_000, maxfds)
        length = struct.unpack("!I", msg[:4])[0]
        obj = json.loads(msg[4:4 + length])
        if not isinstance(obj, dict):
            raise ValueError("candidate response must be an object")
        return obj, fds
