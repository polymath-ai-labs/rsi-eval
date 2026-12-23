import argparse
import ctypes
import errno
import json
import os
import select
import signal
import stat
import subprocess
import sys
import time

SHARED_WRITABLE = ("/tmp", "/var/tmp", "/dev/shm", "/run/lock", "/var/lock")
UNREADABLE_SCANS = 3
UNATTRIBUTED_S = 10.0
FD_SCAN_BUDGET = 200_000
UNACCOUNTABLE = "unaccountable"
KB = 1024
_libc = ctypes.CDLL(None, use_errno=True)


def read_bytes(path):
    with open(path, "rb") as f:
        return f.read()


KERNEL_KEYS = {b"Uid", b"Gid", b"State", b"Threads", b"Tgid", b"Pid", b"PPid"}


def status_fields(raw):
    lines = raw.split(b"\n")
    tgid = max((i for i, line in enumerate(lines) if line.startswith(b"Tgid:")), default=-1)
    out = {}
    for i, line in enumerate(lines):
        k, _, v = line.partition(b":")
        k = k.strip()
        if i > tgid or k in KERNEL_KEYS:
            out[k] = v.strip()
    return out


def kb(fields, key):
    v = fields.get(key)
    if v is None:
        return None
    try:
        return int(v.split()[0]) * KB
    except (ValueError, IndexError):
        return None


def uid_procs(uid):
    want = str(uid).encode()
    found = {}
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            f = status_fields(read_bytes(f"/proc/{entry}/status"))
        except (FileNotFoundError, ProcessLookupError):
            continue
        if want not in f.get(b"Uid", b"").split():
            continue
        state = f.get(b"State", b"?")[:1]
        threads = int((f.get(b"Threads") or b"1").split()[0] or 1)
        if state in (b"Z", b"X"):
            if threads <= 1:
                continue
            try:
                for tid in os.listdir(f"/proc/{entry}/task"):
                    tf = status_fields(read_bytes(f"/proc/{entry}/task/{tid}/status"))
                    if tf.get(b"State", b"Z")[:1] not in (b"Z", b"X"):
                        f = {**f, **{k: v for k, v in tf.items() if k.startswith((b"Rss", b"Vm"))}}
                        break
            except OSError:
                pass
        found[int(entry)] = f
    return found


def kill_uid(uid, timeout=10.0):
    deadline = time.monotonic() + timeout
    while True:
        pids = list(uid_procs(uid))
        if not pids:
            return True
        for pid in pids:
            try:
                os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        if time.monotonic() > deadline:
            return False
        time.sleep(0.05)


class FsUid:

    def __init__(self, uid, gid=None):
        self.uid, self.gid = uid, uid if gid is None else gid

    def __enter__(self):
        _libc.setfsgid(self.gid)
        _libc.setfsuid(self.uid)
        self.ok = _libc.setfsuid(-1) == self.uid and _libc.setfsgid(-1) == self.gid
        return self.ok

    def __exit__(self, *exc):
        _libc.setfsuid(0)
        _libc.setfsgid(0)
        if _libc.setfsuid(-1) != 0 or _libc.setfsgid(-1) != 0:
            raise RuntimeError("could not restore the watcher's filesystem uid")


def tmpfs_mounts():
    out = []
    try:
        for line in read_bytes("/proc/self/mounts").decode(errors="replace").splitlines():
            f = line.split()
            path = f[1].encode().decode("unicode_escape") if len(f) >= 3 else ""
            if f[2:3] and f[2] in ("tmpfs", "ramfs") and not path.startswith(("/proc/", "/sys/")):
                out.append(path)
    except OSError:
        pass
    return out


def dev_of(path):
    try:
        return os.stat(path).st_dev
    except OSError:
        return None


def owned_files(uid, dirs):
    out = {}
    for d in dirs:
        if not os.path.isdir(d):
            continue
        r = subprocess.run(["/usr/bin/find", d, "-xdev", "-user", str(uid), "-type", "f", "-printf", "%D %i %b\\n"],
                           capture_output=True, timeout=60)
        for line in r.stdout.splitlines():
            try:
                dev, ino, blocks = (int(x) for x in line.split())
            except ValueError:
                continue
            out[(dev, ino)] = blocks * 512
    return out


def _scan_fds(pid, tmpfs_devs, budget=None):
    shm, deleted = {}, {}
    for fd in os.listdir(f"/proc/{pid}/fd"):
        if budget is not None:
            if budget[0] <= 0:
                raise RuntimeError(f"{UNACCOUNTABLE}: the uid's processes hold more than {FD_SCAN_BUDGET} open files, "
                                   f"more than one scan reads (what they hold would not be counted)")
            budget[0] -= 1
        p = f"/proc/{pid}/fd/{fd}"
        try:
            st = os.stat(p)
            if not stat.S_ISREG(st.st_mode):
                continue
            try:
                link = os.readlink(p)
            except OSError as e:
                if e.errno != errno.ENAMETOOLONG:
                    raise
                link = ""
        except (FileNotFoundError, ProcessLookupError):
            continue
        key = (st.st_dev, st.st_ino)
        size = st.st_blocks * 512
        memfd = link.startswith("/memfd:")
        if memfd or st.st_dev in tmpfs_devs:
            shm[key] = size
        if st.st_nlink == 0 and not memfd:
            deleted[key] = size
    return shm, deleted


def _pss_anon(pid):
    f = status_fields(read_bytes(f"/proc/{pid}/smaps_rollup"))
    v, sh = kb(f, b"Pss_Anon"), kb(f, b"Pss_Shmem")
    if v is None:
        raise PermissionError("no Pss_Anon")
    return v, sh or 0


def _scan_as(uid, pids, tmpfs_devs, timeout=5.0, what="fds", budget=None):
    r, w = os.pipe()
    child = os.fork()
    if child == 0:
        try:
            os.close(r)
            os.setgroups([])
            os.setresgid(uid, uid, 0)
            os.setresuid(uid, uid, 0)
            out = {"shm": [], "deleted": [], "bad": [], "pss": {}, "over": ""}
            for pid in pids:
                try:
                    if what == "pss":
                        out["pss"][str(pid)] = list(_pss_anon(pid))
                        continue
                    shm, deleted = _scan_fds(pid, tmpfs_devs, budget)
                except (FileNotFoundError, ProcessLookupError):
                    continue
                except PermissionError:
                    out["bad"].append(pid)
                    continue
                except RuntimeError as e:
                    out["over"] = str(e)
                    break
                out["shm"] += [[*k, v] for k, v in shm.items()]
                out["deleted"] += [[*k, v] for k, v in deleted.items()]
            data = json.dumps(out).encode()
            while data:
                data = data[os.write(w, data):]
        finally:
            os._exit(0)
    os.close(w)
    buf, deadline = b"", time.monotonic() + timeout
    try:
        while True:
            left = deadline - time.monotonic()
            ready = select.select([r], [], [], max(0.0, left))[0] if left > 0 else []
            if not ready:
                return None
            data = os.read(r, 1 << 16)
            if not data:
                break
            buf += data
    finally:
        os.close(r)
        try:
            os.kill(child, signal.SIGKILL)
        except ProcessLookupError:
            pass
        os.waitpid(child, 0)
    try:
        return json.loads(buf)
    except ValueError:
        return None


def pss_anon(uid, pids):
    out, todo = {}, []
    for pid in pids:
        try:
            out[pid] = _pss_anon(pid)
            continue
        except (FileNotFoundError, ProcessLookupError):
            continue
        except PermissionError:
            pass
        try:
            with FsUid(uid) as ok:
                if ok:
                    out[pid] = _pss_anon(pid)
                    continue
        except (FileNotFoundError, ProcessLookupError):
            continue
        except PermissionError:
            pass
        todo.append(pid)
    if todo and os.path.exists("/proc/self/smaps_rollup"):
        res = _scan_as(uid, todo, set(), what="pss")
        if res is not None:
            out.update({int(k): tuple(v) for k, v in res["pss"].items()})
    return out


def free_space(dirs):
    out = {}
    for d in dirs:
        try:
            v = os.statvfs(d)
            dev = os.stat(d).st_dev
        except OSError:
            continue
        out[dev] = v.f_bavail * v.f_frsize
    return out


def held_files(uid, pids, tmpfs_devs, budget=None):
    shm, deleted, todo = {}, {}, []
    for pid in pids:
        try:
            a, b = _scan_fds(pid, tmpfs_devs, budget)
            shm.update(a)
            deleted.update(b)
            continue
        except (FileNotFoundError, ProcessLookupError):
            continue
        except PermissionError:
            pass
        try:
            with FsUid(uid) as ok:
                if ok:
                    a, b = _scan_fds(pid, tmpfs_devs, budget)
                    shm.update(a)
                    deleted.update(b)
                    continue
        except (FileNotFoundError, ProcessLookupError):
            continue
        except PermissionError:
            pass
        todo.append(pid)
    unreadable = set()
    if todo:
        res = _scan_as(uid, todo, tmpfs_devs, budget=budget)
        if res is None:
            unreadable = set(todo)
        elif res.get("over"):
            raise RuntimeError(res["over"])
        else:
            shm.update({(d, i): v for d, i, v in res["shm"]})
            deleted.update({(d, i): v for d, i, v in res["deleted"]})
            unreadable = set(res["bad"])
    return shm, deleted, unreadable


def sysv_shm(uid):
    total = 0
    try:
        header, *rows = read_bytes("/proc/sysvipc/shm").decode().splitlines()
    except (OSError, ValueError):
        return 0
    cols = header.split()
    for row in rows:
        f = dict(zip(cols, row.split()))
        if str(uid) in (f.get("uid"), f.get("cuid")):
            total += int(f.get("size", 0))
    return total


def own_cgroup_stat():
    try:
        for line in read_bytes("/proc/self/cgroup").decode().splitlines():
            if line.startswith("0::"):
                p = "/sys/fs/cgroup" + line[3:].rstrip("/") + "/memory.stat"
                if os.path.exists(p):
                    return p
    except OSError:
        pass
    return "/sys/fs/cgroup/memory.stat" if os.path.exists("/sys/fs/cgroup/memory.stat") else None


def cgroup_bytes(path):
    f = {}
    for line in read_bytes(path).decode().splitlines():
        k, _, v = line.partition(" ")
        f[k] = v
    return int(f["anon"]) + int(f["shmem"])


def meminfo():
    f = status_fields(read_bytes("/proc/meminfo"))
    return kb(f, b"AnonPages") or 0, kb(f, b"Shmem") or 0


def is_gvisor():
    if "gvisor" in os.uname().release.lower():
        return True
    try:
        own = read_bytes("/proc/self/status")
    except OSError:
        return False
    return not os.path.exists("/proc/self/smaps_rollup") and b"RssAnon" not in own


def probe_shmem():
    votes = 0
    for _ in range(3):
        a0, s0 = meminfo()
        fd = os.memfd_create("probe")
        try:
            os.write(fd, b"\1" * (128 << 20))
            deadline = time.monotonic() + 3.0
            while True:
                a1, s1 = meminfo()
                if s1 - s0 >= 96 << 20 or time.monotonic() > deadline:
                    break
                time.sleep(0.05)
            votes += (s1 - s0 >= 96 << 20) and (a1 - a0 >= 96 << 20)
        finally:
            os.close(fd)
        time.sleep(0.2)
    return 1 if votes >= 2 else 0


class Watch:
    def __init__(self, a):
        self.uid, self.mem_cap, self.disk_cap = a.uid, a.mem_cap, a.disk_cap
        self.disk_dirs = list(SHARED_WRITABLE) + list(a.disk_dir)
        self.shmem_in_anon = a.shmem_in_anon
        mode = a.mode
        if a.cgroup:
            stat_path = os.path.join(a.cgroup, "memory.stat")
            self.cg = stat_path if os.path.exists(stat_path) else None
            self.source = "engine-cgroup" if self.cg else "process (the engine cgroup has no memory controller)"
            if mode in ("auto", "cgroup"):
                mode = "cgroup" if self.cg else "process"
        else:
            self.cg = own_cgroup_stat()
            if mode == "auto":
                mode = "meminfo" if is_gvisor() else ("cgroup" if self.cg else "process")
            self.source = {"cgroup": "sandbox-cgroup", "meminfo": "meminfo", "process": "process"}.get(mode, mode)
            if mode == "cgroup" and not self.cg:
                raise RuntimeError("no readable cgroup memory.stat")
        self.mode = mode
        self.tmpfs = tmpfs_mounts()
        self.tmpfs_devs = {d for d in (dev_of(m) for m in self.tmpfs) if d is not None}
        self.base = self.total_source()
        self.leader = None
        self.misses = 0
        self.peak_mem = self.peak_disk = self.peak_proc = self.peak_lost = 0
        self.unreadable = 0
        self.unread_scans = 0
        self.scans = 0
        self.over = None
        self.held = False
        self.pss = {}
        self.objects = 0
        self.rss_fallback = 0
        self.disk_base = free_space(self.disk_dirs)
        self.unattributed_since = None
        self.last_disk = self.last_full = 0.0
        self.disk_every = a.disk_every

    def total_source(self):
        if self.mode == "cgroup":
            return cgroup_bytes(self.cg)
        if self.mode == "meminfo":
            a, s = meminfo()
            return a if self.shmem_in_anon else a + s
        return 0

    def memory(self, procs, full):
        anon, shared_max, shared_pss = 0, 0, 0
        if self.mode == "process" and full:
            self.pss = pss_anon(self.uid, list(procs))
        fallback = 0
        for pid, f in procs.items():
            ra, rs = kb(f, b"RssAnon"), kb(f, b"RssShmem")
            rss = ra if ra is not None else (kb(f, b"VmRSS") or 0)
            if self.mode == "process" and pid in self.pss:
                p_anon, p_shmem = self.pss[pid]
                anon += p_anon
                shared_pss += p_shmem
            else:
                anon += rss
                fallback += 1
                shared_max = max(shared_max, rs or 0)
        if self.mode == "process" and full:
            self.rss_fallback = max(self.rss_fallback, fallback)
        if self.mode == "process" and full:
            shm, _, unreadable = held_files(self.uid, list(procs), self.tmpfs_devs, budget=[FD_SCAN_BUDGET])
            self.note_unreadable(unreadable)
            shm.update(owned_files(self.uid, self.tmpfs))
            self.objects = sum(shm.values()) + sysv_shm(self.uid)
        view = anon + max(shared_pss if self.pss else shared_max, self.objects)
        if self.mode == "process":
            return view, view
        return max(0, self.total_source() - self.base), view

    def disk(self, procs):
        files = owned_files(self.uid, self.disk_dirs)
        _, deleted, unreadable = held_files(self.uid, list(procs), self.tmpfs_devs, budget=[FD_SCAN_BUDGET])
        self.note_unreadable(unreadable)
        files.update(deleted)
        now = free_space(self.disk_dirs)
        wrote = sum(max(0, base - now.get(dev, base)) for dev, base in self.disk_base.items())
        return sum(files.values()), wrote

    def note_unreadable(self, pids):
        self.unreadable = max(self.unreadable, len(pids))
        self.unread_scans = self.unread_scans + 1 if pids else 0
        if self.unread_scans >= UNREADABLE_SCANS:
            raise RuntimeError(f"{UNACCOUNTABLE}: the open files of the uid's processes could not be read in "
                               f"{UNREADABLE_SCANS} scans in a row (what they hold would not be counted)")

    def check_leader(self, procs):
        if self.leader is None:
            return
        try:
            f = status_fields(read_bytes(f"/proc/{self.leader}/status"))
            alive = f.get(b"State", b"Z")[:1] not in (b"Z", b"X")
        except (FileNotFoundError, ProcessLookupError):
            alive = False
        except OSError:
            alive = True
        if alive and (self.leader not in procs or kb(procs[self.leader], b"VmRSS") == 0):
            self.misses += 1
            if self.misses >= 3:
                raise RuntimeError(f"the process scan does not see the worker (pid {self.leader}) or reads no memory "
                                   "for it")
        else:
            self.misses = 0

    def step(self):
        procs = uid_procs(self.uid)
        self.check_leader(procs)
        now = time.monotonic()
        full_mem = now - self.last_full >= 1.0
        if full_mem:
            self.last_full = now
        full = now - self.last_disk >= self.disk_every
        mem, view = self.memory(procs, full_mem)
        if mem > self.mem_cap:
            if time.monotonic() - self.last_full >= 0.5:
                self.last_full = time.monotonic()
                mem, view = self.memory(uid_procs(self.uid), True)
            else:
                mem, view = self.memory(uid_procs(self.uid), False)
        self.peak_mem, self.peak_proc = max(self.peak_mem, mem), max(self.peak_proc, view)
        if mem > self.mem_cap:
            self.over = f"over memory {mem} {self.mode}"
            print(self.over, flush=True)
            kill_uid(self.uid)
            return
        if full:
            self.last_disk = now
            owned, lost = self.disk(procs)
            if max(owned, lost) > self.disk_cap:
                owned, lost = self.disk(uid_procs(self.uid))
            self.peak_disk = max(self.peak_disk, owned)
            self.peak_lost = max(self.peak_lost, lost)
            if owned > self.disk_cap:
                self.over = f"over disk {owned}"
                print(self.over, flush=True)
                kill_uid(self.uid)
                return
            if lost <= self.disk_cap:
                self.unattributed_since = None
            elif self.unattributed_since is None:
                self.unattributed_since = now
            elif now - self.unattributed_since >= UNATTRIBUTED_S:
                raise RuntimeError(f"the scratch filesystems lost {lost} bytes since the watch started, over the "
                                   f"{self.disk_cap} byte disk limit, while the files the uid owns or holds open come "
                                   f"to {owned}, for {now - self.unattributed_since:.0f} s: the rest cannot be "
                                   "attributed to the uid")
        self.scans += 1


def main():
    if len(sys.argv) == 2 and sys.argv[1] == "--probe-shmem":
        print(f"shmem_in_anon {probe_shmem()}", flush=True)
        return 0
    ap = argparse.ArgumentParser()
    ap.add_argument("uid", type=int)
    ap.add_argument("mem_cap", type=int)
    ap.add_argument("disk_cap", type=int)
    ap.add_argument("--mode", default="auto", choices=("auto", "cgroup", "meminfo", "process"))
    ap.add_argument("--cgroup", default="", help="the engine's own cgroup directory, when it has one")
    ap.add_argument("--shmem-in-anon", type=int, default=0)
    ap.add_argument("--disk-dir", action="append", default=[])
    ap.add_argument("--interval", type=float, default=0.25)
    ap.add_argument("--disk-every", type=float, default=2.0)
    a = ap.parse_args()
    try:
        w = Watch(a)
    except Exception as e:
        print(f"error {type(e).__name__}: {e}", flush=True)
        return 1
    print(f"ready {w.mode} {w.source}", flush=True)
    buf, failed = b"", False
    while True:
        ready, _, _ = select.select([0], [], [], a.interval)
        if not failed and w.over is None and not w.held:
            try:
                w.step()
            except Exception as e:
                failed = True
                print(f"error {type(e).__name__}: {e}", flush=True)
        if not ready:
            continue
        data = os.read(0, 4096)
        if not data:
            return 0
        buf += data
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            cmd = line.decode(errors="replace").split()
            if cmd[:1] == ["leader"] and len(cmd) == 2:
                w.leader = int(cmd[1])
                print("ok", flush=True)
            elif cmd == ["hold"]:
                w.held = True
                print("ok", flush=True)
            elif cmd == ["peak"]:
                print(f"peak {w.peak_mem} {w.peak_disk} {w.unreadable} {w.scans} {w.peak_proc} {w.rss_fallback} {w.peak_lost}",
                      flush=True)
            elif cmd == ["quit"]:
                return 0
            else:
                print(f"error unknown command {cmd!r}", flush=True)
                return 1


if __name__ == "__main__":
    sys.exit(main())
