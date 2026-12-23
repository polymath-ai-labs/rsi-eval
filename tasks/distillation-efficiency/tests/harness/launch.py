import ctypes
import errno
import os
import socket
import stat
import sys

SCMP_ACT_ALLOW = 0x7FFF0000
SCMP_ACT_ERRNO = 0x00050000
DENIED_SYSCALLS = (b"socket", b"socketpair", b"add_key", b"request_key", b"keyctl", b"mq_open")


def restrict_syscalls():
    class Comparison(ctypes.Structure):
        _fields_ = [("arg", ctypes.c_uint), ("op", ctypes.c_uint),
                    ("a", ctypes.c_uint64), ("b", ctypes.c_uint64)]

    libc = ctypes.CDLL(None, use_errno=True)
    seccomp = ctypes.CDLL("libseccomp.so.2")
    seccomp.seccomp_init.argtypes = [ctypes.c_uint32]
    seccomp.seccomp_init.restype = ctypes.c_void_p
    seccomp.seccomp_release.argtypes = [ctypes.c_void_p]
    seccomp.seccomp_release.restype = None
    seccomp.seccomp_arch_resolve_name.argtypes = [ctypes.c_char_p]
    seccomp.seccomp_arch_resolve_name.restype = ctypes.c_uint32
    seccomp.seccomp_arch_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    seccomp.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    seccomp.seccomp_syscall_resolve_name.restype = ctypes.c_int
    seccomp.seccomp_rule_add_array.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint, ctypes.POINTER(Comparison),
    ]
    seccomp.seccomp_load.argtypes = [ctypes.c_void_p]
    if libc.prctl(38, 1, 0, 0, 0) != 0 or libc.prctl(39, 0, 0, 0, 0) != 1:
        raise OSError("could not enable no_new_privs")
    ctx = seccomp.seccomp_init(SCMP_ACT_ALLOW)
    if not ctx:
        raise OSError("cannot initialize the seccomp filter")

    def require_success(code):
        if code != 0:
            raise OSError(f"cannot install seccomp filter: {os.strerror(-code)}")

    try:
        for arch in (b"x86", b"x32"):
            require_success(seccomp.seccomp_arch_add(ctx, seccomp.seccomp_arch_resolve_name(arch)))
        for name in DENIED_SYSCALLS:
            number = seccomp.seccomp_syscall_resolve_name(name)
            if number < 0:
                raise OSError(f"cannot resolve denied syscall {name.decode()}")
            comparison = Comparison(0, 1, socket.AF_UNIX, 0)
            count = int(name in (b"socket", b"socketpair"))
            require_success(seccomp.seccomp_rule_add_array(
                ctx, SCMP_ACT_ERRNO | errno.EPERM, number, count,
                ctypes.byref(comparison) if count else None,
            ))
        require_success(seccomp.seccomp_load(ctx))
    finally:
        seccomp.seccomp_release(ctx)
    for family in (socket.AF_INET, socket.AF_INET6):
        try:
            probe = socket.socket(family, socket.SOCK_STREAM)
        except OSError as error:
            if error.errno != errno.EPERM:
                raise OSError("network policy did not return EPERM") from error
        else:
            probe.close()
            raise OSError("network socket was permitted")


def _require_rw_chr(path):
    try:
        st = os.lstat(path)
    except FileNotFoundError as error:
        raise OSError(f"{path} does not exist") from error
    if not stat.S_ISCHR(st.st_mode):
        raise OSError(f"{path} is not a character device")
    if not os.access(path, os.R_OK | os.W_OK):
        raise OSError(f"{path} is not readable and writable by the run's user")


def check_gpu_devices(dev_dir="/dev", env=None):
    _require_rw_chr(os.path.join(dev_dir, "nvidiactl"))
    for name in ("nvidia-uvm", "nvidia-uvm-tools"):
        path = os.path.join(dev_dir, name)
        if os.path.lexists(path) and stat.S_ISCHR(os.lstat(path).st_mode):
            _require_rw_chr(path)
    compute = {
        int(name[6:]): os.path.join(dev_dir, name)
        for name in os.listdir(dev_dir)
        if name.startswith("nvidia") and name[6:].isascii() and name[6:].isdigit()
        and stat.S_ISCHR(os.lstat(os.path.join(dev_dir, name)).st_mode)
    }
    if not compute:
        raise OSError(f"no {os.path.join(dev_dir, 'nvidia<N>')} compute device exists")
    ordered = [compute[i] for i in sorted(compute)]
    mapping = os.environ if env is None else env
    if "CUDA_VISIBLE_DEVICES" not in mapping:
        targets = ordered
    else:
        raw = mapping["CUDA_VISIBLE_DEVICES"]
        entries = [p.strip() for p in raw.split(",") if p.strip()]
        if not entries or any(e.lower() in ("all", "none", "void") for e in entries):
            raise OSError(f"CUDA_VISIBLE_DEVICES={raw!r} does not expose a usable GPU")
        if len(entries) != 1:
            raise OSError(f"expected one visible GPU, found {len(entries)} in CUDA_VISIBLE_DEVICES={raw!r}")
        entry = entries[0]
        if entry.isascii() and entry.isdigit():
            idx = int(entry)
            target = compute.get(idx) or (ordered[idx] if idx < len(ordered) else None)
            if target is None:
                raise OSError(f"{os.path.join(dev_dir, f'nvidia{idx}')} does not exist")
            targets = [target]
        else:
            targets = ordered
    for path in targets:
        _require_rw_chr(path)


def main():
    status, go, uid, gid = (int(value) for value in sys.argv[1:5])
    os.set_inheritable(status, False)
    os.set_inheritable(go, False)
    try:
        if sys.argv[5:6] != ["--"] or len(sys.argv) < 7:
            raise OSError("usage: launch.py STATUS GO UID GID -- PROGRAM [ARGUMENT ...]")
        os.setgroups([])
        os.setgid(gid)
        os.setuid(uid)
        if os.getresuid() != (uid, uid, uid) or os.getresgid() != (gid, gid, gid) or os.getgroups():
            raise OSError("the run's user and groups were not set")
        check_gpu_devices()
        restrict_syscalls()
        os.write(status, b"R")
        if os.read(go, 1) != b"G":
            raise OSError("not told to start")
        os.execv(sys.argv[6], sys.argv[6:])
    except OSError as error:
        os.write(status, b"E" + str(error).encode(errors="replace")[:500])
        return 125


if __name__ == "__main__":
    raise SystemExit(main())
