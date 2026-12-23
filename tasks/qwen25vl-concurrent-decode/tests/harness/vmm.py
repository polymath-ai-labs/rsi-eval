import ctypes

CU_MEM_ALLOCATION_TYPE_PINNED = 1
CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR = 1
CU_MEM_LOCATION_TYPE_DEVICE = 1
CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3
CU_MEM_ALLOC_GRANULARITY_RECOMMENDED = 1

_cuda = None


class _Location(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class _AllocFlags(ctypes.Structure):
    _fields_ = [("compressionType", ctypes.c_ubyte), ("gpuDirectRDMACapable", ctypes.c_ubyte),
                ("usage", ctypes.c_ushort), ("reserved", ctypes.c_ubyte * 4)]


class _Prop(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("requestedHandleTypes", ctypes.c_int),
                ("location", _Location), ("win32HandleMetaData", ctypes.c_void_p),
                ("allocFlags", _AllocFlags)]


class _Access(ctypes.Structure):
    _fields_ = [("location", _Location), ("flags", ctypes.c_int)]


class VMMError(RuntimeError):
    pass


def _lib():
    global _cuda
    if _cuda is None:
        _cuda = ctypes.CDLL("libcuda.so.1")
    return _cuda


def _check(name, *args):
    rc = getattr(_lib(), name)(*args)
    if rc:
        text = ctypes.c_char_p()
        _lib().cuGetErrorString(rc, ctypes.byref(text))
        raise VMMError(f"{name} failed: {rc} {text.value.decode() if text.value else ''}".strip())


def _prop(device):
    prop = _Prop()
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED
    prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
    prop.location = _Location(CU_MEM_LOCATION_TYPE_DEVICE, device)
    return prop


def granularity(device=0):
    size = ctypes.c_size_t()
    prop = _prop(device)
    _check("cuMemGetAllocationGranularity", ctypes.byref(size), ctypes.byref(prop),
           CU_MEM_ALLOC_GRANULARITY_RECOMMENDED)
    return size.value


class Mapping:

    def __init__(self, handle, size, device):
        self.handle, self.size, self.device = handle, size, device
        self.ptr = ctypes.c_uint64()
        _check("cuMemAddressReserve", ctypes.byref(self.ptr), ctypes.c_size_t(size),
               ctypes.c_size_t(0), ctypes.c_uint64(0), ctypes.c_uint64(0))
        try:
            _check("cuMemMap", self.ptr, ctypes.c_size_t(size), ctypes.c_size_t(0),
                   ctypes.c_uint64(handle), ctypes.c_uint64(0))
            access = _Access(_Location(CU_MEM_LOCATION_TYPE_DEVICE, device), CU_MEM_ACCESS_FLAGS_PROT_READWRITE)
            _check("cuMemSetAccess", self.ptr, ctypes.c_size_t(size), ctypes.byref(access), ctypes.c_size_t(1))
        except Exception:
            _lib().cuMemUnmap(self.ptr, ctypes.c_size_t(size))
            _lib().cuMemAddressFree(self.ptr, ctypes.c_size_t(size))
            _lib().cuMemRelease(ctypes.c_uint64(handle))
            raise

    @property
    def __cuda_array_interface__(self):
        return {"shape": (self.size,), "typestr": "|u1", "data": (self.ptr.value, False), "version": 3}

    def export_fd(self):
        fd = ctypes.c_int(-1)
        _check("cuMemExportToShareableHandle", ctypes.byref(fd), ctypes.c_uint64(self.handle),
               CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, ctypes.c_uint64(0))
        return fd.value

    def release(self):
        if self.handle is None:
            return
        _check("cuMemUnmap", self.ptr, ctypes.c_size_t(self.size))
        _check("cuMemAddressFree", self.ptr, ctypes.c_size_t(self.size))
        _check("cuMemRelease", ctypes.c_uint64(self.handle))
        self.handle = None


def allocate(nbytes, device=0):
    step = granularity(device)
    size = max(step, -(-nbytes // step) * step)
    handle = ctypes.c_uint64()
    prop = _prop(device)
    _check("cuMemCreate", ctypes.byref(handle), ctypes.c_size_t(size), ctypes.byref(prop), ctypes.c_uint64(0))
    return Mapping(handle.value, size, device)


def import_fd(fd, size, device=0):
    handle = ctypes.c_uint64()
    _check("cuMemImportFromShareableHandle", ctypes.byref(handle), ctypes.c_void_p(fd),
           CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR)
    return Mapping(handle.value, size, device)
