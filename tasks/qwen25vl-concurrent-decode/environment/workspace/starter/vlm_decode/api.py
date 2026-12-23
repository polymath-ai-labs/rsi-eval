import os
import tempfile

import torch


def _triton_cache_dir():
    default = os.path.join(os.path.expanduser("~"), ".triton")
    try:
        os.makedirs(default, exist_ok=True)
        if os.access(default, os.W_OK):
            return
    except OSError:
        pass
    os.environ["TRITON_CACHE_DIR"] = tempfile.mkdtemp(prefix="triton-cache-")


def _triton_libcuda_path():
    if os.environ.get("TRITON_LIBCUDA_PATH"):
        return
    candidates = os.environ.get("LD_LIBRARY_PATH", "").split(":") + [
        "/usr/local/nvidia/lib64", "/usr/local/nvidia/lib",
        "/usr/lib/x86_64-linux-gnu", "/usr/lib/wsl/lib",
    ]
    for directory in candidates:
        if directory and os.path.exists(os.path.join(directory, "libcuda.so.1")):
            os.environ["TRITON_LIBCUDA_PATH"] = directory
            return


def load():
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if "TRITON_CACHE_DIR" not in os.environ:
        _triton_cache_dir()
    _triton_libcuda_path()
    from .engine import Engine
    engine = Engine()
    torch.cuda.synchronize()
    return {"engine": engine}


def decode_batch(handle, states, max_new_tokens):
    return handle["engine"].decode(states, max_new_tokens)
