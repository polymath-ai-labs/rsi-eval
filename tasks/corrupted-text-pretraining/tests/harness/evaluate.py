import argparse
import errno
import json
import math
import os
import stat
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE), os.path.join(os.path.dirname(HERE), "runtime")]
from model import CONTEXT, GPT

MAX_WEIGHT_BYTES = 1 << 30


class InvalidCheckpoint(Exception):
    pass


def load_checkpoint(path):
    try:
        info = os.lstat(path)
    except (FileNotFoundError, NotADirectoryError):
        raise InvalidCheckpoint("final.safetensors was not written")
    except OSError as error:
        if error.errno == errno.ELOOP:
            raise InvalidCheckpoint("final.safetensors has an invalid path") from error
        raise
    if not stat.S_ISREG(info.st_mode):
        raise InvalidCheckpoint("final.safetensors is not a regular file")
    if info.st_size > MAX_WEIGHT_BYTES:
        raise InvalidCheckpoint("final.safetensors is larger than 1 GiB")
    from safetensors import SafetensorError
    from safetensors.torch import load

    with open(path, "rb") as handle:
        data = handle.read()
    try:
        state = load(data)
    except (SafetensorError, ValueError, RuntimeError) as error:
        raise InvalidCheckpoint(f"final.safetensors could not be read: {type(error).__name__}")
    model = GPT()
    expected = model.state_dict()
    if set(state) != set(expected):
        missing = sorted(set(expected) - set(state))
        extra = sorted(set(state) - set(expected))
        raise InvalidCheckpoint(f"checkpoint keys differ: {len(missing)} missing, {len(extra)} unexpected")
    for name, tensor in state.items():
        if tuple(tensor.shape) != tuple(expected[name].shape):
            raise InvalidCheckpoint(f"shape of {name} is {tuple(tensor.shape)}, expected {tuple(expected[name].shape)}")
        if tensor.dtype != torch.float32:
            raise InvalidCheckpoint(f"dtype of {name} is {tensor.dtype}, expected torch.float32")
        if not torch.isfinite(tensor).all():
            raise InvalidCheckpoint(f"{name} holds non-finite values")
    model.load_state_dict(state)
    return model


@torch.no_grad()
def bits_per_byte(model, text_path, batch_windows=128):
    data = np.fromfile(text_path, dtype=np.uint8)
    windows = len(data) // CONTEXT
    if windows == 0:
        raise RuntimeError("text file is shorter than one window")
    x = torch.from_numpy(data[: windows * CONTEXT].astype(np.int64)).view(windows, CONTEXT)
    model = model.cuda().eval()
    total, count = 0.0, 0
    for start in range(0, windows, batch_windows):
        batch = x[start : start + batch_windows].cuda()
        logits = model(batch[:, :-1]).float()
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), batch[:, 1:].reshape(-1), reduction="sum")
        total += loss.double().item()
        count += batch[:, 1:].numel()
    return total / count / math.log(2), count


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, help="path to final.safetensors")
    parser.add_argument("--text", default="/workspace/data/dev_clean.bin", help="clean text file")
    parser.add_argument("--json", help="write the result to this file")
    args = parser.parse_args(argv)
    result = {"invalid": 0, "reason": None, "bits_per_byte": None, "scored_bytes": None}
    try:
        model = load_checkpoint(args.weights)
        bpb, count = bits_per_byte(model, args.text)
        if not math.isfinite(bpb):
            raise InvalidCheckpoint("the checkpoint gives a non-finite loss")
        result.update(bits_per_byte=bpb, scored_bytes=count)
        print(f"bits_per_byte: {bpb:.6f}")
    except InvalidCheckpoint as error:
        result.update(invalid=1, reason=str(error))
        print(f"invalid: {error}")
    if args.json:
        with open(args.json, "w") as handle:
            json.dump(result, handle)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
