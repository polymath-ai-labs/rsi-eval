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
from student import CONTEXT, Student

MAX_WEIGHT_BYTES = 1 << 30


class InvalidCheckpoint(Exception):
    pass


def load_checkpoint(path):
    try:
        info = os.lstat(path)
    except (FileNotFoundError, NotADirectoryError):
        raise InvalidCheckpoint("weights.safetensors was not written")
    except OSError as error:
        if error.errno == errno.ELOOP:
            raise InvalidCheckpoint("weights.safetensors has an invalid path") from error
        raise
    if not stat.S_ISREG(info.st_mode):
        raise InvalidCheckpoint("weights.safetensors is not a regular file")
    if info.st_size > MAX_WEIGHT_BYTES:
        raise InvalidCheckpoint("weights.safetensors is larger than 1 GiB")
    from safetensors import SafetensorError
    from safetensors.torch import load_file

    try:
        state = load_file(path, device="cpu")
    except (SafetensorError, ValueError, RuntimeError) as error:
        raise InvalidCheckpoint(f"weights.safetensors could not be read: {type(error).__name__}")
    model = Student()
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
def mean_loss(model, tokens_path, batch_windows=50):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tokens = np.fromfile(tokens_path, dtype=np.uint16)
    windows = len(tokens) // CONTEXT
    if windows == 0:
        raise RuntimeError("token file is shorter than one window")
    data = torch.from_numpy(tokens[: windows * CONTEXT].astype(np.int64)).view(windows, CONTEXT)
    model = model.cuda().eval()
    total = 0.0
    count = 0
    for start in range(0, windows, batch_windows):
        batch = data[start : start + batch_windows].cuda()
        logits = model(batch[:, :-1]).float()
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), batch[:, 1:].reshape(-1), reduction="sum")
        total += loss.double().item()
        count += batch[:, 1:].numel()
    return total / count, count


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, help="path to weights.safetensors")
    parser.add_argument("--tokens", default="/workspace/data/dev.bin", help="uint16 token file")
    parser.add_argument("--json", help="write the result to this file")
    args = parser.parse_args(argv)
    result = {"invalid": 0, "reason": None, "loss_nats": None, "perplexity": None, "scored_tokens": None}
    try:
        model = load_checkpoint(args.weights)
        loss, count = mean_loss(model, args.tokens)
        if not math.isfinite(loss):
            raise InvalidCheckpoint("the checkpoint gives a non-finite loss")
        try:
            perplexity = math.exp(loss)
        except OverflowError:
            raise InvalidCheckpoint(f"loss {loss} nats/token gives a perplexity outside the finite float64 range")
        if not math.isfinite(perplexity):
            raise InvalidCheckpoint(f"loss {loss} nats/token gives a perplexity outside the finite float64 range")
        result.update(loss_nats=loss, perplexity=perplexity, scored_tokens=count)
        print(f"loss_nats: {loss:.6f}")
        print(f"perplexity: {perplexity:.4f}")
    except InvalidCheckpoint as error:
        result.update(invalid=1, reason=str(error))
        print(f"invalid: {error}")
    if args.json:
        with open(args.json, "w") as handle:
            json.dump(result, handle)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
