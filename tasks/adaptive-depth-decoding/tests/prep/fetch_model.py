import os
import sys
import time

os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")
from huggingface_hub import snapshot_download


def retry(fn, attempts=5, base_delay=2.0, max_delay=60.0):
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as err:
            if attempt == attempts:
                raise
            delay = min(max_delay, base_delay * (2 ** (attempt - 1)))
            print(f"retry {attempt}/{attempts - 1} in {delay:.0f}s after {type(err).__name__}: {err}",
                  file=sys.stderr, flush=True)
            time.sleep(delay)


if __name__ == "__main__":
    retry(lambda: snapshot_download(
        "Qwen/Qwen3-1.7B", revision="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e", local_dir=sys.argv[1],
        allow_patterns=["*.json", "*.safetensors", "merges.txt", "vocab.json", "LICENSE"],
        etag_timeout=60,
    ))
