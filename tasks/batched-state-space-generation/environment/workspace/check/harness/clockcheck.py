import json
import statistics
import subprocess
import sys
import time

import torch

smi = sys.argv[1]
x = torch.ones(1 << 28, device="cuda")
for _ in range(20):
    x.add_(1.0)
torch.cuda.synchronize()
mhz, max_mhz = [], 0
end = time.monotonic() + 3.0
while time.monotonic() < end:
    for _ in range(50):
        x.mul_(1.0000001).add_(1e-7)
    q = subprocess.run([smi, "--query-gpu=clocks.sm,clocks.max.sm", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, timeout=30)
    a, b = (int(v) for v in q.stdout.strip().splitlines()[0].split(","))
    mhz.append(a)
    max_mhz = max(max_mhz, b)
torch.cuda.synchronize()
print(json.dumps({"ratio": statistics.median(mhz) / max_mhz, "mhz": mhz, "max_mhz": max_mhz}))
