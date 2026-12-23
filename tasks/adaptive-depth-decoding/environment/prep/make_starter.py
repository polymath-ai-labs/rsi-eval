import json
import os
import sys

sys.path.insert(0, "/workspace/runtime")
import depthkit as dk
from safetensors.torch import save_file

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, "depth_config.json"), "w") as f:
    json.dump(dk.starter_config(), f, indent=1)
save_file({}, os.path.join(out, "depth.safetensors"))
