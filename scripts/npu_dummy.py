"""Hold a small allocation on the job's NPU, as a neighbour would (spec §17.5 test 5).

    anode run -t NAME --npus D --max-time 15m '~/moe-reliability-ascend/.venv/bin/python scripts/npu_dummy.py 480'

Runs under the trial venv on the node (needs torch_npu). The argument is how long to hold, in seconds.
"""

import sys
import time

import torch
import torch_npu  # noqa: F401  (registers the npu device)

hold_s = float(sys.argv[1]) if len(sys.argv) > 1 else 300.0
x = torch.empty(256 << 20, dtype=torch.uint8, device="npu")  # 256 MiB on ASCEND_RT_VISIBLE_DEVICES' first device
torch.npu.synchronize()
print(f"npu_dummy: holding 256 MiB for {hold_s:.0f} s", flush=True)
time.sleep(hold_s)
print("npu_dummy: done", flush=True)
