#!/usr/bin/env python3
"""Copy a checkpoint without optimizer/scaler/pool state, for packaging or release."""
import sys

import torch

if len(sys.argv) != 3:
    raise SystemExit("usage: strip_ckpt.py INPUT.pt OUTPUT.pt")

ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
out = {k: v for k, v in ck.items() if k not in ("opt", "scaler", "pool")}
torch.save(out, sys.argv[2])
print(sys.argv[2], "it", out.get("it"), "steps", out.get("steps"))
