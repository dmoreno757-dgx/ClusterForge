"""A fixed, synthetic regression problem. No downloads or checkpoint files."""
import math
import sys
import time

import torch

seconds = int(sys.argv[1])
if not 1 <= seconds <= 600 or torch.cuda.device_count() != 1:
    raise SystemExit("Expected 1–600 seconds and exactly one visible GPU.")
torch.manual_seed(47)
batch = 2048
width = 1024
x = torch.randn(batch, width, device="cuda")
target = x * 0.5
model = torch.nn.Linear(width, width, bias=False, device="cuda")
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

def loss():
    return (model(x) - target).square().sum() / batch

initial = loss().item()
start = time.monotonic()
report = 10
steps = 0
while True:
    for _ in range(20):
        optimizer.zero_grad(set_to_none=True)
        loss().backward()
        optimizer.step()
    steps += 20
    # Synchronize through the scalar read before timing this block.
    final = loss().item()
    elapsed = time.monotonic() - start
    if not math.isfinite(final):
        raise SystemExit("Non-finite loss")
    if elapsed >= report:
        print(f"steps={steps} elapsed_s={elapsed:.2f} loss={final:.6g}", flush=True)
        report += 10
    if elapsed >= seconds:
        break
if not final < initial:
    raise SystemExit("Training loss did not decrease")
print(f"PASS gpu={torch.cuda.get_device_name(0)} torch={torch.__version__} "
      f"initial={initial:.6g} final={final:.6g} steps={steps} seconds={elapsed:.2f} "
      f"examples_per_s={steps*batch/elapsed:.1f} peak_MiB={torch.cuda.max_memory_allocated()/2**20:.1f}")
