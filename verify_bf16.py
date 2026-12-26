import torch
import numpy as np

print("numpy:", np.__version__)

print("torch:", torch.__version__, "cuda:", torch.version.cuda)
print("device:", torch.cuda.get_device_name(0))
print("cuda available:", torch.cuda.is_available())
print("bf16 supported:", torch.cuda.is_bf16_supported())

assert torch.cuda.is_available(), "CUDA is not available"
assert torch.cuda.is_bf16_supported(), "bf16 is not supported"

torch.manual_seed(0)
device = "cuda"
model = torch.nn.Sequential(
    torch.nn.Linear(64, 128),
    torch.nn.ReLU(),
    torch.nn.Linear(128, 1),
).to(device)
opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
x = torch.randn(32, 64, device=device)
y = torch.randn(32, 1, device=device)

for i in range(30):
    opt.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        out = model(x)
        loss = torch.nn.functional.mse_loss(out, y)
    loss.backward()
    opt.step()

print("final loss:", float(loss.detach()))
print("output dtype:", out.dtype)
print("bf16 training OK")
