"""GPU smoke test: rasterize random 3D Gaussians with gsplat, forward + backward.

Run from the gsplat-grok repo:  uv run python smoke_rasterize.py
Writes smoke_rasterize.png next to the script.
"""

import time
from pathlib import Path

import torch
from torchvision.utils import save_image

from gsplat import rasterization

torch.manual_seed(0)
device = torch.device("cuda")

N, W, H = 100_000, 800, 600

# Gaussians scattered in a box in front of a camera at the origin looking down +z.
means = torch.empty(N, 3, device=device)
means[:, 0].uniform_(-1.5, 1.5)
means[:, 1].uniform_(-1.0, 1.0)
means[:, 2].uniform_(3.0, 6.0)
quats = torch.nn.functional.normalize(torch.randn(N, 4, device=device), dim=-1)
scales = torch.empty(N, 3, device=device).uniform_(0.005, 0.03)
opacities = torch.empty(N, device=device).uniform_(0.3, 0.9)  # post-activation
colors = torch.rand(N, 3, device=device)  # post-activation RGB

for t in (means, quats, scales, opacities, colors):
    t.requires_grad_(True)

viewmats = torch.eye(4, device=device)[None]  # [1, 4, 4] world-to-camera
f = 600.0
Ks = torch.tensor([[f, 0.0, W / 2], [0.0, f, H / 2], [0.0, 0.0, 1.0]], device=device)[None]


def render():
    return rasterization(means, quats, scales, opacities, colors, viewmats, Ks, W, H)


render()  # warm-up: first call pays one-time CUDA setup costs
torch.cuda.synchronize()

t0 = time.perf_counter()
image, alpha, meta = render()
torch.cuda.synchronize()
t_fwd = time.perf_counter() - t0

t0 = time.perf_counter()
image.mean().backward()
torch.cuda.synchronize()
t_bwd = time.perf_counter() - t0

print(f"image {tuple(image.shape)}, alpha {tuple(alpha.shape)}")
print(f"alpha coverage: {(alpha > 0.5).float().mean().item():.1%} of pixels")
print(f"forward {t_fwd * 1e3:.2f} ms, backward {t_bwd * 1e3:.2f} ms")
for name, t in (
    ("means", means),
    ("scales", scales),
    ("opacities", opacities),
    ("colors", colors),
):
    g = t.grad
    print(
        f"grad {name:9s}: finite={bool(torch.isfinite(g).all())}, nonzero={int((g != 0).any(dim=-1).sum()) if g.dim() > 1 else int((g != 0).sum())}"
    )
print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")

out = Path(__file__).with_suffix(".png")
save_image(image[0].permute(2, 0, 1).clamp(0, 1), out)
print(f"wrote {out}")
