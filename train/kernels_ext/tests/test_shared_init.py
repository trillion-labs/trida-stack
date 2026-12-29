import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
import torch, os, sys
from train.models import hybrid as hy
torch.manual_seed(0); dev = "cuda"
B, L, H, K, bs, V = 2, 256, 4, 32, 32, 2
T = (1 + V) * L
def mk(*shape, dtype=torch.bfloat16): return torch.randn(*shape, device=dev, dtype=dtype)
q = torch.nn.functional.normalize(mk(B, T, H, K).float(), dim=-1).to(torch.bfloat16).requires_grad_()
k = torch.nn.functional.normalize(mk(B, T, H, K).float(), dim=-1).to(torch.bfloat16).requires_grad_()
v = mk(B, T, H, K).requires_grad_()
g = (-torch.rand(B, T, H, device=dev) * 0.1).requires_grad_()
beta = torch.rand(B, T, H, device=dev).to(torch.bfloat16).requires_grad_()
cu = torch.tensor([0, 96, 256, 320, 512], device=dev)
res = {}
for flag in ("0", "1"):
    os.environ["TRIDA_SHARED_NOISY_INIT"] = flag
    o = hy._two_stream_shared_refine(q, k, v, g, beta, L=L, V=V, cu=cu, block_size=bs, causal_mode_clean=0, causal_mode_noisy=0)
    w = torch.randn(o.shape, device=dev, generator=torch.Generator(dev).manual_seed(1)).to(o.dtype)
    res[flag] = (o.detach(),) + torch.autograd.grad((o.float() * w.float()).sum(), (q, k, v, g, beta))
names = ["out", "dq", "dk", "dv", "dg", "dbeta"]
for n, a, b in zip(names, res["0"], res["1"]):
    print(f"{n}: max abs diff {float((a.float()-b.float()).abs().max()):.3e} scale {float(a.float().abs().max()):.2e} bitwise {bool(torch.equal(a,b))}")
