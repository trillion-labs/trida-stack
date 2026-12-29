import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
import torch, sys, time
from train.block_gated_delta_rule import chunk as ck
from train.kernels_ext.noisy_closed_form import noisy_block_closed_form, noisy_block_closed_form_v2, NoisyBlockClosedForm
torch.manual_seed(0); dev = "cuda"
def make(R, T, H, K, V):
    q = torch.nn.functional.normalize(torch.randn(R, T, H, K, device=dev), dim=-1).bfloat16().requires_grad_()
    k = torch.nn.functional.normalize(torch.randn(R, T, H, K, device=dev), dim=-1).bfloat16().requires_grad_()
    v = torch.randn(R, T, H, V, device=dev).bfloat16().requires_grad_()
    g = (-torch.rand(R, T, H, device=dev) * 0.2).requires_grad_()
    beta = torch.rand(R, T, H, device=dev).bfloat16().requires_grad_()
    h0 = (torch.randn(R, H, K, V, device=dev) * 0.3).requires_grad_()
    return q, k, v, g, beta, h0
def old(q, k, v, g, beta, h0, scale, bs):
    return ck.HybridBlockCausalGDAFunction.apply(q, k, v, g, beta, scale, bs, h0, False, 0, False, None, None, 64, None)[0]
H = int(sys.argv[1]) if len(sys.argv) > 1 else 16
R, T, K, V = 64, 32, 128, 128; scale = K ** -0.5
x = make(R, T, H, K, V)
oo = old(*x, scale, T); on = noisy_block_closed_form_v2(*x, scale)
w = torch.randn_like(oo.float())
go = torch.autograd.grad((oo.float() * w).sum(), x); gn = torch.autograd.grad((on.float() * w).sum(), x)
rel = lambda a, b: float((a.float() - b.float()).abs().max() / a.float().abs().max())
om = NoisyBlockClosedForm.apply(*x, scale); gm = torch.autograd.grad((om.float() * w).sum(), x)
print("manual vs autograd closed form | out", f"{rel(on, om):.1e}", "| grads", " ".join(f"{n} {rel(a, b):.1e}" for n, a, b in zip("q k v g beta h0".split(), gn, gm)))
print("manual vs kernel | out", f"{rel(oo, om):.1e}", "| grads", " ".join(f"{n} {rel(a, b):.1e}" for n, a, b in zip("q k v g beta h0".split(), go, gm)))
print("heads", H, "| out rel max diff", f"{rel(oo, on):.2e}", "| grads", " ".join(f"{n} {rel(a, b):.1e}" for n, a, b in zip("q k v g beta h0".split(), go, gn)))
# speed at the training shape: 8 rows x 128 blocks = 1024 block rows per view
x = make(1024, T, H, K, V); w = torch.randn(1024, T, H, V, device=dev)
for name, fn in (("recurrent kernel + chunk backward", lambda: old(*x, scale, T)), ("closed form, manual backward", lambda: NoisyBlockClosedForm.apply(*x, scale)), ("closed form v2", lambda: noisy_block_closed_form_v2(*x, scale))):
    for _ in range(2): torch.autograd.grad((fn().float() * w).sum(), x)
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); m0 = torch.cuda.memory_allocated(); t0 = time.time()
    for _ in range(5): o = fn()
    torch.cuda.synchronize(); t1 = time.time()
    for _ in range(5): torch.autograd.grad((fn().float() * w).sum(), x)
    torch.cuda.synchronize(); t2 = time.time()
    print(f"{name}: forward {(t1 - t0) / 5 * 1e3:.1f} ms, forward+backward {(t2 - t1) / 5 * 1e3:.1f} ms, peak extra memory {(torch.cuda.max_memory_allocated() - m0) / 2**30:.2f} GiB")
