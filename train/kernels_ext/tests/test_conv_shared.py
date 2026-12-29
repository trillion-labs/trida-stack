import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
import torch, os, sys
from train.block_gated_delta_rule.convolution import block_train_conv
from train.kernels_ext.conv_shared import BlockTrainConvSharedFunction
torch.manual_seed(0); dev = "cuda"
for dtype in (torch.float32, torch.bfloat16):
    B, L, D, W, bs, V = 3, 256, 96, 4, 32, 2
    x = torch.randn(B, (1 + V) * L, D, device=dev, dtype=dtype, requires_grad=True)
    w = (torch.randn(D, W, device=dev, dtype=dtype) * 0.5).requires_grad_()
    cu = torch.tensor([0, 96, 256, 320, 608, 768], device=dev)       # block-aligned doc starts over the flat B*L
    def old(xt):
        def pair(p):
            BB, twoL, C = p.shape; Lh = twoL // 2
            flat = torch.cat([p[:, :Lh].reshape(1, BB * Lh, C), p[:, Lh:].reshape(1, BB * Lh, C)], 1)
            o = block_train_conv(flat, w, None, block_size=bs, activation="silu", cu_seqlens=cu, method="fla_batched")
            return torch.cat([o[:, :BB * Lh].reshape(BB, Lh, C), o[:, BB * Lh:].reshape(BB, Lh, C)], 1)
        outs = []
        for vi in range(V):
            o = pair(torch.cat([xt[:, :L], xt[:, (1 + vi) * L:(2 + vi) * L]], 1))
            if vi == 0: outs.append(o[:, :L])
            outs.append(o[:, L:])
        return torch.cat(outs, 1)
    yo = old(x); yn = BlockTrainConvSharedFunction.apply(x, w, None, bs, "silu", cu, V)
    g = torch.randn_like(yo)
    gxo, gwo = torch.autograd.grad((yo * g).sum(), (x, w)); gxn, gwn = torch.autograd.grad((yn * g).sum(), (x, w))
    f = lambda a, b: f"max abs diff {float((a.float() - b.float()).abs().max()):.3e} (scale {float(a.float().abs().max()):.2e})"
    print(dtype, "| y", f(yo, yn), "| dx", f(gxo, gxn), "| dw", f(gwo, gwn), "| bitwise y", bool(torch.equal(yo, yn)), "dx", bool(torch.equal(gxo, gxn)))
