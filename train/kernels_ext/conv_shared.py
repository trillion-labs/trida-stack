# Shared-clean block-train ShortConv for the layout [x0 ; xt_1 ; ... ; xt_V] (packed rows).
# Same arithmetic as V calls of BlockTrainConvFunction on [x0 ; xt_v] pairs, but the clean stream is convolved
# once and all noisy views go through one batched kernel call, without building the per-view [x0 ; xt_v] copies.
import torch

from train.block_gated_delta_rule.convolution_ops import causal_conv1d_bwd as _bwd, causal_conv1d_fwd as _fwd


def _tail_positions(num_blocks, block_size, W, device):
    block_starts = torch.arange(1, num_blocks, device=device) * block_size
    offsets = torch.arange(-(W - 1), 0, device=device)
    positions = block_starts.unsqueeze(1) + offsets.unsqueeze(0)
    return positions.clamp(min=0), positions >= 0


class BlockTrainConvSharedFunction(torch.autograd.Function):
    """x: [B, (1+V)*L, D], rows packed (cu_seqlens over the flat [B*L] clean stream), L % block_size == 0,
    block_size >= W. Returns [B, (1+V)*L, D]."""

    @staticmethod
    def forward(ctx, x, weight, bias, block_size, activation, cu_seqlens, V):
        B, T, D = x.shape
        W = weight.shape[1]
        L = T // (1 + V)
        NB = B * L // block_size                                   # blocks of the flat clean stream
        nb = L // block_size
        x_clean = x[:, :L].reshape(1, B * L, D)
        y_clean, _ = _fwd(x=x_clean, weight=weight, bias=bias, residual=None, initial_state=None,
                          output_final_state=False, activation=activation, cu_seqlens=cu_seqlens)
        init = x.new_zeros(NB, D, W)
        if W > 1 and NB > 1:
            positions, valid = _tail_positions(NB, block_size, W, x.device)
            tails = x_clean[:, positions, :] * valid.unsqueeze(0).unsqueeze(-1)
            init.view(1, NB, D, W)[:, 1:, :, 1:] = tails.permute(0, 1, 3, 2)
        if cu_seqlens is not None:
            init[(cu_seqlens[:-1] // block_size).long()] = 0.0
        # noisy rows ordered (b, v, block): the slice x[:, L:] reshapes to that order directly
        init_all = init.view(B, 1, nb, D, W).expand(B, V, nb, D, W).reshape(B * V * nb, D, W)
        x_noisy = x[:, L:].reshape(B * V * nb, block_size, D)
        y_noisy, _ = _fwd(x=x_noisy, weight=weight, bias=bias, residual=None, initial_state=init_all,
                          output_final_state=False, activation=activation)
        y = torch.cat([y_clean.reshape(B, L, D), y_noisy.reshape(B, V * L, D)], dim=1)
        ctx.save_for_backward(x, weight, bias, init_all)
        ctx.args = (block_size, activation, cu_seqlens, V)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, weight, bias, init_all = ctx.saved_tensors
        block_size, activation, cu_seqlens, V = ctx.args
        B, T, D = x.shape
        W = weight.shape[1]
        L = T // (1 + V)
        NB = B * L // block_size
        nb = L // block_size
        x_clean = x[:, :L].reshape(1, B * L, D)
        x_noisy = x[:, L:].reshape(B * V * nb, block_size, D)
        dy_clean = dy[:, :L].reshape(1, B * L, D).contiguous()
        dy_noisy = dy[:, L:].reshape(B * V * nb, block_size, D).contiguous()
        dx_noisy, dw_n, db_n, _, dh0 = _bwd(x=x_noisy, dy=dy_noisy, dht=None, weight=weight, bias=bias,
                                            residual=None, initial_state=init_all, activation=activation)
        dx_clean, dw_c, db_c, _, _ = _bwd(x=x_clean, dy=dy_clean, dht=None, weight=weight, bias=bias,
                                          residual=None, initial_state=None, activation=activation,
                                          cu_seqlens=cu_seqlens)
        if dh0 is not None and W > 1 and NB > 1:
            dh0 = dh0.view(B, V, nb, D, W).sum(dim=1).reshape(1, NB, D, W)      # every view read the same clean tails
            if cu_seqlens is not None:
                dh0[:, (cu_seqlens[:-1] // block_size).long()] = 0.0
            vals = dh0[:, 1:, :, 1:].permute(0, 1, 3, 2).to(dx_clean.dtype)
            positions, valid = _tail_positions(NB, block_size, W, x.device)
            vals = vals * valid.unsqueeze(0).unsqueeze(-1)
            idx = positions.reshape(-1).unsqueeze(0).unsqueeze(-1).expand(1, -1, D)
            dx_clean.scatter_add_(1, idx, vals.reshape(1, -1, D))
        dx = torch.cat([dx_clean.reshape(B, L, D), dx_noisy.reshape(B, V * L, D)], dim=1)
        dw = dw_c + dw_n if dw_c is not None else dw_n
        db = (db_c + db_n) if db_c is not None and bias is not None else None
        return dx, dw, db, None, None, None, None
