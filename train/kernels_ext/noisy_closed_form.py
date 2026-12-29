# Closed form of the bidirectional-within-block noisy pass (causal_mode 0, one block per row, no final state).
# The recurrent kernel walks the [K, V] state through the block and then reads every output from the end state:
#   S_t = e^{g_t} S_{t-1} + k_t d_t^T,   d_t = beta_t (v_t - (e^{g_t} S_{t-1})^T k_t),   o_t = scale * S_T^T q_t
# Unrolled with G_t = sum_{s<=t} g_s and the strictly lower triangular L[t,s] = beta_t e^{G_t-G_s} (k_t . k_s):
#   D = U - W S_0,  U = (I+L)^{-1} (beta V),  W = (I+L)^{-1} (beta e^{G} K)
#   O = scale * [ (e^{G_T} Q - M W) S_0 + M U ],  M[t,s] = e^{G_T-G_s} (q_t . k_s)
# so the state is never updated: one [T,K]x[K,V] product with S_0 per block and head, the rest is T x T work.
import torch


def noisy_block_closed_form(q, k, v, g, beta, h0, scale):
    """q,k [R,T,H,K]; v [R,T,H,V]; g,beta [R,T,H]; h0 [R,H,K,V] (fp32). Returns o [R,T,H,V] in q.dtype."""
    dt = q.dtype
    qf, kf, vf = (x.transpose(1, 2).float() for x in (q, k, v))            # [R,H,T,*]
    G = g.float().transpose(1, 2).cumsum(-1)                                # [R,H,T]
    bf = beta.float().transpose(1, 2)
    T = qf.shape[2]
    decay = torch.exp(G.unsqueeze(-1) - G.unsqueeze(-2))                    # [R,H,T,T], entry [t,s] = e^{G_t-G_s}
    Lm = (kf @ kf.transpose(-1, -2)) * decay * bf.unsqueeze(-1)
    I = torch.eye(T, device=q.device, dtype=torch.float32)
    A = torch.linalg.solve_triangular(I + Lm.tril(-1), I.expand_as(Lm), upper=False)   # (I+L)^{-1}
    U = A @ (vf * bf.unsqueeze(-1))                                         # [R,H,T,V]
    W = A @ (kf * (bf * torch.exp(G)).unsqueeze(-1))                        # [R,H,T,K]
    GT = G[..., -1:]                                                        # [R,H,1]
    M = (qf @ kf.transpose(-1, -2)) * torch.exp(GT.unsqueeze(-1) - G.unsqueeze(-2))    # [R,H,T,T]
    P = torch.exp(GT).unsqueeze(-1) * qf - M @ W                            # [R,H,T,K]
    o = (P @ h0.float() + M @ U) * scale
    return o.transpose(1, 2).to(dt)


def noisy_block_closed_form_v2(q, k, v, g, beta, h0, scale):
    """Same result as noisy_block_closed_form with one stacked product against the state:
    D = (I+L)^{-1} (beta V - Kb S0),  O = scale * (e^{G_T} Q S0 + M D)."""
    dt = q.dtype
    qf, kf, vf = (x.transpose(1, 2).float() for x in (q, k, v))            # [R,H,T,*]
    G = g.float().transpose(1, 2).cumsum(-1)
    bf = beta.float().transpose(1, 2)
    T = qf.shape[2]
    eG = torch.exp(G)
    GT = G[..., -1:]
    kb = kf * (bf * eG).unsqueeze(-1)
    qk = torch.cat([qf * torch.exp(GT).unsqueeze(-1), kb], dim=2) @ h0.float()       # [R,H,2T,V]
    kk = torch.cat([kf, qf], dim=2) @ kf.transpose(-1, -2)                  # [R,H,2T,T]: K K^T and Q K^T
    Lm = (kk[:, :, :T] * (eG.unsqueeze(-1) / eG.unsqueeze(-2)) * bf.unsqueeze(-1)).tril(-1)
    M = kk[:, :, T:] * (torch.exp(GT) / eG).unsqueeze(-2)
    r0 = vf * bf.unsqueeze(-1) - qk[:, :, T:]
    I = torch.eye(T, device=q.device, dtype=torch.float32)
    D = torch.linalg.solve_triangular(I + Lm, r0, upper=False)
    o = (qk[:, :, :T] + M @ D) * scale
    return o.transpose(1, 2).to(dt)


class NoisyBlockClosedForm(torch.autograd.Function):
    """noisy_block_closed_form_v2 with a hand-written backward (two stacked products against the state)."""

    @staticmethod
    def _prep(q, k, v, g, beta):
        qf, kf, vf = (x.transpose(1, 2).float() for x in (q, k, v))
        G = g.float().transpose(1, 2).cumsum(-1)
        bf = beta.float().transpose(1, 2)
        eG = torch.exp(G)
        return qf, kf, vf, bf, eG, eG[..., -1:]

    @staticmethod
    def forward(ctx, q, k, v, g, beta, h0, scale):
        qf, kf, vf, bf, eG, eGT = NoisyBlockClosedForm._prep(q, k, v, g, beta)
        T = qf.shape[2]
        kb = kf * (bf * eG).unsqueeze(-1)
        QK = torch.cat([qf * eGT.unsqueeze(-1), kb], dim=2) @ h0
        kk = torch.cat([kf, qf], dim=2) @ kf.transpose(-1, -2)
        Lm = (kk[:, :, :T] * (eG.unsqueeze(-1) / eG.unsqueeze(-2)) * bf.unsqueeze(-1)).tril_(-1)
        Lm.diagonal(dim1=-2, dim2=-1).fill_(1.0)                      # I + L
        M = kk[:, :, T:] * (eGT / eG).unsqueeze(-2)
        D = torch.linalg.solve_triangular(Lm, vf * bf.unsqueeze(-1) - QK[:, :, T:], upper=False)
        o = torch.baddbmm(QK[:, :, :T].flatten(0, 1), M.flatten(0, 1), D.flatten(0, 1)).view_as(D) * scale
        ctx.save_for_backward(q, k, v, g, beta, h0, Lm, M, D)
        ctx.scale = scale
        return o.transpose(1, 2).to(q.dtype)

    @staticmethod
    def backward(ctx, do):
        q, k, v, g, beta, h0, Lm, M, D = ctx.saved_tensors
        qf, kf, vf, bf, eG, eGT = NoisyBlockClosedForm._prep(q, k, v, g, beta)
        T = qf.shape[2]
        dO = do.transpose(1, 2).float() * ctx.scale
        dR0 = torch.linalg.solve_triangular(Lm.transpose(-1, -2), M.transpose(-1, -2) @ dO, upper=True)
        Dt = D.transpose(-1, -2)
        dM = dO @ Dt
        dLs = (dR0 @ Dt).tril_(-1).neg_()
        big = torch.cat([dO, dR0], dim=2)
        X = big @ h0.transpose(-1, -2)                                   # [R,H,2T,K]
        qs = qf * eGT.unsqueeze(-1)
        kb = kf * (bf * eG).unsqueeze(-1)
        dh0 = torch.cat([qs, -kb], dim=2).transpose(-1, -2) @ big
        dqs, dkb = X[:, :, :T], -X[:, :, T:]
        dQKt = dM * (eGT / eG).unsqueeze(-2)
        dec = eG.unsqueeze(-1) / eG.unsqueeze(-2)
        Z = dLs * dec * bf.unsqueeze(-1)
        dq = dqs * eGT.unsqueeze(-1) + dQKt @ kf
        dk = dQKt.transpose(-1, -2) @ qf + (Z + Z.transpose(-1, -2)) @ kf + dkb * (bf * eG).unsqueeze(-1)
        dv = dR0 * bf.unsqueeze(-1)
        KK = kf @ kf.transpose(-1, -2)
        dbeta = (dR0 * vf).sum(-1) + (dkb * kf).sum(-1) * eG + (dLs * dec * KK).sum(-1)
        Y = dLs * (Lm.tril(-1))
        dMM = dM * M
        dG = (dkb * kb).sum(-1) + Y.sum(-1) - Y.sum(-2) - dMM.sum(-2)
        dG[..., -1] += (dqs * qs).sum((-1, -2)) + dMM.sum((-1, -2))
        dg = dG.flip(-1).cumsum(-1).flip(-1)
        tr = lambda x, ref: x.transpose(1, 2).to(ref.dtype)
        return tr(dq, q), tr(dk, k), tr(dv, v), tr(dg, g), tr(dbeta, beta), dh0.to(h0.dtype), None
