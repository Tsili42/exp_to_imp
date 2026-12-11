"""Next-Latent Prediction (NextLat; Teoh et al., arXiv:2511.05963) for the counter tasks.

Hidden states h_t are the pre-logit activations (output of the final LayerNorm, the input to the tied output head).
A latent dynamics model p_psi predicts h_{t+1} from (h_t, x_{t+1}):
    h_hat_{t+1} = h_t + f_psi(LayerNorm([h_t ; e(x_{t+1})])),  f_psi = 3-layer GELU MLP
(paper App. C, Eq. 9), where e is the transformer's own token embedding. With a d-step rollout on teacher-forced
tokens (paper Alg. 1) the auxiliary losses are
    L_next-h = mean_i SmoothL1(h_hat_{t+i}, sg[h_{t+i}])        over all positions (context included)
    L_KL     = mean_i KL(p(.|sg h_{t+i}) || p_sg(.|h_hat_{t+i}))  only where the token loss is active,
with the output head frozen in L_KL so it trains only psi (and, through h_hat, h_t).
Total loss = CE + lambda_h * L_next-h + lambda_kl * L_KL (Eq. 5). The transformer and inference are unchanged."""
import torch
from torch import nn
from torch.nn import functional as F


class LatentDynamics(nn.Module):
    def __init__(self, width, hidden, layers=3):
        super().__init__()
        self.norm = nn.LayerNorm(2 * width)
        dims = [2 * width] + [hidden] * (layers - 1) + [width]
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))

    def forward(self, h, e):
        z = self.norm(torch.cat((h, e), dim=-1))
        for i, lin in enumerate(self.layers):
            z = lin(z)
            if i < len(self.layers) - 1:
                z = F.gelu(z)
        return h + z


def _f32(t):
    return t.float() if t.dtype in (torch.float16, torch.bfloat16) else t


def nextlat_losses(model, dynamics, x, y, hidden, logits, horizon):
    """Return (L_next-h, L_KL) for token batch x [B,L], targets y [B,L] (-1 = no token loss),
    hidden [B,L,D] = pre-logit states, logits [B,L,V] = model(x)."""
    emb = model.wte(x)
    weight = model.lm_head.weight.detach()  # frozen output head for the KL term
    cur, nxt_tok, target, post, ymask = hidden, emb, hidden.detach(), logits.detach(), y
    l_h = hidden.new_zeros(()); l_kl = hidden.new_zeros(())
    for _ in range(horizon):
        cur = cur[:, :-1]; nxt_tok = nxt_tok[:, 1:]; target = target[:, 1:]; post = post[:, 1:]; ymask = ymask[:, 1:]
        pred = dynamics(cur, nxt_tok)
        l_h = l_h + F.smooth_l1_loss(_f32(pred), _f32(target))
        prior = F.linear(pred, weight)
        m = ymask != -1
        if m.any():
            lp_post = F.log_softmax(_f32(post[m]), -1)
            lp_prior = F.log_softmax(_f32(prior[m]), -1)
            l_kl = l_kl + F.kl_div(lp_prior, lp_post, log_target=True, reduction='batchmean')
        cur = pred
    return l_h / horizon, l_kl / horizon
