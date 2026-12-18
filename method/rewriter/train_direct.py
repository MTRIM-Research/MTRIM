from common import *
import random, math
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file, load_file

SEED = 173
BATCH = 24
LR = 0.00035
RANK = 8


class LowRank(nn.Module):

    def __init__(self, base, r=RANK):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(
            torch.empty(r, base.in_features, device=base.weight.device, dtype=torch.float32)
        )
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(
            torch.zeros(base.out_features, r, device=base.weight.device, dtype=torch.float32)
        )

    def forward(self, x):
        return self.base(x) + 2 * F.linear(F.linear(x, self.A.to(x.dtype)), self.B.to(x.dtype))

    @torch.no_grad()
    def merged(self):
        self.base.weight.add_((2 * (self.B @ self.A)).to(self.base.weight.dtype))
        return self.base


def inject(m):
    for layer in m.model.layers:
        for name in ("q_proj", "v_proj", "k_proj", "o_proj"):
            block = layer.self_attn
            setattr(block, name, LowRank(getattr(block, name)))
    return {k: v for (k, v) in m.named_parameters() if v.requires_grad}


def do_loss(model, encoded, ids, pad):
    seq = [encoded[i] for i in ids]
    n = max((len(a) + len(b) for (a, b) in seq))
    X = torch.full((len(ids), n), pad, dtype=torch.long)
    mask = torch.zeros_like(X)
    Y = torch.full_like(X, -100)
    for j, (a, b) in enumerate(seq):
        X[j, : len(a) + len(b)] = torch.tensor(a + b)
        mask[j, : len(a) + len(b)] = 1
        Y[j, len(a) - 1 : len(a) + len(b) - 1] = torch.tensor(b)
    out = model.model(
        input_ids=X.cuda(), attention_mask=mask.cuda(), use_cache=False
    ).last_hidden_state
    y = Y.cuda()
    pred = model.lm_head(out[y != -100]).float()
    return F.cross_entropy(pred, y[y != -100])


def schedule(i, n):
    warm = 12
    return (
        LR
        * min(1.0, i / warm)
        * (0.15 + 0.85 * (1 + math.cos(math.pi * max(i - warm, 0) / max(n - warm, 1))) / 2)
    )
