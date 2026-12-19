import hashlib
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "prototype"))
PROTO = os.path.join(ROOT, "method_b_small", "model.py")
PROTO_SHA = None
with open(PROTO, "rb") as _fh:
    PROTO_SHA = hashlib.sha256(_fh.read()).hexdigest()
sys.path.insert(0, os.path.dirname(PROTO))
import model as MB

N_MEDIA, DIM_VISUAL = 448, 1024
CONDITIONS = ("note_only", "real_image", "shuffled_image", "image_only")


class XAttnLM(torch.nn.Module):
    def __init__(self, lm, every_n=6, num_latents=32, depth=2):
        super().__init__()
        self.core = MB.Flamingo(lm, dim_visual=DIM_VISUAL, every_n=every_n, use_ff=False, manual_ln=True, visual="resampler",
                                depth=depth, num_latents=num_latents, n_media_tokens=N_MEDIA)
        self.lm = lm

    def trainable(self):
        return self.core.trainable()

    def n_trainable(self):
        return sum(p.numel() for p in self.trainable())

    def gate_values(self):
        return {i: float(l.xattn.attn_gate.tanh()) for i, l in self.core.xlayers}

    def forward(self, input_ids, feats, attention_mask=None, labels=None):
        self.core.set_media(feats)
        try:
            return self.lm(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        finally:
            self.core.set_media(None)

    def state(self):
        return {k: v.detach().cpu().clone() for k, v in self.core.state_dict().items() if not k.startswith("lm.")}

    def save(self, path, meta=None):
        torch.save(dict(trainable=self.state(), meta=dict(meta or {}, prototype_sha256=PROTO_SHA)), path)

    def load(self, path):
        ck = torch.load(path, map_location="cpu", weights_only=True)
        missing, unexpected = self.core.load_state_dict(ck["trainable"], strict=False)
        if unexpected or any(not k.startswith("lm.") for k in missing):
            raise ValueError("checkpoint does not match the trainable modules")
        return ck["meta"]


def derangement(n, seed):
    """Sattolo's algorithm: a uniformly random cyclic permutation, so perm[i] != i for every i (n >= 2)."""
    if n < 2:
        raise ValueError("a derangement needs at least two cases")
    rng = np.random.default_rng(seed)
    p = np.arange(n)
    for i in range(n - 1, 0, -1):
        j = int(rng.integers(0, i))
        p[i], p[j] = p[j], p[i]
    return p


def media(condition, idx, features, perm=None):
    """Feature batch for a condition. idx: case indices into features (n x 448 x 1024); perm: the frozen derangement."""
    if condition not in CONDITIONS:
        raise ValueError("unknown condition")
    if condition == "note_only":
        return torch.zeros((len(idx), N_MEDIA, DIM_VISUAL), dtype=torch.float32)
    src = idx if condition in ("real_image", "image_only") else [int(perm[i]) for i in idx]
    return torch.as_tensor(np.stack([features[i] for i in src]), dtype=torch.float32)


def mean_abs_gate(log):
    """log: list of gate_values() dicts -> {layer: mean |tanh(gate)| over the logged steps}."""
    return {k: float(np.mean([abs(g[k]) for g in log])) for k in log[0]}


def new_layer_params(hidden, n_layers, every_n=6, num_latents=32, depth=2):
    """Trainable parameter count for a given LM width and depth, without loading any LM weights."""
    class _Cfg:
        hidden_size = hidden

    class _Inner(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([torch.nn.Identity() for _ in range(n_layers)])

    class _LM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config, self.model = _Cfg(), _Inner()
    f = MB.Flamingo(_LM(), dim_visual=DIM_VISUAL, every_n=every_n, use_ff=False, manual_ln=True, depth=depth, num_latents=num_latents,
                    n_media_tokens=N_MEDIA)
    return dict(total=sum(p.numel() for p in f.trainable()), resampler=sum(p.numel() for p in f.resampler.parameters()),
                cross_attention=sum(p.numel() for p in f.xattn.parameters()), blocks=len(f.xlayers), layers=[i for i, _ in f.xlayers])
