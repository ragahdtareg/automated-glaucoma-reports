import torch
import torch.nn as nn
import torch.nn.functional as F


class ManualLayerNorm(nn.LayerNorm):

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        var = (x - mu).pow(2).mean(-1, keepdim=True)
        return (x - mu) * torch.rsqrt(var + self.eps) * self.weight + self.bias


def feed_forward(dim, mult=4):
    return nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim * mult, bias=False), nn.GELU(),
                         nn.Linear(dim * mult, dim, bias=False))


class PerceiverAttention(nn.Module):
    def __init__(self, dim, dim_head=64, heads=8):
        super().__init__()
        self.heads, self.scale = heads, dim_head ** -0.5
        inner = dim_head * heads
        self.norm_media, self.norm_latents = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.to_q = nn.Linear(dim, inner, bias=False)
        self.to_kv = nn.Linear(dim, inner * 2, bias=False)
        self.to_out = nn.Linear(inner, dim, bias=False)

    def forward(self, x, latents):
        x, latents = self.norm_media(x), self.norm_latents(latents)
        q = self.to_q(latents)
        k, v = self.to_kv(torch.cat((x, latents), dim=1)).chunk(2, dim=-1)
        q, k, v = (t.unflatten(-1, (self.heads, -1)).transpose(1, 2) for t in (q, k, v))
        out = F.scaled_dot_product_attention(q, k, v, scale=self.scale)
        return self.to_out(out.transpose(1, 2).flatten(2))


class PerceiverResampler(nn.Module):
    def __init__(self, dim=1024, depth=2, num_latents=32, n_media_tokens=448, dim_head=64, heads=8, ff_mult=4):
        super().__init__()
        self.latents = nn.Parameter(torch.randn(num_latents, dim))
        self.pos = nn.Parameter(torch.zeros(n_media_tokens, dim))
        self.layers = nn.ModuleList([nn.ModuleList([PerceiverAttention(dim, dim_head, heads), feed_forward(dim, ff_mult)])
                                     for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        x = x + self.pos
        lat = self.latents.unsqueeze(0).expand(x.shape[0], -1, -1)
        for attn, ff in self.layers:
            lat = attn(x, lat) + lat
            lat = ff(lat) + lat
        return self.norm(lat)


class OneTokenProjector(nn.Module):

    def __init__(self, dim=1024):
        super().__init__()
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        return self.proj(x.mean(1, keepdim=True))


class GatedCrossAttentionBlock(nn.Module):
    def __init__(self, dim, dim_visual, dim_head=64, heads=8, ff_mult=4, use_ff=True, manual_ln=False):
        super().__init__()
        self.heads, self.scale = heads, dim_head ** -0.5
        inner = dim_head * heads
        self.norm = ManualLayerNorm(dim) if manual_ln else nn.LayerNorm(dim)
        self.to_q = nn.Linear(dim, inner, bias=False)
        self.to_kv = nn.Linear(dim_visual, inner * 2, bias=False)
        self.to_out = nn.Linear(inner, dim, bias=False)
        self.attn_gate = nn.Parameter(torch.tensor([0.0]))
        self.ff = feed_forward(dim, ff_mult) if use_ff else None
        self.ff_gate = nn.Parameter(torch.tensor([0.0])) if use_ff else None

    def attn(self, x, media):
        q = self.to_q(self.norm(x))
        k, v = self.to_kv(media).chunk(2, dim=-1)
        q, k, v = (t.unflatten(-1, (self.heads, -1)).transpose(1, 2) for t in (q, k, v))
        out = F.scaled_dot_product_attention(q, k, v, scale=self.scale)
        return self.to_out(out.transpose(1, 2).flatten(2))

    def forward(self, x, media):
        x = self.attn(x, media) * self.attn_gate.tanh() + x
        return x if self.ff is None else self.ff(x) * self.ff_gate.tanh() + x


class FlamingoLayer(nn.Module):
    """Gated cross-attention, then the frozen decoder layer (OpenFlamingo order)."""

    def __init__(self, xattn, decoder_layer):
        super().__init__()
        self.xattn, self.decoder_layer = xattn, decoder_layer
        self.media = None

    def forward(self, hidden_states, *args, **kwargs):
        if self.media is not None:
            h = self.xattn(hidden_states.float(), self.media)
            hidden_states = h.to(hidden_states.dtype)
        return self.decoder_layer(hidden_states, *args, **kwargs)


class Flamingo(nn.Module):
    def __init__(self, lm, dim_visual=1024, every_n=6, use_ff=True, manual_ln=False, visual="resampler", **resampler_kw):
        super().__init__()
        self.lm = lm
        for p in lm.parameters():
            p.requires_grad_(False)
        dim = lm.config.hidden_size
        self.resampler = PerceiverResampler(dim_visual, **resampler_kw) if visual == "resampler" else OneTokenProjector(dim_visual)
        layers = lm.model.layers
        self.xlayers = []
        for i in range(len(layers)):
            if (i + 1) % every_n == 0:
                layers[i] = FlamingoLayer(GatedCrossAttentionBlock(dim, dim_visual, use_ff=use_ff, manual_ln=manual_ln), layers[i])
                self.xlayers.append((i, layers[i]))
        self.xattn = nn.ModuleList([l.xattn for _, l in self.xlayers])

    def trainable(self):
        return list(self.resampler.parameters()) + list(self.xattn.parameters())

    def set_media(self, feats):
        media = None if feats is None else self.resampler(feats)
        for _, l in self.xlayers:
            l.media = media

    def gates(self):
        return {i: (round(float(l.xattn.attn_gate.tanh()), 4),
                    None if l.xattn.ff_gate is None else round(float(l.xattn.ff_gate.tanh()), 4)) for i, l in self.xlayers}
