"""SEEDRA evidence construction and matched attribute readouts."""

import torch
from torch import nn
from torch.nn import functional as F


def moments(x, w):
    x, w = x.float(), w.float()
    mass = w.sum((-1, -2))
    denominator = torch.where(mass > 0, mass, 1)
    mean = (x * w).sum((-1, -2)) / denominator
    variance = ((x - mean[..., None, None]).square() * w).sum((-1, -2)) / denominator
    return torch.cat([mean, (variance.clamp_min(0) + 1e-6).sqrt()], 1) * (mass > 0), mass[:, 0] > 0


def local_deviation(x, w, global_reference=False):
    x, w = x.float(), w.float()
    if global_reference:
        mass = w.sum((-1, -2), keepdim=True)
        total = (x * w).sum((-1, -2), keepdim=True)
    else:

        def neighbors(v):
            return F.avg_pool2d(v, 5, stride=1, padding=2, divisor_override=1) - v

        mass = neighbors(w)
        total = neighbors(x * w)
    valid = w * (mass >= 1)
    return x - total / mass.clamp_min(1), valid


def tail_mean(x, w, tau, mean_only=False):
    x, w = x.float().flatten(2), w.float().flatten(2)
    mass = w.sum(-1)
    valid = mass > 0
    if mean_only:
        result = (x * w).sum(-1) / torch.where(valid, mass, 1)
    else:
        # Give empty rows a finite dummy reduction; their outputs/gradients are then zero.
        safe = torch.where(valid[..., None], w, 1.0)
        weighted = tau * x + safe.clamp_min(torch.finfo(x.dtype).tiny).log()
        result = (
            weighted.masked_fill(safe == 0, -torch.inf).logsumexp(-1) - safe.sum(-1).log()
        ) / tau
    return torch.where(valid, result, 0.0), valid[:, 0]


class EvidenceReadout(nn.Module):
    def __init__(self, config, channels, native):
        super().__init__()
        self.config = config
        self.attrs = config.attributes
        self.variant = config.variant
        d = config.width
        self.global_proj = nn.Sequential(nn.Linear(native, d), nn.LayerNorm(d))
        self.streams = set(
            {
                "A1": "",
                "A2": "D",
                "A3": "M",
                "A4": "P",
                "A5": "DMP",
                "A6": "DMP",
                "projected": "",
                "stage_queries": "",
                "stage_all": "DMP",
                "spatial_queries": "",
                "simam": "",
            }[self.variant]
        ) - set(config.remove)
        self.staged = self.variant in ("A1", "A2", "A3", "A4", "stage_queries", "stage_all")
        self.all_tokens = self.variant in ("A5", "A6")
        use = set(range(4)) if self.staged else set()
        if self.all_tokens or self.variant in ("spatial_queries", "simam"):
            use.add(3)
        if "D" in self.streams:
            use.update((0, 1))
        if "M" in self.streams:
            use.update((1, 2))
        self.proj = nn.ModuleDict({str(i): nn.Conv2d(channels[i], d, 1) for i in sorted(use)})
        self.norm = nn.ModuleDict({k: nn.LayerNorm(d) for k in self.proj})
        self.regional = nn.ModuleDict(
            {str(i): nn.Linear(2 * d, d) for i in (1, 2)} if "M" in self.streams else {}
        )
        if self.all_tokens:
            self.deep = nn.Linear(2 * d, d)
        if "P" in self.streams:
            self.color = nn.ModuleDict(
                {
                    k: nn.Sequential(nn.Linear(n, d), nn.LayerNorm(d))
                    for k, n in [("absolute", 8), ("relative", 4)]
                    if config.photometry in (k, "both")
                }
            )
        self.ids = []
        if self.variant in ("spatial_queries", "simam"):
            self.ids.append("deep_map")
        if self.staged:
            self.ids += ["stage" + str(s) for s in range(4)]
        if "D" in self.streams:
            self.ids += ["d1+", "d1-", "d2+", "d2-"]
        if "M" in self.streams:
            self.ids += ["m2b", "m2i", "m3b", "m3i"]
        if self.all_tokens:
            self.ids += ["native", "deep"]
        if "P" in self.streams:
            self.ids += list(self.color)
        if self.ids:
            self.token_id = nn.Parameter(torch.randn(len(self.ids), d) * 0.02)
        if self.variant in ("A6", "stage_queries", "spatial_queries"):
            self.queries = nn.Parameter(torch.randn(len(self.attrs), d) * 0.02)
            self.attn = nn.MultiheadAttention(d, 4, batch_first=True)
            self.out_norm = nn.LayerNorm(d)
        elif self.ids:
            # Two-layer concatenation projection approximately matches four d x d attention matrices.
            hidden = max(1, round(4 * d / (len(self.ids) + 1)))
            self.concat = nn.Sequential(
                nn.Linear(len(self.ids) * d, hidden),
                nn.GELU(),
                nn.Linear(hidden, d),
                nn.LayerNorm(d),
            )
        self.heads = nn.ModuleDict(
            {
                a: nn.Sequential(
                    nn.Linear(2 * d if self.ids else d, d),
                    nn.GELU(),
                    nn.Dropout(config.dropout),
                    nn.Linear(d, 2),
                )
                for a in self.attrs
            }
        )

    def tokens(self, stages, g, batch):
        evidence = []
        flags = []

        def add(value, valid):
            evidence.append(value)
            flags.append(valid)

        always = torch.ones(len(g), dtype=torch.bool, device=g.device)
        maps = {
            int(k): self.norm[k](op(stages[int(k)]).permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
            for k, op in self.proj.items()
        }

        def occupancy(name, i):
            weight = F.interpolate(
                batch[name].to(g.device, dtype=torch.float32), size=maps[i].shape[-2:], mode="area"
            )
            return (
                weight
                if name == "content"
                else torch.where(batch["mask_valid"].to(g.device)[:, None, None, None], weight, 0.0)
            )

        if self.variant == "spatial_queries":
            spatial = maps[3].flatten(2).transpose(1, 2)
            return spatial, always[:, None].expand(-1, spatial.shape[1])
        if self.variant == "simam":
            x = maps[3].float()
            squared = (x - x.mean((-2, -1), keepdim=True)).square()
            variance = squared.sum((-2, -1), keepdim=True) / max(1, x.shape[-2] * x.shape[-1] - 1)
            weight = torch.sigmoid(squared / (4 * (variance + 1e-4)) + 0.5)
            add((x * weight).mean((-2, -1)), always)
        if self.staged:
            for i in range(4):
                add(maps[i].mean((-1, -2)), always)
        if "D" in self.streams:
            for i in (0, 1):
                w = occupancy("support", i)
                residual, valid = local_deviation(maps[i], w, self.config.reference == "global")
                for sign in (1, -1):
                    x = residual.abs() if self.config.tail == "magnitude" else sign * residual
                    add(*tail_mean(x, valid, self.config.tau, self.config.tail == "mean"))
        if "M" in self.streams:
            for i in (1, 2):
                for band in ("boundary", "interior"):
                    stats, valid = moments(
                        maps[i], occupancy(band if self.config.regions == "bands" else "support", i)
                    )
                    add(self.regional[str(i)](stats), valid)
        if self.all_tokens:
            add(g, always)
            w = torch.where(
                batch["mask_valid"].to(g.device)[:, None, None, None],
                occupancy("support", 3),
                occupancy("content", 3),
            )
            stats, valid = moments(maps[3], w)
            add(self.deep(stats), valid)
        if "P" in self.streams:
            for i, (kind, key) in enumerate([("absolute", "color_abs"), ("relative", "color_rel")]):
                if kind in self.color:
                    valid = (batch["color_valid"][:, i] & batch["mask_valid"]).to(g.device)
                    x = torch.where(valid[:, None], batch[key].to(g.device), 0)
                    add(self.color[kind](x), valid)
        return torch.stack(evidence, 1), torch.stack(flags, 1)

    def aggregate(self, g, values, valid):
        tokens = torch.where(valid[..., None], values + self.token_id, 0.0)
        if self.variant in ("A6", "stage_queries", "spatial_queries"):
            with torch.autocast(g.device.type, enabled=False):
                q = self.queries.expand(len(g), -1, -1).float()
                read, _ = self.attn(
                    q, tokens.float(), tokens.float(), key_padding_mask=~valid, need_weights=False
                )
                z = self.out_norm(q + read)
        else:
            z = self.concat(tokens.flatten(1))[:, None].expand(-1, len(self.attrs), -1)
        return {a: self.heads[a](torch.cat((g, z[:, i]), -1)) for i, a in enumerate(self.attrs)}

    def forward(self, stages, native, batch):
        g = self.global_proj(native)
        if not self.ids:
            return {a: head(g) for a, head in self.heads.items()}
        values, valid = self.tokens(stages, g, batch)
        return self.aggregate(g, values, valid)
