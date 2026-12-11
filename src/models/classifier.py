"""Standard encoder plus task-specific linear heads and prediction semantics."""

import timm
import torch
from torch import nn
from torch.nn import functional as F

from ..schema import VOCAB, joint_id
from .registry import ENCODERS


class Classifier(nn.Module):
    def __init__(self, cfg, *, allow_weights=False, restore=False, root=None):
        super().__init__()
        spec = ENCODERS[cfg.model.name]
        pretrained = cfg.model.pretrained and not restore
        if pretrained and not allow_weights:
            raise ValueError("pretrained initialization requires explicit weight authorization")
        kwargs = {}
        if pretrained:
            import json

            from ..schema import confined, file_hash

            directory = confined(root, "outputs/pretrained/" + spec.weights)
            path = confined(directory, "model.safetensors")
            provenance = json.loads(confined(directory, "provenance.json").read_text())
            if (
                provenance["revision"] != cfg.model.weights_revision
                or provenance["sha256"] != cfg.model.weights_sha256
                or provenance["tag"] != spec.weights
                or file_hash(path) != cfg.model.weights_sha256
            ):
                raise ValueError("pretrained artifact identity mismatch")
            kwargs["pretrained_cfg_overlay"] = {"file": str(path), "hf_hub_id": None, "url": None}
        self.encoder = timm.create_model(
            spec.weights, pretrained=pretrained, num_classes=0, **kwargs
        )
        if getattr(self.encoder, "head_hidden_size", self.encoder.num_features) != spec.features:
            raise ValueError("encoder feature width differs from registry")
        self.evidence = None
        if cfg.model.variant != "A0":
            from .seedra import EvidenceReadout

            self.evidence = EvidenceReadout(
                cfg.model, [f["num_chs"] for f in self.encoder.feature_info], spec.features
            )
            return
        attrs = cfg.model.attributes
        self.heads = nn.ModuleDict()
        if cfg.model.mode != "multi_task":
            self.heads["joint"] = nn.Linear(spec.features, 2 ** len(attrs))
        if cfg.model.mode != "joint":
            self.heads.update({a: nn.Linear(spec.features, 2) for a in attrs})

    def forward(self, x, batch=None):
        if self.evidence is not None:
            final, stages = self.encoder.forward_intermediates(x)
            return self.evidence(stages, self.encoder.forward_head(final, pre_logits=True), batch)
        features = self.encoder(x)
        return {name: head(features) for name, head in self.heads.items()}


def class_weights(rows, attrs):
    labels = {a: [VOCAB[a].index(r[a]) for r in rows] for a in attrs}
    labels["joint"] = [joint_id([r[a] for a in attrs], attrs) for r in rows]
    weights = {}
    for k, v in labels.items():
        n = 2 ** len(attrs) if k == "joint" else 2
        counts = torch.bincount(torch.tensor(v), minlength=n)
        if (counts == 0).any():
            raise ValueError("class missing from training weights")
        weights[k] = len(v) / (n * counts.float())
    return weights


def objective(outputs, batch, model, weights=None):
    def loss(k, target):
        # Inverse-frequency multiplier has mean one on the training cohort;
        # sample mean per head permits exact sample-weighted epoch aggregation.
        return F.cross_entropy(
            outputs[k].float(),
            target.to(outputs[k].device),
            weight=weights[k].to(outputs[k].device) if weights else None,
            reduction="none",
        ).mean()

    total = loss("joint", batch["joint"]) if "joint" in outputs else 0
    if model.mode != "joint":
        coeff = model.task_weights or [1] * len(model.attributes)
        aux = sum(
            w * loss(a, batch["attributes"][a]) for w, a in zip(coeff, model.attributes)
        ) / sum(coeff)
        total = total + aux * (model.aux_scale if model.mode == "joint_aux" else 1)
    return total


def probabilities(outputs, attrs):
    probs = {k: v.float().softmax(-1) for k, v in outputs.items()}
    if "joint" in probs:
        joint = probs["joint"]
    else:
        joint = next(iter(probs.values())).new_ones((len(probs[attrs[0]]), 1))
        for a in attrs:
            joint = (joint.unsqueeze(-1) * probs[a].unsqueeze(1)).flatten(1)
    indices = torch.arange(joint.shape[1], device=joint.device)
    bits = {a: (indices >> (len(attrs) - 1 - i)) % 2 for i, a in enumerate(attrs)}
    pred = joint.argmax(1)
    return {
        "joint": joint,
        "prediction": pred,
        "derived": {a: b[pred] for a, b in bits.items()},
        "marginal": {a: joint[:, b == 1].sum(1) for a, b in bits.items()},
        "heads": {a: probs[a] for a in attrs if a in probs},
    }
