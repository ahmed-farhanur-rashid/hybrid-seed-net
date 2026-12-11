"""Layered, validated experiment configuration."""

import argparse
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt, model_validator

from .models.registry import ENCODERS
from .schema import ATTRS, confined

Token = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]*$")]
Probability = Annotated[float, Field(ge=0, le=1)]


class Options(BaseModel):
    model_config = ConfigDict(
        strict=True, extra="forbid", validate_default=True, allow_inf_nan=False
    )


class Data(Options):
    raw: Literal["data", "data/raw"] = "data"
    version: Token = "primary_v1"
    split_version: Token = "development_v1"
    view: Literal[
        "rgb",
        "grayscale",
        "foreground",
        "background",
        "crop",
        "uncropped",
        "cropped",
        "segmented",
    ] = "rgb"
    cache_version: Token = "native_v1"
    background_descriptors: bool = False
    translation: Annotated[float, Field(ge=0, le=0.15)] = 0
    scale: Annotated[float, Field(ge=0, le=0.2)] = 0
    size: Annotated[int, Field(ge=32, le=1024)] = 224
    flip_h: Probability = 0.5
    flip_v: Probability = 0.5
    rotation: Annotated[float, Field(ge=0, le=45)] = 15


class Protocol(Options):
    kind: Literal["stratified", "grouped", "cross_wave", "frozen"] = "stratified"
    holdout_wave: str | None = None
    val: PositiveFloat = 0.15
    test: PositiveFloat | None = None
    seed: Annotated[int, Field(ge=0, le=2**32 - 1)] = 42

    @model_validator(mode="after")
    def feasible(self):
        if self.kind == "cross_wave":
            if self.test is not None:
                raise ValueError("cross-wave holdout determines its own size; set split.test=null")
        elif self.test is None:
            self.test = 0.15
        if self.val + (self.test or 0) >= 1 or bool(self.holdout_wave) != (
            self.kind == "cross_wave"
        ):
            raise ValueError("invalid partition fractions or holdout wave")
        return self


class Model(Options):
    name: Token = "resnet18"
    pretrained: bool = False
    variant: Literal[
        "A0",
        "projected",
        "A1",
        "A2",
        "A3",
        "A4",
        "A5",
        "A6",
        "stage_queries",
        "stage_all",
        "spatial_queries",
        "simam",
    ] = "A0"
    width: Annotated[int, Field(ge=4, multiple_of=4)] = 192
    tau: Annotated[float, Field(ge=0.5, le=16)] = 4
    dropout: Probability = 0.1
    remove: list[Literal["D", "M", "P"]] = Field(default_factory=list)
    reference: Literal["local", "global"] = "local"
    tail: Literal["lse", "mean", "magnitude"] = "lse"
    regions: Literal["bands", "foreground"] = "bands"
    photometry: Literal["both", "absolute", "relative"] = "both"
    weights_sha256: str | None = Field(None, pattern=r"^[0-9a-f]{64}$")
    weights_revision: str | None = Field(None, pattern=r"^[0-9a-f]{40}$")
    mode: Literal["joint", "multi_task", "joint_aux"] = "joint"
    attributes: list[str] = list(ATTRS)
    task_weights: list[PositiveFloat] | None = None
    aux_scale: PositiveFloat = 1

    @model_validator(mode="after")
    def tasks(self):
        if not self.attributes or [a for a in ATTRS if a in self.attributes] != self.attributes:
            raise ValueError("attributes must be a nonempty canonical ordered subset")
        if self.task_weights is not None and (
            len(self.task_weights) != len(self.attributes) or self.mode == "joint"
        ):
            raise ValueError("task weights require one value per active binary head")
        if self.mode != "joint_aux" and self.aux_scale != 1:
            raise ValueError("aux_scale requires joint_aux")
        return self


class Training(Options):
    train_fraction: Annotated[float, Field(gt=0, le=1)] = 1
    seed: Annotated[int, Field(ge=0, le=2**32 - 1)] = 42
    epochs: PositiveInt = 1
    batch: Annotated[int, Field(ge=2)] = 8
    workers: Annotated[int, Field(ge=0)] = 0
    lr: PositiveFloat = 0.001
    weight_decay: Annotated[float, Field(ge=0)] = 0.01
    schedule: Literal["constant", "cosine"] = "constant"
    backbone_lr: PositiveFloat | None = None
    accumulation: PositiveInt = 1
    warmup: Annotated[float, Field(ge=0, lt=1)] = 0
    clip: PositiveFloat = 1.0
    patience: PositiveInt = 5
    device: Literal["cpu", "cuda"] = "cpu"
    precision: Literal["fp32", "bf16"] = "fp32"
    deterministic: bool = True
    class_weights: bool = False
    balanced_sampler: bool = False

    @model_validator(mode="after")
    def compatible(self):
        if self.device == "cpu" and self.precision != "fp32":
            raise ValueError("CPU requires fp32")
        if self.class_weights and self.balanced_sampler:
            raise ValueError("choose one balancing policy")
        return self


class Config(Options):
    data: Data = Data()
    split: Protocol = Protocol()
    model: Model = Model()
    training: Training = Training()

    @model_validator(mode="after")
    def encoder(self):
        spec = ENCODERS.get(self.model.name)
        if spec is None or self.data.size not in spec.sizes:
            raise ValueError(f"unsupported model/resolution: {self.model.name} at {self.data.size}")
        if self.model.variant != "A0" and (
            self.model.name not in ("convnext_dino", "convnext_v2", "convnext_tiny")
            or self.model.mode != "multi_task"
        ):
            raise ValueError(
                "evidence variants require a hierarchical encoder and binary task heads"
            )
        if self.model.pretrained and not (
            self.model.weights_sha256 and self.model.weights_revision
        ):
            raise ValueError(
                "pretrained initialization requires a pinned revision and file SHA-256"
            )
        if self.model.variant not in ("A0", "projected") and self.data.view not in (
            "uncropped",
            "cropped",
            "segmented",
        ):
            raise ValueError("evidence models require aligned RGB crop views")
        if self.data.view == "segmented" and self.data.background_descriptors:
            raise ValueError("segmented arms require background descriptors disabled")
        return self


def merge(base, overlay):
    if not isinstance(overlay, dict):
        raise TypeError("expected a mapping")
    for key, value in overlay.items():
        if isinstance(base.get(key), dict) and isinstance(value, dict):
            merge(base[key], value)
        else:
            base[key] = value
    return base


def load(root, model=None, experiment=None, overrides=()):
    values = Config().model_dump()
    for name in ("configs/default.yaml", model, experiment):
        if name:
            merge(values, yaml.safe_load(confined(root, name).read_text()))
    for assignment in overrides:
        key, sep, value = assignment.partition("=")
        leaf = values
        parts = key.split(".")
        for part in parts[:-1]:
            if not isinstance(leaf, dict) or part not in leaf:
                raise ValueError(f"unknown override {key}")
            leaf = leaf[part]
        if not sep or not isinstance(leaf, dict) or parts[-1] not in leaf:
            raise ValueError(f"unknown override {key}")
        leaf[parts[-1]] = yaml.safe_load(value)
    return Config.model_validate(values, strict=True)


def options(parser: argparse.ArgumentParser):
    parser.add_argument("--root", required=True, type=Path, help="Explicit project root")
    parser.add_argument("--model-preset")
    parser.add_argument("--config", help="Experiment overlay relative to root")
    parser.add_argument("--set", action="append", default=[], metavar="PATH=VALUE")
