"""Shared training loop. Only training and validation loaders are opened here."""

import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
from sklearn.metrics import f1_score

from ..data.datasets import loader
from ..data.splits import read_split
from ..evaluation.metrics import classification
from ..models.classifier import Classifier, class_weights, objective, probabilities
from . import runs


def initialize(cfg):
    t = cfg.training
    if t.device == "cuda" and t.deterministic:
        current = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
        if current not in (":4096:8", ":16:8"):
            if current or torch.cuda.is_initialized():
                raise ValueError(
                    "deterministic CUDA requires CUBLAS_WORKSPACE_CONFIG before initialization"
                )
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    if t.device == "cuda" and (
        not torch.cuda.is_available()
        or (t.precision == "bf16" and not torch.cuda.is_bf16_supported())
    ):
        raise ValueError("requested CUDA device/precision unavailable")
    random.seed(t.seed)
    np.random.seed(t.seed)
    torch.manual_seed(t.seed)
    torch.use_deterministic_algorithms(t.deterministic)
    torch.backends.cudnn.benchmark = not t.deterministic


def epoch_pass(model, batches, cfg, weights, optimizer=None, deadline=None, scheduler=None):
    t = cfg.training
    training = optimizer is not None
    model.train(training)
    started = time.monotonic()
    total = 0.0
    targets = []
    preds = []
    fallbacks = {}
    steps = mass = 0
    if training:
        optimizer.zero_grad(set_to_none=True)
    with torch.set_grad_enabled(training):
        for batch_index, batch in enumerate(batches, 1):
            if deadline and time.monotonic() >= deadline:
                raise TimeoutError("execution time cap reached")
            x = batch["image"].to(t.device)
            with torch.autocast(t.device, dtype=torch.bfloat16, enabled=t.precision == "bf16"):
                out = model(x, batch) if cfg.model.variant != "A0" else model(x)
                loss = objective(out, batch, cfg.model, weights)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite loss")
            if training:
                (loss * len(x)).backward()
                mass += len(x)
                if batch_index % t.accumulation == 0 or batch_index == len(batches):
                    for param in model.parameters():
                        if param.grad is not None:
                            param.grad.div_(mass)
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), t.clip, error_if_nonfinite=True
                    )
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    if scheduler:
                        scheduler.step()
                    mass = 0
                    steps += 1
            total += loss.item() * len(x)
            targets.extend(batch["joint"].tolist())
            preds.extend(
                probabilities(out, cfg.model.attributes)["prediction"].detach().cpu().tolist()
            )
            fallbacks.update({i: r for i, r in zip(batch["sample_id"], batch["fallback"]) if r})
    labels = range(2 ** len(cfg.model.attributes))
    attribute_scores = {}
    for bit, attribute in enumerate(reversed(cfg.model.attributes)):
        actual = (np.asarray(targets) >> bit) & 1
        predicted = (np.asarray(preds) >> bit) & 1
        attribute_scores[attribute] = classification(actual, predicted, 2)
    return {
        "attributes_from_joint": attribute_scores,
        "loss": total / len(targets),
        "accuracy": float(np.mean(np.equal(preds, targets))),
        "macro_f1": float(
            f1_score(targets, preds, labels=list(labels), average="macro", zero_division=0)
        ),
        "samples": len(targets),
        "optimizer_steps": steps,
        "batches": len(batches),
        "samples_per_second": len(targets) / (time.monotonic() - started),
        "fallbacks": fallbacks,
    }


def train(
    root, cfg, *, dry=False, resume=None, allow_weights=False, stop_after=None, deadline=None
):
    rows, mapping, manifest, split = read_split(root, cfg)
    from ..data.native import VIEWS

    if cfg.split.kind == "frozen" and cfg.data.view not in VIEWS:
        raise ValueError("frozen primary study requires a native offline representation")
    ident = runs.identity(cfg, manifest, split, root, dry)
    if stop_after is not None and not 1 <= stop_after <= cfg.training.epochs:
        raise ValueError("stop-after outside configured epochs")
    if dry:
        return {
            "fingerprint": runs.fingerprint(ident),
            "native_cache": ident["native_cache"],
            "partitions": ["train", "val"],
            "device": cfg.training.device,
            "epochs": cfg.training.epochs,
            "outputs": ["outputs/runs/<id>", f"models/{cfg.model.name}/<id>"],
        }
    initialize(cfg)
    if resume:
        run, meta, _ = runs.get(root, resume)
        if ident != meta["identity"]:
            raise ValueError("incompatible resume configuration, manifest or split")
    else:
        run, meta = runs.create(root, cfg, ident)
    with runs.lock(run):
        if resume and json.loads((run / "state.json").read_text())["status"] == "completed":
            raise ValueError("completed run is immutable")
        try:
            runs.state(run, "running")
            model = Classifier(
                cfg, allow_weights=allow_weights, restore=bool(resume), root=root
            ).to(cfg.training.device)
            groups = {}
            for name, param in model.named_parameters():
                if param.requires_grad:
                    lr = (
                        (
                            cfg.training.backbone_lr
                            or (5e-5 if cfg.model.pretrained else cfg.training.lr)
                        )
                        if name.startswith("encoder.")
                        else cfg.training.lr
                    )
                    decay = (
                        0
                        if param.ndim <= 1 or name.endswith(".bias") or ".grn." in name
                        else cfg.training.weight_decay
                    )
                    groups.setdefault((lr, decay), []).append(param)
            opt = torch.optim.AdamW(
                [
                    {"params": params, "lr": lr, "weight_decay": wd}
                    for (lr, wd), params in groups.items()
                ]
            )
            batches_per_epoch = len(loader(root, cfg, rows, mapping, "train"))
            steps = math.ceil(batches_per_epoch / cfg.training.accumulation) * cfg.training.epochs
            warm = round(steps * cfg.training.warmup)

            def factor(step):
                if warm and step < warm:
                    return (step + 1) / warm
                if cfg.training.schedule == "cosine":
                    return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, steps - warm)))
                return 1.0

            sched = torch.optim.lr_scheduler.LambdaLR(opt, factor)
            history = []
            best = -1.0
            best_epoch = 0
            digests = {}
            if resume:
                # last.pt is the single epoch commit point. Rebuild derived history,
                # best and artifact index if interrupted after its atomic rename.
                ck = runs.load_checkpoint(root, meta, "last", model, recover=True)
                opt.load_state_dict(ck["optimizer"])
                if sched:
                    sched.load_state_dict(ck["scheduler"])
                history, best, best_epoch = ck["history"], ck["best"], ck["best_epoch"]
                digests["last"] = runs.file_hash(runs.confined(root, meta["checkpoints"]["last"]))
                if best_epoch == len(history):
                    digests["best"] = runs.save(root, meta, "best", model, epoch=best_epoch)
                else:
                    digests["best"] = ck["previous_best_hash"]
                    if digests["best"] != runs.file_hash(
                        runs.confined(root, meta["checkpoints"]["best"])
                    ):
                        raise ValueError("previous best digest mismatch")
                runs.put_json(run / "artifacts.json", digests)
                runs.put_json(run / "history.json", history)
                runs.restore_rng(ck["rng"])
            for index in range(len(history), cfg.training.epochs):
                if history and len(history) - best_epoch >= cfg.training.patience:
                    break
                started = time.monotonic()
                batches = loader(root, cfg, rows, mapping, "train", index)
                weights = (
                    class_weights(batches.dataset.rows, cfg.model.attributes)
                    if cfg.training.class_weights
                    else None
                )
                tr = epoch_pass(model, batches, cfg, weights, opt, deadline, sched)
                val = epoch_pass(
                    model, loader(root, cfg, rows, mapping, "val"), cfg, weights, deadline=deadline
                )
                epoch = index + 1
                history.append(
                    {
                        "epoch": epoch,
                        "train": tr,
                        "val": val,
                        "lr": opt.param_groups[0]["lr"],
                        "learning_rates": [g["lr"] for g in opt.param_groups],
                        "seconds": time.monotonic() - started,
                    }
                )
                if (val["macro_f1"], val["accuracy"]) > (
                    best,
                    history[best_epoch - 1]["val"]["accuracy"] if best_epoch else -1,
                ):
                    best, best_epoch = val["macro_f1"], epoch
                digests["last"] = runs.save(
                    root,
                    meta,
                    "last",
                    model,
                    epoch=epoch,
                    optimizer=opt.state_dict(),
                    scheduler=sched.state_dict() if sched else None,
                    rng=runs.rng_state(),
                    history=history,
                    best=best,
                    best_epoch=best_epoch,
                    previous_best_hash=digests.get("best"),
                )
                if best_epoch == epoch:
                    digests["best"] = runs.save(root, meta, "best", model, epoch=epoch)
                runs.put_json(run / "artifacts.json", digests)
                runs.put_json(run / "history.json", history)
                print(
                    f"{meta['id']} epoch {epoch}/{cfg.training.epochs}, best epoch {best_epoch}",
                    file=sys.stderr,
                    flush=True,
                )
                if stop_after == epoch and epoch < cfg.training.epochs:
                    runs.state(run, "interrupted", reason="requested epoch boundary")
                    return {"id": meta["id"], "status": "interrupted"}
            runs.state(run, "completed", best_epoch=best_epoch)
        except (KeyboardInterrupt, TimeoutError) as exc:
            runs.state(run, "interrupted", reason=type(exc).__name__)
            raise
        except Exception as exc:
            runs.state(run, "failed", reason=str(exc))
            raise
    return {"id": meta["id"], "status": "completed", "best_epoch": best_epoch}
