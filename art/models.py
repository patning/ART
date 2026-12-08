"""Faithful CWM predictor/readout primitives and resumable factual-only fitting.

Architecture and normalization are ported from the MIT-licensed official CWM
and stable-pretraining snapshots recorded in ``third_party/upstream.json``. No vendor package
is imported. See docs/model_notes.txt for the exact scope of equivalence/adaptations.
All public training and inference entry points require a CUDA device.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SCHEMA = "faithful_cwm_v5_models_v1"


@dataclass(frozen=True)
class TrainingConfig:
    kind: str = "predictor"
    hidden: tuple[int, ...] = (1024, 1024)
    steps: int = 20000
    batch_size: int = 256
    learning_rate: float = 3e-4
    weight_decay: float = .3
    validation_interval: int = 100
    checkpoint_interval: int = 1000
    gradient_clip: float = 10.
    seed: int = 0
    deterministic: bool = True

    @classmethod
    def predictor(cls, **kwargs):
        return cls(**kwargs)

    @classmethod
    def readout(cls, **kwargs):
        defaults = dict(kind="readout", hidden=(1024, 1024, 1024),
                        steps=30000, weight_decay=1e-4, validation_interval=500)
        defaults.update(kwargs)
        return cls(**defaults)

    def check(self, kind):
        if self.kind != kind:
            raise ValueError(f"expected {kind} config, got {self.kind}")
        if min(self.steps, self.batch_size, self.validation_interval,
               self.checkpoint_interval) <= 0:
            raise ValueError("steps, batch size, and intervals must be positive")
        if self.steps % self.validation_interval:
            raise ValueError("steps must be a multiple of the fixed validation interval")
        if not self.hidden or min(self.hidden) <= 0:
            raise ValueError("positive hidden widths are required")
        if kind == "predictor" and (len(set(self.hidden)) != 1 or self.hidden[0] % 4):
            raise ValueError("predictor widths must be equal and divisible by four")
        if self.learning_rate <= 0 or self.weight_decay < 0 or self.gradient_clip <= 0:
            raise ValueError("invalid optimization hyperparameters")


class ModelsCheckpointExit(RuntimeError):
    """A requested interruption was saved; the caller may requeue the job."""
    def __init__(self, checkpoint_path, completed_step):
        self.checkpoint_path = str(checkpoint_path)
        self.completed_step = completed_step
        super().__init__(f"saved {checkpoint_path} at completed step {completed_step}")


def _positions(width, length):
    # Exact interleaved sin/cos convention from the pinned dependency, reversed
    # as in official CWM: the most recent token always has position zero.
    pos = torch.arange(length, dtype=torch.float32).unsqueeze(1)
    dim = torch.arange(0, width, 2, dtype=torch.float32)
    inv = 1. / (10000 ** (dim / width))
    result = torch.zeros(length, width)
    result[:, 0::2] = torch.sin(pos * inv)
    result[:, 1::2] = torch.cos(pos * inv[:width // 2])
    return result.flip(0)


class Attention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.num_heads = 4
        self.qkv = nn.Linear(width, 3 * width, bias=True)
        self.proj = nn.Linear(width, width)
        self.proj_drop = nn.Dropout(0.)

    def forward(self, x, padding=None):
        b, length, width = x.shape
        q, k, v = self.qkv(x).reshape(b, length, 3, 4, width // 4).permute(2, 0, 3, 1, 4).unbind(0)
        mask = None
        if padding is not None:
            mask = torch.zeros((b, 1, 1, length), dtype=x.dtype, device=x.device)
            mask.masked_fill_(padding[:, None, None, :], -float("inf"))
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.)
        y = y.transpose(1, 2).reshape(b, length, width)
        return self.proj_drop(self.proj(y))


class BlockMLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc1 = nn.Linear(width, width)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(0.)
        self.norm = nn.Identity()
        self.fc2 = nn.Linear(width, width)
        self.drop2 = nn.Dropout(0.)

    def forward(self, x):
        return self.drop2(self.fc2(self.norm(self.drop1(self.act(self.fc1(x))))))


class TransformerBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.attn = Attention(width)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = BlockMLP(width)

    def forward(self, x, padding=None):
        x = x + self.attn(self.norm1(x), padding)
        return x + self.mlp(self.norm2(x))


class HistoryPredictor(nn.Module):
    """Official parameterization, with explicit normalized tokens instead of bank indices.

    ``tokens`` has shape [batch, context, feature_dim + action_dim]. A query
    action, if supplied, is already normalized and replaces only the last action.
    ``padding`` uses True for a missing prefix token. Its normalized token must
    be zero, matching the official bank's padding row.
    """
    def __init__(self, feature_dim=6528, action_dim=3,
                 hidden=(1024, 1024), context_length=2):
        super().__init__()
        if not hidden or len(set(hidden)) != 1 or hidden[0] % 4:
            raise ValueError("equal transformer widths divisible by four required")
        self.feature_dim = feature_dim
        self.action_dim = action_dim
        self.context_length = context_length
        self.register_buffer("position", _positions(hidden[0], context_length), persistent=False)
        self.projection = nn.Sequential(nn.Linear(feature_dim + action_dim, hidden[0]), nn.Dropout(0.))
        self.blocks = nn.ModuleList([TransformerBlock(width) for width in hidden])
        self.output = nn.Sequential(nn.Linear(hidden[0], feature_dim), nn.Dropout(0.))

    def forward(self, tokens, query_action=None, padding=None):
        if tokens.ndim != 3 or tokens.shape[1:] != (self.context_length, self.feature_dim + self.action_dim):
            raise ValueError("incorrect history token shape")
        if query_action is not None:
            tokens = tokens.clone()
            tokens[:, -1, self.feature_dim:] = query_action
        x = self.projection(tokens) + self.position
        for block in self.blocks:
            x = block(x, padding)
        return self.output(x[:, -1])


class PhysicalReadout(nn.Sequential):
    """Three 1024-wide ReLU layers by default; final output is linear."""
    def __init__(self, feature_dim=6528, output_dim=2, hidden=(1024, 1024, 1024)):
        layers = []
        widths = (feature_dim, *hidden, output_dim)
        for i, (a, b) in enumerate(zip(widths[:-1], widths[1:])):
            layers.append(nn.Linear(a, b))
            if i < len(widths) - 2:
                layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.))
        super().__init__(*layers)


def _gpu(deterministic=True):
    if not torch.cuda.is_available():
        raise RuntimeError("faithful_cwm_v5 requires a CUDA-capable PyTorch installation")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = deterministic
    torch.use_deterministic_algorithms(deterministic)
    return torch.device("cuda")


def _canonical(value):
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def _source_identity():
    here = Path(__file__).resolve()
    root = here.parent.parent
    paths = [here, root / "third_party/CWM_SHA256SUMS",
             root / "third_party/STABLE_PRETRAINING_SHA256SUMS",
             root / "third_party/upstream.json"]
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths}


def _tensor(value, name):
    if isinstance(value, torch.Tensor):
        if value.device.type != "cpu":
            raise ValueError(f"{name} must be CPU data before fitting/inference")
        result = value.detach().to(dtype=torch.float32).contiguous()
    else:
        # np.asarray may return a read-only mmap; no in-place writes are made.
        arr = np.asarray(value, dtype=np.float32)
        if not arr.flags.writeable:
            arr = arr.copy()
        result = torch.from_numpy(np.ascontiguousarray(arr))
    if not bool(torch.isfinite(result).all()):
        raise ValueError(f"nonfinite values in {name}")
    return result


def _fingerprint(value):
    arr = value.numpy()
    raw = memoryview(arr).cast("B")
    digest = hashlib.sha256()
    for start in range(0, len(raw), 8 * 1024 * 1024):
        digest.update(raw[start:start + 8 * 1024 * 1024])
    return dict(shape=list(arr.shape), dtype=str(arr.dtype), sha256=digest.hexdigest())


def _identity(kind, identity, config, spec, arrays):
    if not isinstance(identity, dict) or not identity:
        raise ValueError("a nonempty JSON identity dict with protocol/data provenance is required")
    return _canonical(dict(schema=SCHEMA, kind=kind, external=identity,
                           config=asdict(config), spec=spec, source=_source_identity(),
                           data={k: _fingerprint(v) for k, v in arrays.items()}))


def _cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all())


def _restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])


class _PermutationSampler:
    def __init__(self, length, seed, state=None):
        self.length = length
        self.generator = torch.Generator().manual_seed(seed)
        self.order = torch.empty(0, dtype=torch.long)
        self.cursor = 0
        if state is not None:
            self.generator.set_state(state["generator"])
            self.order, self.cursor = state["order"], state["cursor"]

    def next(self, count):
        pieces = []
        while count:
            if self.cursor == len(self.order):
                self.order = torch.randperm(self.length, generator=self.generator)
                self.cursor = 0
            take = min(count, len(self.order) - self.cursor)
            pieces.append(self.order[self.cursor:self.cursor + take])
            self.cursor += take
            count -= take
        return torch.cat(pieces)

    def state(self):
        return dict(generator=self.generator.get_state(), order=self.order, cursor=self.cursor)


def _atomic_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    try:
        with temporary.open("wb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _load(path):
    # Files are trusted, locally generated checkpoints, never external downloads.
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("schema") != SCHEMA:
        raise ValueError("checkpoint schema mismatch")
    return payload


def _model(spec, config):
    if config.kind == "predictor":
        return HistoryPredictor(spec["feature_dim"], spec["action_dim"], config.hidden, spec["context_length"])
    return PhysicalReadout(spec["feature_dim"], spec["output_dim"], config.hidden)


@torch.no_grad()
def _validate(model, x, y, scale, batch_size, device):
    model.eval()
    normalized_sse, raw_sse, count = 0., 0., 0
    scale = scale.to(device=device, dtype=torch.float64)
    for start in range(0, len(x), batch_size):
        target = y[start:start + batch_size].to(device)
        residual = (model(x[start:start + batch_size].to(device)) - target).double()
        normalized_sse += residual.square().sum().item()
        raw_sse += (residual * scale).square().sum().item()
        count += target.numel()
    model.train()
    return dict(validation_loss=normalized_sse / count,
                validation_raw_mse=raw_sse / count,
                validation_raw_squared_error=raw_sse / len(x))


def _stats(payload):
    best = next((row for row in payload["history"] if row["step"] == payload["selected_step"]), {})
    return dict(completed_step=payload["completed_step"], complete=payload["complete"],
                selected_step=payload["selected_step"],
                selected_validation_loss=payload["selected_validation_loss"],
                selected_validation_raw_mse=best.get("validation_raw_mse"),
                selected_validation_raw_squared_error=best.get("validation_raw_squared_error"),
                cumulative_elapsed_seconds=payload["cumulative_elapsed_seconds"],
                parameter_count=payload["parameter_count"], history=payload["history"],
                config=payload["identity"]["config"], identity=payload["identity"])


def _fit(x, y, vx, vy, normalizers, identity, spec, config, checkpoint_path, stop_requested):
    device = _gpu(config.deterministic)
    path = Path(checkpoint_path)
    payload = _load(path) if path.exists() else None
    if payload is not None and payload["identity"] != identity:
        raise ValueError(f"checkpoint identity/source/data/config mismatch: {path}")
    if payload is not None:
        for key, value in normalizers.items():
            if not torch.equal(value, payload["normalizers"][key]):
                raise ValueError(f"checkpoint normalizer mismatch: {key}")
    random.seed(config.seed)
    np.random.seed(config.seed % (2 ** 32))
    torch.manual_seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)
    model = _model(spec, config).to(device)
    if payload is not None and payload["complete"]:
        model.load_state_dict(payload["best_state"])
        return model.eval(), payload
    # Official stable-pretraining default excludes no parameter from weight decay.
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
                                  weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.steps)
    if payload is None:
        payload = dict(schema=SCHEMA, identity=identity, spec=spec,
                       normalizers={k: v.clone() for k, v in normalizers.items()},
                       completed_step=0, selected_step=None, selected_validation_loss=float("inf"),
                       history=[], best_state=None, cumulative_elapsed_seconds=0., complete=False,
                       parameter_count=sum(p.numel() for p in model.parameters()))
        sampler = _PermutationSampler(len(x), config.seed)
    else:
        model.load_state_dict(payload["current_state"])
        optimizer.load_state_dict(payload["optimizer"])
        scheduler.load_state_dict(payload["scheduler"])
        sampler = _PermutationSampler(len(x), config.seed, payload["sampler"])
        expected = list(range(config.validation_interval, payload["completed_step"] + 1,
                              config.validation_interval))
        if [row["step"] for row in payload["history"]] != expected:
            raise ValueError("checkpoint has missing or off-schedule validations")
        if scheduler.last_epoch != payload["completed_step"]:
            raise ValueError("checkpoint scheduler step mismatch")
        _restore_rng(payload["rng"])
    base_elapsed = payload["cumulative_elapsed_seconds"]
    started = time.monotonic()

    def save(complete=False):
        torch.cuda.synchronize()
        payload.update(current_state=_cpu_state(model), optimizer=optimizer.state_dict(),
                       scheduler=scheduler.state_dict(), sampler=sampler.state(), rng=_rng_state(),
                       cumulative_elapsed_seconds=base_elapsed + time.monotonic() - started,
                       complete=complete)
        _atomic_save(payload, path)
        progress = {k: v for k, v in _stats(payload).items() if k != "identity"}
        progress["schema"] = SCHEMA
        temporary = path.with_suffix(path.suffix + ".json.tmp")
        temporary.write_text(json.dumps(progress, indent=2, allow_nan=True) + "\n")
        os.replace(temporary, path.with_suffix(path.suffix + ".json"))

    model.train()
    try:
        while payload["completed_step"] < config.steps:
            if stop_requested is not None and stop_requested(payload["completed_step"]):
                save()
                raise ModelsCheckpointExit(path, payload["completed_step"])
            indices = sampler.next(config.batch_size)
            xb, yb = x[indices].to(device), y[indices].to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(xb)
            loss = F.mse_loss(prediction, yb)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("nonfinite factual training loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip,
                                                 error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            payload["completed_step"] += 1
            step = payload["completed_step"]
            if step % config.validation_interval == 0:
                metrics = _validate(model, vx, vy, normalizers["output_scale"], config.batch_size, device)
                if not math.isfinite(metrics["validation_loss"]):
                    raise FloatingPointError("nonfinite factual validation loss")
                row = dict(step=step, training_loss=float(loss.detach()),
                           gradient_norm=float(norm), learning_rate=optimizer.param_groups[0]["lr"],
                           **metrics)
                payload["history"].append(row)
                if metrics["validation_loss"] < payload["selected_validation_loss"]:
                    payload["best_state"] = _cpu_state(model)
                    payload["selected_step"] = step
                    payload["selected_validation_loss"] = metrics["validation_loss"]
                print(json.dumps(dict(event="factual_validation", kind=config.kind, **row)), flush=True)
            if step % config.checkpoint_interval == 0 and step < config.steps:
                save()
        save(complete=True)
    except KeyboardInterrupt:
        # Signal handlers should set stop_requested: asynchronous KeyboardInterrupt
        # can land inside an optimizer update and is deliberately not checkpointed.
        raise
    model.load_state_dict(payload["best_state"])
    return model.eval(), payload


def _history(history, actions, name):
    h, a = _tensor(history, name + "_history"), _tensor(actions, name + "_actions")
    if h.ndim != 3 or a.ndim != 3 or h.shape[:2] != a.shape[:2] or not len(h):
        raise ValueError("history/actions must be nonempty [N,L,D] and [N,L,A]; explicitly provide prior actions")
    return h, a


class FittedHistory:
    def __init__(self, model, payload):
        self.model, self.normalizers = model, payload["normalizers"]
        self.stats, self.identity = _stats(payload), payload["identity"]
        self.spec = payload["spec"]

    @torch.no_grad()
    def predict(self, history, history_actions, query_actions=None, batch_size=128):
        device = _gpu(self.stats["config"]["deterministic"])
        h, a = _history(history, history_actions, "prediction")
        n, length, dim = h.shape
        if dim != self.spec["feature_dim"] or a.shape[-1] != self.spec["action_dim"]:
            raise ValueError("prediction feature/action dimensions mismatch")
        if not 1 <= length <= self.spec["context_length"] or batch_size <= 0:
            raise ValueError("invalid prediction context length or batch size")
        query = a[:, -1:, :] if query_actions is None else _tensor(query_actions, "query_actions")
        if query.ndim != 3 or query.shape[0] != n or query.shape[2] != a.shape[2] or query.shape[1] < 1:
            raise ValueError("query_actions must have shape [N,K,A]")
        k = query.shape[1]
        cm, cs = self.normalizers["input_mean"], self.normalizers["input_scale"]
        context = (torch.cat((h, a), -1) - cm) / cs
        missing = self.spec["context_length"] - length
        if missing:
            context = torch.cat((torch.zeros(n, missing, dim + a.shape[2]), context), 1)
        query = (query - cm[-a.shape[2]:]) / cs[-a.shape[2]:]
        output = torch.empty((n * k, dim), dtype=torch.float32)
        self.model.eval()
        for start in range(0, n * k, batch_size):
            flat = torch.arange(start, min(start + batch_size, n * k))
            sample, option = flat // k, flat % k
            xb = context[sample].to(device)
            padding = torch.zeros((len(flat), self.spec["context_length"]), dtype=torch.bool, device=device)
            padding[:, :missing] = True
            delta = self.model(xb, query[sample, option].to(device), padding).cpu()
            output[start:start + len(flat)] = h[sample, -1] + self.normalizers["output_scale"] * delta
        result = output.reshape(n, k, dim).numpy()
        return result[:, 0] if query_actions is None else result


class FittedReadout:
    def __init__(self, model, payload):
        self.model, self.normalizers = model, payload["normalizers"]
        self.stats, self.identity = _stats(payload), payload["identity"]
        self.spec = payload["spec"]

    @torch.no_grad()
    def predict(self, features, batch_size=1024):
        device = _gpu(self.stats["config"]["deterministic"])
        x = _tensor(features, "readout_features")
        if x.ndim < 2 or x.shape[-1] != self.spec["feature_dim"] or batch_size <= 0:
            raise ValueError("incorrect readout feature shape/batch size")
        original_shape = x.shape[:-1]
        x = x.reshape(-1, x.shape[-1])
        if not len(x):
            return np.empty((*original_shape, self.spec["output_dim"]), dtype=np.float32)
        out = []
        self.model.eval()
        for batch in x.split(batch_size):
            normalized = (batch - self.normalizers["input_mean"]) / self.normalizers["input_scale"]
            prediction = self.model(normalized.to(device)).cpu()
            out.append(prediction * self.normalizers["output_scale"] + self.normalizers["output_mean"])
        return torch.cat(out).numpy().reshape(*original_shape, self.spec["output_dim"])


def train_history(history, history_actions, future, validation_history,
                  validation_actions, validation_future, checkpoint_path, *, identity,
                  config=None, stop_requested: Callable[[int], bool] | None = None):
    config = config or TrainingConfig.predictor()
    config.check("predictor")
    _gpu(config.deterministic)
    h, a = _history(history, history_actions, "train")
    vh, va = _history(validation_history, validation_actions, "validation")
    y, vy = _tensor(future, "future"), _tensor(validation_future, "validation_future")
    if len(h) < 2 or h.shape[1:] != vh.shape[1:] or a.shape[1:] != va.shape[1:]:
        raise ValueError("training/validation history mismatch or fewer than two training samples")
    if y.shape != (len(h), h.shape[-1]) or vy.shape != (len(vh), h.shape[-1]):
        raise ValueError("future feature dimensions mismatch")
    spec = dict(feature_dim=h.shape[-1], action_dim=a.shape[-1], context_length=h.shape[1])
    ident = _identity("predictor", identity, config, spec,
                      dict(history=h, history_actions=a, future=y,
                           validation_history=vh, validation_actions=va, validation_future=vy))
    current = torch.cat((h[:, -1], a[:, -1]), -1)
    cm, cs = current.mean(0), current.std(0, correction=1).clamp_min(1e-4)
    delta, vdelta = y - h[:, -1], vy - vh[:, -1]
    scale = delta.std(0, correction=1).square().mean().sqrt().clamp_min(1e-4)
    norm = dict(input_mean=cm, input_scale=cs, output_scale=scale)
    x, vx = (torch.cat((h, a), -1) - cm) / cs, (torch.cat((vh, va), -1) - cm) / cs
    model, payload = _fit(x, delta / scale, vx, vdelta / scale, norm, ident, spec,
                          config, checkpoint_path, stop_requested)
    return FittedHistory(model, payload)


def train_readout(features, labels, validation_features, validation_labels,
                  checkpoint_path, *, identity, config=None,
                  stop_requested: Callable[[int], bool] | None = None):
    config = config or TrainingConfig.readout()
    config.check("readout")
    _gpu(config.deterministic)
    x, y = _tensor(features, "features"), _tensor(labels, "labels")
    vx, vy = _tensor(validation_features, "validation_features"), _tensor(validation_labels, "validation_labels")
    if (x.ndim != 2 or y.ndim != 2 or vx.ndim != 2 or vy.ndim != 2 or
            len(x) < 2 or not len(vx) or len(x) != len(y) or len(vx) != len(vy) or
            x.shape[1] != vx.shape[1] or y.shape[1] != vy.shape[1]):
        raise ValueError("invalid readout train/validation dimensions")
    spec = dict(feature_dim=x.shape[-1], output_dim=y.shape[-1])
    ident = _identity("readout", identity, config, spec,
                      dict(features=x, labels=y, validation_features=vx, validation_labels=vy))
    xm, xs = x.mean(0), x.std(0, correction=0).clamp_min(1e-4)
    # Official readout computes label statistics in NumPy, with population std.
    ym = torch.from_numpy(y.numpy().mean(0))
    ys = torch.from_numpy(y.numpy().std(0).clip(1e-4))
    norm = dict(input_mean=xm, input_scale=xs, output_mean=ym, output_scale=ys)
    model, payload = _fit((x - xm) / xs, (y - ym) / ys, (vx - xm) / xs,
                          (vy - ym) / ys, norm, ident, spec, config, checkpoint_path, stop_requested)
    return FittedReadout(model, payload)


def _load_fitted(path, kind, expected_identity=None):
    payload = _load(path)
    if payload["identity"]["kind"] != kind or not payload["complete"]:
        raise ValueError("load_fitted requires a completed checkpoint of the correct kind")
    if payload["identity"]["source"] != _source_identity():
        raise ValueError("checkpoint source identity mismatch")
    if expected_identity is not None and payload["identity"]["external"] != _canonical(expected_identity):
        raise ValueError("checkpoint external identity mismatch")
    config = TrainingConfig(**payload["identity"]["config"])
    device = _gpu(config.deterministic)
    # Loading an already fitted model must not consume caller RNG streams.
    with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
        model = _model(payload["spec"], config).to(device)
    model.load_state_dict(payload["best_state"])
    return (FittedHistory if kind == "predictor" else FittedReadout)(model.eval(), payload)


def load_history(path, *, expected_identity=None):
    return _load_fitted(path, "predictor", expected_identity)


def load_readout(path, *, expected_identity=None):
    return _load_fitted(path, "readout", expected_identity)
