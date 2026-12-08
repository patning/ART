"""CUDA smoke and exact resume tests.

python -m tests.gpu_models --out outputs/gpu_model_tests
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from art import models as m


def equal_tree(a, b, where="root"):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b), where
    elif isinstance(a, np.ndarray):
        assert np.array_equal(a, b), where
    elif isinstance(a, dict):
        assert a.keys() == b.keys(), where
        for key in a:
            equal_tree(a[key], b[key], where + "." + str(key))
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b)):
            equal_tree(x, y, where + "." + str(i))
    else:
        assert a == b, (where, a, b)


def architecture_check():
    device = m._gpu()
    reference = Path(__file__).resolve().parents[1] / "third_party/pos_embed.py"
    spec = importlib.util.spec_from_file_location("official_pos_embed_reference", reference)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert torch.equal(m._positions(32, 2), module.get_1d_sincos_pos_embed(32, 2).flip(0))
    torch.manual_seed(81)
    attention = m.Attention(32).to(device).eval()
    x = torch.randn(5, 2, 32, device=device)
    padding = torch.tensor([[True, False], [False, False], [False, False], [True, False], [False, False]], device=device)
    actual = attention(x, padding)
    # Independent explicit attention equations, rather than a second SDPA call.
    qkv = F.linear(x, attention.qkv.weight, attention.qkv.bias)
    q, k, v = qkv.reshape(5, 2, 3, 4, 8).permute(2, 0, 3, 1, 4).unbind(0)
    scores = q @ k.transpose(-2, -1) / (8 ** .5)
    scores = scores.masked_fill(padding[:, None, None, :], -float("inf"))
    expected = (scores.softmax(-1) @ v).transpose(1, 2).reshape(5, 2, 32)
    expected = F.linear(expected, attention.proj.weight, attention.proj.bias)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
    model = m.HistoryPredictor(12, 3, (32, 32), 2).to(device)
    tokens = torch.randn(5, 2, 15, device=device)
    query = torch.randn(5, 3, device=device)
    overwritten = tokens.clone()
    overwritten[:, -1, 12:] = query
    torch.testing.assert_close(model(tokens, query), model(overwritten), rtol=0, atol=0)
    # Changing a masked prefix must not affect the final token's output.
    masked = torch.tensor([[True, False]] * 5, device=device)
    changed = tokens.clone()
    changed[:, 0] += 1000.
    torch.testing.assert_close(model(tokens, padding=masked), model(changed, padding=masked), rtol=0, atol=0)
    return dict(positional_encoding="exact pinned reference", attention="explicit softmax reference",
                query_action_replacement=True, padding_invariance=True)


def resume_check(out, kind):
    rng = np.random.default_rng(993)
    identity = dict(test="exact_resume_v1", kind=kind, data_seed=993,
                    prior_action="synthetic explicitly supplied")
    if kind == "predictor":
        h = rng.normal(size=(44, 2, 12)).astype(np.float32)
        a = rng.normal(size=(44, 2, 3)).astype(np.float32)
        y = h[:, -1] + .1 * h[:, 0] + .2 * a[:, -1, :1]
        args = (h[:32], a[:32], y[:32], h[32:], a[32:], y[32:])
        config = m.TrainingConfig.predictor(hidden=(32, 32), steps=20,
                    batch_size=9, validation_interval=5, checkpoint_interval=10, seed=17)
        train = m.train_history
    else:
        x = rng.normal(size=(44, 12)).astype(np.float32)
        y = np.stack((x[:, 0] * x[:, 1], x[:, 2] + .5 * x[:, 3]), -1)
        args = (x[:32], y[:32], x[32:], y[32:])
        config = m.TrainingConfig.readout(hidden=(32, 32, 32), steps=20,
                    batch_size=9, validation_interval=5, checkpoint_interval=10, seed=17)
        train = m.train_readout
    full_path, resume_path = out / f"{kind}_full.pt", out / f"{kind}_resume.pt"
    assert not full_path.exists() and not resume_path.exists(), "use a fresh test output directory"
    full = train(*args, full_path, identity=identity, config=config)
    try:
        train(*args, resume_path, identity=identity, config=config, stop_requested=lambda step: step == 7)
        raise AssertionError("expected a safe checkpoint interruption")
    except m.ModelsCheckpointExit as exc:
        assert exc.completed_step == 7
    interrupted = m._load(resume_path)
    assert interrupted["completed_step"] == 7 and not interrupted["complete"]
    assert [row["step"] for row in interrupted["history"]] == [5]
    resumed = train(*args, resume_path, identity=identity, config=config)
    a, b = m._load(full_path), m._load(resume_path)
    for key in ("identity", "normalizers", "current_state", "best_state", "optimizer",
                "scheduler", "sampler", "rng", "history", "selected_step",
                "selected_validation_loss", "completed_step", "complete"):
        equal_tree(a[key], b[key], key)
    assert b["cumulative_elapsed_seconds"] >= interrupted["cumulative_elapsed_seconds"]
    assert [row["step"] for row in b["history"]] == [5, 10, 15, 20]
    try:
        train(*args, resume_path, identity={**identity, "changed": True}, config=config)
        raise AssertionError("mismatched provenance was accepted")
    except ValueError as exc:
        assert "mismatch" in str(exc)
    if kind == "predictor":
        h, actions = args[3], args[4]
        direct = full.predict(h, actions, batch_size=4)
        queried = resumed.predict(h, actions, actions[:, -1:, :], batch_size=4)[:, 0]
        np.testing.assert_array_equal(direct, queried)
        loaded = m.load_history(full_path, expected_identity=identity)
        np.testing.assert_array_equal(direct, loaded.predict(h, actions, batch_size=4))
        np.testing.assert_equal(loaded.predict(h[:, -1:], actions[:, -1:], batch_size=4).shape, direct.shape)
        delta = args[2] - args[0][:, -1]
        reference_scale = np.sqrt(delta.var(axis=0, ddof=1).mean())
        np.testing.assert_allclose(float(a["normalizers"]["output_scale"]), reference_scale, rtol=1e-6)
    else:
        direct = full.predict(args[2], batch_size=4)
        np.testing.assert_array_equal(direct, resumed.predict(args[2], batch_size=4))
        loaded = m.load_readout(full_path, expected_identity=identity)
        np.testing.assert_array_equal(direct, loaded.predict(args[2], batch_size=4))
    return dict(exact_resume=True, interrupted_step=7, scheduled_validation=[5, 10, 15, 20],
                selected_step=b["selected_step"], identity_rejection=True,
                inference_and_load=True, cumulative_time_preserved=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out).resolve()
    if not out.is_relative_to(Path(__file__).resolve().parents[1] / "outputs"):
        raise ValueError("test artifacts must remain under outputs/")
    m._gpu()
    out.mkdir(parents=True, exist_ok=True)
    result = dict(torch_version=torch.__version__, device=torch.cuda.get_device_name(),
                  architecture=architecture_check(), predictor=resume_check(out, "predictor"),
                  readout=resume_check(out, "readout"), passed=True)
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
