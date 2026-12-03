"""One pass more than trained, on a small untrained message-passing toy: the bookkeeping, not the finding."""

import json

import pytest
import torch

from loopmem.runs import toy_extra_pass as extra
from loopmem.toy.analysis import load
from loopmem.toy.loops import bind
from loopmem.toy.models import build_model
from loopmem.toy.train import TrainSpec, save_checkpoint


def checkpoint(tmp_path, variant: str, task: str = "par"):
    args = {"par": {"n_bits": 6}, "ptr": {"n_nodes": 5, "max_hops": 2, "n_queries": 2}}[task]
    spec = TrainSpec(
        id=f"{task}-msg-{variant}-s0", task=task, arch="msg", variant=variant, seed=0, task_args=args,
        model_args={"d_model": 16, "n_heads": 2}, n_fixed=3, n_min=1, n_max=5,
    )  # fmt: skip
    torch.manual_seed(0)
    path = tmp_path / f"{spec.id}.pt"
    save_checkpoint(path, build_model(spec.model_config()), spec, [])
    return path


@pytest.fixture(scope="module")
def reports(tmp_path_factory):
    folder = tmp_path_factory.mktemp("models")
    return {f"{task}-{variant}": extra.model_report(load(checkpoint(folder, variant, task)), n_prompts=64, seed=3) for variant in ("fixed", "sampled") for task in ("par", "ptr")}


def test_a_report_follows_the_run_to_two_passes_more_than_trained(reports, tmp_path):
    r = reports["par-fixed"]
    n = 3
    assert r["n"] == n and r["trained_passes"] == [3] and reports["par-sampled"]["trained_passes"] == [1, 5]
    assert len(r["accuracy_by_passes"]) == len(r["loss_by_passes"]) == n + 2 and len(r["relative_step"]) == n + 1
    assert r["prompts_reported_on"] == 32 and r["scored_positions"] == 6 and reports["ptr-fixed"]["scored_positions"] == 2
    # the accuracy with n passes is the model's own accuracy on those prompts
    loaded = load(checkpoint(tmp_path, "fixed"))
    batch = loaded.task.sample(64, extra.generator(3))
    with torch.no_grad():
        logits = loaded.model(batch.fields, n_passes=n).logits[32:]
        loop = bind(loaded.model, batch.fields, seed=3)
        states = loop.run(n + 2)
    assert r["accuracy_by_passes"][n - 1] == pytest.approx(float((logits.argmax(-1) == batch.targets[32:]).float().mean()), abs=1e-6)
    # the relative step is the median over prompts and positions
    step = (torch.linalg.vector_norm(states[n] - states[n - 1], dim=-1) / torch.linalg.vector_norm(states[n - 1], dim=-1))[32:].median()
    assert r["relative_step"][n - 1] == pytest.approx(float(step), rel=1e-5)
    # the probe's shares add up, and along the signature pass n - 1 is at 0 and pass n at 1
    for k, shares in r["pass_probe"]["placed"].items():
        assert len(shares) == n and sum(shares) == pytest.approx(1.0)
    assert r["pass_probe"]["share_of_pass_n_plus_1_put_before_n"] + r["pass_probe"]["share_of_pass_n_plus_1_put_at_n"] == pytest.approx(1.0)
    assert r["signature"]["along"][n - 2] == pytest.approx(0.0, abs=1e-9) and r["signature"]["along"][n - 1] == pytest.approx(1.0)
    assert r["signature"]["reversion"] == pytest.approx(1 - r["signature"]["along"][n])
    assert 1 <= r["state_of_pass_n_plus_1"]["nearest_pass"] <= n and len(r["state_of_pass_n_plus_1"]["cosine_with_pass"]) == n
    assert set(r["weight_on_block3_by_reading_pass"]) == {"2", "3", "4", "5"} and all(0 <= b <= 1 for b in r["weight_on_block3_by_reading_pass"]["4"])
    json.dumps(extra.rounded(r, 8))


def test_summary_counts_and_tables(reports):
    stored = {name: json.loads(json.dumps(extra.rounded(r, 8))) for name, r in reports.items()}
    summary = extra.summarise(stored)
    assert summary["fixed"] == 2 and summary["sampled"] == 2
    assert 0 <= summary["B1"]["fixed_with_a_drop_of_5_points_or_more"] <= 2 and set(summary["B3"]["reversion"]) == {r["id"] for r in reports.values()}
    assert summary["B4"]["median_reversion_fixed"] == pytest.approx((stored["par-fixed"]["signature"]["reversion"] + stored["ptr-fixed"]["signature"]["reversion"]) / 2, rel=1e-5)
    text = extra.tables(stored, summary)
    assert "| par-msg-fixed-s0 | 3 | 3 |" in text and "| par-msg-sampled-s0 | 1 to 5 | 3 |" in text and "## Against the predictions" in text and "nan" not in text.lower()
