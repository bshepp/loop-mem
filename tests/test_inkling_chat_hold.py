"""Decoding with the step-by-step driver, unedited and with the counter edit, on a tiny random model."""

import json

import numpy as np
import pytest
import torch

pytest.importorskip("transformers.models.inkling2_loop", reason="needs the Inkling environment (transformers >= 5.24)")

from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig  # noqa: E402
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM  # noqa: E402

from loopmem.interventions.subspace import orthonormalise  # noqa: E402
from loopmem.runs import inkling_answers as answers  # noqa: E402
from loopmem.runs import inkling_chat_hold as hold  # noqa: E402

HIDDEN = 64


@pytest.fixture(scope="module")
def model():
    config = Inkling2LoopTextConfig(
        vocab_size=128, unpadded_vocab_size=120, hidden_size=HIDDEN, num_hidden_layers=8,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        swa_num_attention_heads=4, swa_num_key_value_heads=2, swa_head_dim=16,
        sliding_window_size=8, d_rel=4, rel_extent=16, max_position_embeddings=64,
        layer_types=["hybrid_sliding", "hybrid"] * 4, n_layers_per_attn_res_block=2,
        moe_intermediate_size=32, n_routed_experts=4, num_experts_per_tok=2,
        loop_layer_index_start=2, loop_layer_index_end=6, loop_num_passes=3, loop_gate_rank=8,
        eos_token_id=1,
    )  # fmt: skip
    torch.manual_seed(0)
    model = Inkling2LoopForCausalLM(config).eval().requires_grad_(False)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "message" in name:
                param.normal_(std=0.3)
    return model


def subspace(k: int, seed: int) -> torch.Tensor:
    return orthonormalise(torch.randn(k, 2 * HIDDEN, generator=torch.Generator().manual_seed(seed)))


def test_decoding_with_the_driver_and_with_an_edit(model):
    batch = [[5, 17, 99, 3, 42, 8, 61, 23, 77], [8, 61, 23, 77, 31, 12, 9, 40, 2]]
    ids = torch.tensor(batch)
    for passes in (1, 2, 4):
        assert hold.decode(model, ids, passes, 6) == answers.write(model, batch, passes, 6)  # unedited: the library's own decoding
    model.config.loop_num_passes = 3
    basis, means = subspace(2, 1), 3 * torch.randn(3, 2 * HIDDEN, generator=torch.Generator().manual_seed(2))
    plain = hold.decode(model, ids, 4, 6)
    assert hold.decode(model, ids, 4, 6, {"k": 3, "from_state": 3}, basis, means) == plain  # its own content: no edit
    wide = orthonormalise(torch.randn(100, 2 * HIDDEN, generator=torch.Generator().manual_seed(3)))
    edited = [hold.decode(model, ids, 4, 6, edit, wide, means) for edit in ({"k": 3, "from_state": 2}, {"k": 3, "from_mean": 2}, {"k": 1, "from_mean": 3})]
    assert any(e != plain for e in edited) and all(len(e) == 2 and len(e[0]) == 6 for e in edited)
    runs = hold.runs_of([{"name": "a", "passes": 3}, {"name": "b", "passes": 4, "edit": {"k": 3, "from_state": 2}}], 2)
    assert [r["name"] for r in runs] == ["a", "b", "b: control 0", "b: control 1"] and runs[2]["of"] == "b" and runs[0]["control"] is None


def test_the_run_from_a_config(model, tmp_path, monkeypatch):
    import yaml

    from tests.test_inkling_answers_precision import Chat

    class Plain(Chat):
        def decode(self, tokens):
            return " ".join(str(t) for t in tokens)

    rows = [{"id": f"q{i}", "category": ["arithmetic", "pointer-1", "pointer-3"][i % 3], "question": " ".join(str(5 + i + j) for j in range(6 + i % 2)), "answer": str(20 + i)} for i in range(6)]
    (tmp_path / "questions.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    fit = tmp_path / "fit"
    fit.mkdir()
    arrays = {"means": torch.randn(3, 2 * HIDDEN).numpy(), "candidate/class_means": subspace(2, 1).numpy()}
    arrays.update({f"control/state{s}/class_means/{i}": subspace(2, 10 * s + i).numpy() for s in (2, 3) for i in range(2)})
    np.savez(fit / "fit.npz", **arrays)
    (fit / "fit.json").write_text(json.dumps({"git_commit": "x"}), encoding="utf-8")
    out = tmp_path / "out"
    conditions = [{"name": "3 passes", "passes": 3}, {"name": "4 passes, told last", "passes": 4, "edit": {"k": 3, "from_state": 2}}, {"name": "2 passes, told last", "passes": 2, "edit": {"k": 1, "from_mean": 2}}]
    (tmp_path / "run.yaml").write_text(yaml.safe_dump({
        "run_id": "tiny", "output_dir": str(out), "model": {"repo": "tiny", "shipped_passes": 3},
        "hold": {"counter_fit": str(fit), "candidate": "class_means", "questions_file": str(tmp_path / "questions.jsonl"), "categories": ["arithmetic", "pointer-1"],
                 "conditions": conditions, "controls": 2, "new_tokens": 3, "batch_size": 4},
    }), encoding="utf-8")  # fmt: skip
    monkeypatch.setattr(hold, "load_model", lambda cfg: (model, Plain(), "tiny"))
    hold.main(str(tmp_path / "run.yaml"))
    lines = [json.loads(x) for x in (out / "answers.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 4 and set(lines[0]["runs"]) == {"3 passes", "4 passes, told last", "4 passes, told last: control 0", "4 passes, told last: control 1", "2 passes, told last", "2 passes, told last: control 0", "2 passes, told last: control 1"}
    ids = answers.chat_prompts(str(tmp_path / "questions.jsonl"), Plain())[0]["input_ids"]
    assert lines[0]["runs"]["3 passes"]["written"] == " ".join(str(x) for x in answers.write(model, [ids], 3, 3)[0])
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["questions"] == 4 and summary["by_kind"] == {"arithmetic": 2, "pointer-1": 2} and summary["runs"]["4 passes, told last: control 1"]["of"] == "4 passes, told last"
    text = (out / "tables.md").read_text(encoding="utf-8")
    assert "EXTRAPOLATION" in text and "its controls" in text and "control 0" not in text and "nan" not in text.lower()
