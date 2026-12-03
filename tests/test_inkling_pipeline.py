"""The Phase 3 entry points run in sequence on a tiny random model, through their config files, as they will be run
on the real one: capture -> tables -> pass counter -> subspace tests -> content probes -> transplant -> Jacobian
spectra. Only the model loader is replaced."""

import json

import pytest
import torch
import yaml

pytest.importorskip("transformers.models.inkling2_loop", reason="needs the Inkling environment (transformers >= 5.24)")

from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig  # noqa: E402
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM  # noqa: E402

from loopmem.runs import inkling_content, inkling_counter, inkling_jacobian, inkling_phase3, inkling_subspaces, inkling_summary, inkling_transplant  # noqa: E402

HIDDEN = 64
COUNTRIES = {"Aland": ["Ab", "Ac"], "Beland": ["Bb", "Bc"], "Celand": ["Cb", "Cc"]}


class WordTokenizer:
    """Every distinct word is a token; the first token of every prompt is a start token."""

    def __init__(self):
        self.ids: dict[str, int] = {}

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = [self.ids.setdefault(word, 2 + len(self.ids) % 110) for word in text.split()]
        return ([1] if add_special_tokens else []) + ids

    def decode(self, ids: list[int]) -> str:
        words = {v: k for k, v in self.ids.items()}
        return " ".join(words.get(i, "<s>") for i in ids)


def tiny_model():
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


def test_capture_tables_counter_and_content_probes_run_from_their_configs(tmp_path, monkeypatch):
    rows = []
    for country, cities in COUNTRIES.items():
        for city in cities:
            for relation in ("capital", "currency"):
                rows.append(
                    {"id": f"twohop-{len(rows):04d}", "category": "two_hop", "text": f"the {relation} of the land of {city} is", "answer": f" {country}x",
                     "meta": {"city": city, "bridge": country, "relation": relation}}
                )  # fmt: skip
    for i in range(8):
        a, b = 10 + 7 * i, 15 + 3 * i
        carries = [int(a % 10 + b % 10 >= 10), int(a // 10 + b // 10 + (a % 10 + b % 10 >= 10) >= 10)]
        rows.append({"id": f"arith-{i:04d}", "category": "arithmetic", "text": f"{a} + {b} =", "answer": f" {a + b}",
                     "meta": {"a": a, "b": b, "sum": a + b, "carries": carries, "longest_carry_chain": sum(carries)}})  # fmt: skip
    for i in range(4):
        rows.append({"id": f"prose-{i:04d}", "category": "prose", "text": " ".join(f"word{i}{j}" for j in range(5 + i)), "answer": None, "meta": {"source": "s"}})
    prompt_file = tmp_path / "prompts.jsonl"
    prompt_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    model, tokenizer = tiny_model(), WordTokenizer()
    loader = lambda cfg: (model, tokenizer, "tiny random model")  # noqa: E731
    monkeypatch.setattr(inkling_phase3, "load_model", loader)
    monkeypatch.setattr(inkling_counter, "load_model", loader)
    monkeypatch.setattr(inkling_subspaces, "load_model", loader)
    monkeypatch.setattr(inkling_transplant, "load_model", loader)
    monkeypatch.setattr(inkling_jacobian, "load_model", loader)

    run_cfg = {
        "run_id": "tiny_phase3", "output_dir": str(tmp_path / "run"), "threads": 2,
        "model": {"repo": "none", "revision": "none", "loader": "lazy", "slim_dir": "none", "dtype": "float32", "device": "cpu", "shipped_passes": 3},
        "prompts": {"file": str(prompt_file), "per_category": 18, "seed": 0, "max_tokens": 12},
        "capture": {"passes": 3, "coordinates": [5], "state_sample_rate": 1.0, "seed": 0},
        "necessity": {"mean_from_prompts": 6, "prompts_per_category": 1},
        "positions": {"controls": 2, "seed": 0},
        "depth_reference": True,
        "verify": True,
    }  # fmt: skip
    run_path = tmp_path / "run.yaml"
    run_path.write_text(yaml.safe_dump(run_cfg), encoding="utf-8")
    inkling_phase3.main(str(run_path))
    records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((tmp_path / "run" / "prompts").glob("*.json"))]
    assert len(records) == len(rows) == 24
    assert sum("necessity" in r for r in records) == 3 and sum("routing" in r for r in records) == 3  # one per category
    assert sum("positions" in r for r in records) == 3 and sum("depth_reference" in r for r in records) == 3
    arithmetic = next(r for r in records if "positions" in r and r["category"] == "arithmetic")
    assert set(arithmetic["positions"]) == {"first", "punctuation"}  # "+" and "=" are punctuation; nothing repeats
    assert max(r["library_forward_max_abs_logit_difference"] for r in records) < 1e-4
    assert json.loads((tmp_path / "run" / "manifest.json").read_text(encoding="utf-8"))["capture"]["coordinates"] == [5]
    inkling_phase3.main(str(run_path))  # a second call finds everything done and changes nothing
    assert len(list((tmp_path / "run" / "prompts").glob("*.json"))) == 24

    inkling_summary.main(str(tmp_path / "run"))
    tables = (tmp_path / "run" / "tables.md").read_text(encoding="utf-8")
    assert "24 of 24 prompts" in tables and "| 5 | block 3 after pass 3 |" in tables

    counter_cfg = {
        "run_id": "tiny_counter", "source_run": str(tmp_path / "run"), "output_dir": str(tmp_path / "counter"), "threads": 2,
        "probe": {"test_share": 0.3, "seed": 0, "l2": 1e-3, "rounds": 2},
        "replay": {"k": 2, "source": 1, "prompts": 2, "coordinates": [5], "seed": 0, "controls": 2},
    }  # fmt: skip
    counter_path = tmp_path / "counter.yaml"
    counter_path.write_text(yaml.safe_dump(counter_cfg), encoding="utf-8")
    inkling_counter.main(str(counter_path))
    manifest = json.loads((tmp_path / "counter" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["controls_per_subspace"] == 2 and manifest["frozen_controls_per_subspace"] == 20
    summary = json.loads((tmp_path / "counter" / "summary.json").read_text(encoding="utf-8"))
    assert summary["prompts"] == 2 and set(summary["subspaces"]) == {"class_means", "probe", "pass2_minus_pass1", "whole_state"}
    assert summary["subspaces"]["whole_state"]["state_likeness"]["candidate"] == pytest.approx(1.0, abs=1e-3)
    fit = json.loads((tmp_path / "counter" / "fit.json").read_text(encoding="utf-8"))
    assert len(fit["test_prompts"]) == round(0.3 * 24) and fit["positions"]["fit"] > 0

    subspace_cfg = {
        "run_id": "tiny_subspaces", "source_run": str(tmp_path / "run"), "output_dir": str(tmp_path / "subspaces"), "threads": 2,
        "candidates": {"counter_run": str(tmp_path / "counter"), "coordinates": [5], "readers": True, "gates": 3, "principal": 2, "input_principal": 2},
        "tests": {"ks": [1, 2], "swap": True, "prompts": 3, "seed": 0, "controls": 2},
    }  # fmt: skip
    subspace_path = tmp_path / "subspaces.yaml"
    subspace_path.write_text(yaml.safe_dump(subspace_cfg), encoding="utf-8")
    inkling_subspaces.main(str(subspace_path))
    manifest = json.loads((tmp_path / "subspaces" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["controls_per_subspace"] == 2 and manifest["frozen"] == {"random_controls_per_subspace": 20, "scratch_much_less_ratio": 0.05, "jacobian_near_unit_circle": 0.05}
    tested = json.loads((tmp_path / "subspaces" / "fit.json").read_text(encoding="utf-8"))
    assert tested["test_prompts"] == fit["test_prompts"] and tested["fit_prompts"] == fit["fit_prompts"]  # held out from the counter fit too
    found = json.loads((tmp_path / "subspaces" / "summary.json").read_text(encoding="utf-8"))
    names = {"counter_class_means", "counter_probe", "counter_pass2_minus_pass1", "coordinate_5", "reader_weights", "gate_inputs",
             "principal_directions", "input_principal_directions"}  # fmt: skip
    assert found["prompts"] == 3 and set(found["subspaces"]) == names
    assert all(set(s["verdict"]) == {"1_low_variance_in_input", "2_variance_appears_in_loop", "3_read_by_next_pass", "4_output_reads_much_less", "qualifies"}
               for s in found["subspaces"].values())  # fmt: skip
    records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((tmp_path / "subspaces" / "prompts").glob("*.json"))]
    assert len(records) == 3 and all(r["donor"] in fit["test_prompts"] and r["donor"] != r["id"] for r in records)
    text = (tmp_path / "subspaces" / "tables.md").read_text(encoding="utf-8")
    assert "## The four conditions" in text and "| reader_weights |" in text and "nan" not in text.lower()
    inkling_subspaces.main(str(subspace_path))  # a second call finds every prompt done
    assert len(list((tmp_path / "subspaces" / "prompts").glob("*.json"))) == 3

    content_cfg = {
        "run_id": "tiny_content", "source_run": str(tmp_path / "run"), "output_dir": str(tmp_path / "content"), "hidden_size": HIDDEN,
        "probe": {"test_share": 0.3, "seed": 0, "l2": 1e-3, "min_prompts": 8, "mlp": True, "mlp_steps": 20},
    }  # fmt: skip
    content_path = tmp_path / "content.yaml"
    content_path.write_text(yaml.safe_dump(content_cfg), encoding="utf-8")
    inkling_content.main(str(content_path))
    found = json.loads((tmp_path / "content" / "content.json").read_text(encoding="utf-8"))
    assert {(r["category"], r["label"]) for r in found} >= {("two_hop", "bridge_country"), ("two_hop", "relation"), ("arithmetic", "carry_out_of_digit_1")}
    assert {r["site"] for r in found} == {"prelude output", "state of pass 1", "state of pass 2", "state of pass 3"}
    assert all("mlp" in r for r in found)
    assert "bridge_country" in (tmp_path / "content" / "content.md").read_text(encoding="utf-8")

    transplant_cfg = {
        "run_id": "tiny_transplant", "source_run": str(tmp_path / "run"), "output_dir": str(tmp_path / "transplant"), "threads": 2,
        "probe": {"test_share": 0.3, "seed": 0},
        "values": [{"category": "two_hop", "label": "bridge_country"}, {"category": "arithmetic", "label": "carry_out_of_digit_1"}],
        "tests": {"ks": [1, 2], "receivers": 3, "seed": 0, "controls": 2},
    }  # fmt: skip
    transplant_path = tmp_path / "transplant.yaml"
    transplant_path.write_text(yaml.safe_dump(transplant_cfg), encoding="utf-8")
    inkling_transplant.main(str(transplant_path))
    fits = json.loads((tmp_path / "transplant" / "fit.json").read_text(encoding="utf-8"))
    assert set(fits) == {"two_hop.bridge_country", "arithmetic.carry_out_of_digit_1"}
    assert fits["two_hop.bridge_country"]["classes"] == 3 and fits["two_hop.bridge_country"]["dim"] == {"1": 2, "2": 2}
    by_id = {r["id"]: r for r in rows}
    assert len(fits["two_hop.bridge_country"]["pairs"]) == 3
    for receiver, donor in fits["two_hop.bridge_country"]["pairs"]:  # held-out cities, same relation, another country
        a, b = by_id[receiver]["meta"], by_id[donor]["meta"]
        assert a["relation"] == b["relation"] and a["bridge"] != b["bridge"]
    moved = json.loads((tmp_path / "transplant" / "summary.json").read_text(encoding="utf-8"))
    assert moved["two_hop.bridge_country"]["receivers"] == 3 and set(moved["two_hop.bridge_country"]["passes"]) == {"1", "2"}
    assert len(list((tmp_path / "transplant" / "prompts" / "two_hop.bridge_country").glob("*.json"))) == 3
    text = (tmp_path / "transplant" / "tables.md").read_text(encoding="utf-8")
    assert "| two_hop.bridge_country | 1 | donor's content | 2 | 3 |" in text and "| arithmetic.carry_out_of_digit_1 | 2 | mean content | 1 |" in text
    assert json.loads((tmp_path / "transplant" / "manifest.json").read_text(encoding="utf-8"))["frozen_controls_per_subspace"] == 20

    jacobian_cfg = {
        "run_id": "tiny_jacobian", "output_dir": str(tmp_path / "jacobian"), "threads": 2, "seed": 0, "passes": 3,
        "model": run_cfg["model"], "prompts": {"file": str(prompt_file), "per_category": 1, "seed": 0, "max_tokens": 6},
        "jacobian": {"k": 2, "ncv": 10, "tol": 1e-3, "maxiter": 5, "singular_k": 1, "singular_ncv": 4, "singular_maxiter": 5,
                     "positions": ["last"], "full_sequence_max_tokens": 5},
        "modes": {"eigenvalues": 1, "sizes": [0.001, 0.1]},
    }  # fmt: skip
    jacobian_path = tmp_path / "jacobian.yaml"
    jacobian_path.write_text(yaml.safe_dump(jacobian_cfg), encoding="utf-8")
    inkling_jacobian.main(str(jacobian_path))
    spectra = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((tmp_path / "jacobian" / "prompts").glob("*.json"))]
    assert {r["category"] for r in spectra} == {"arithmetic", "prose"}  # the two-hop prompts are longer than six tokens
    short = next(r for r in spectra if r["category"] == "arithmetic")  # "10 + 15 =" with the start token: five tokens
    assert "full_sequence" in short["operating_points"]["S1"] and set(short["mode_checks"]) == {"S1", "S2"}
    assert len(list((tmp_path / "jacobian" / "raw").glob("*.npz"))) == len(spectra)
    text = (tmp_path / "jacobian" / "tables.md").read_text(encoding="utf-8")
    assert "## Single maps" in text and "## Mode-wise check" in text and "whole sequence" in text
    assert json.loads((tmp_path / "jacobian" / "manifest.json").read_text(encoding="utf-8"))["near_unit_circle"] == 0.05
