"""Probing stored states for intermediate values: labels from the prompt records, splits, and a run folder in which
the value is written into the state of pass 2 onwards and nowhere before."""

import json

import numpy as np
import pytest
import torch

from loopmem.runs import inkling_content as content

HIDDEN = 12
COUNTRIES = [f"Country{i}" for i in range(6)]


def test_labels_come_from_the_ground_truth_recorded_with_each_prompt():
    arithmetic = {"category": "arithmetic", "meta": {"a": 1999, "b": 2, "sum": 2001, "carries": [1, 1, 1, 0], "longest_carry_chain": 3}}
    assert content.labels_for(arithmetic) == {"carry_out_of_digit_1": 1, "carry_out_of_digit_2": 1, "carry_out_of_digit_3": 1, "carry_out_of_digit_4": 0, "longest_carry_chain": 3}
    two_hop = {"category": "two_hop", "meta": {"city": "Lyon", "bridge": "France", "relation": "capital"}}
    assert content.labels_for(two_hop) == {"bridge_country": "France", "relation": "capital"}
    pointer = {"category": "pointer", "meta": {"start": "H", "hops": 3, "chain": ["H", "F", "E", "B"], "n_nodes": 6}}
    assert content.labels_for(pointer) == {"start_node": "H", "node_after_1_hop": "F", "node_after_2_hops": "E", "final_node": "B", "hops": 3}
    one_hop = {"category": "pointer", "meta": {"start": "H", "hops": 1, "chain": ["H", "F"], "n_nodes": 6}}
    assert content.labels_for(one_hop) == {"start_node": "H", "final_node": "F", "hops": 1}  # no intermediate node to ask for
    assert content.labels_for({"category": "prose", "meta": {"source": "x"}}) == {}


def test_two_hop_prompts_are_split_by_city_and_others_by_prompt():
    rows = [
        {"id": f"t{c}{city}{r}", "category": "two_hop", "meta": {"city": f"City{c}{city}", "bridge": COUNTRIES[c], "relation": r}}
        for c in range(6) for city in range(3) for r in ("capital", "currency")
    ]  # fmt: skip
    fit, test = content.split(rows, test_share=0.3, seed=0)
    cities = lambda ids: {r["meta"]["city"] for r in rows if r["id"] in ids}  # noqa: E731
    assert not cities(fit) & cities(test) and set(fit) | set(test) == {r["id"] for r in rows}
    assert {r["meta"]["bridge"] for r in rows if r["id"] in test} == set(COUNTRIES)  # one city of every country is held out
    assert len(test) == 12
    others = [{"id": f"a{i}", "category": "arithmetic", "meta": {}} for i in range(20)]
    fit, test = content.split(others, test_share=0.3, seed=0)
    assert len(test) == 6 and not set(fit) & set(test)
    assert (fit, test) == content.split(list(reversed(others)), test_share=0.3, seed=0)


@pytest.fixture()
def run_folder(tmp_path):
    """Six countries, three cities each, two relations, eight prompts of each kind. The country is written into
    block 3 of the last position from pass 2 on; the city into the prelude output; nothing into pass 1."""
    g = torch.Generator().manual_seed(0)
    code = 4.0 * torch.randn(len(COUNTRIES), HIDDEN, generator=g)
    (tmp_path / "raw").mkdir()
    (tmp_path / "prompts").mkdir()
    rows = []
    for c, country in enumerate(COUNTRIES):
        for city in range(3):
            for relation in ("capital", "currency"):
                for copy in range(8):
                    prompt_id = f"twohop-{len(rows):04d}"
                    rows.append({"id": prompt_id, "category": "two_hop", "text": "x", "answer": " y", "meta": {"city": f"City{c}-{city}", "bridge": country, "relation": relation}})
                    positions = 3 + (copy % 2)
                    states = torch.randn(3, positions, 2 * HIDDEN, generator=g)
                    states[1:, -1, HIDDEN:] += code[c]  # passes 2 and 3, last position, block 3
                    b1 = torch.randn(positions, HIDDEN, generator=g)
                    np.savez(tmp_path / "raw" / f"{prompt_id}.npz", **{"sample/positions": np.arange(positions), "sample/states": states.numpy(), "sample/b1": b1.numpy()})
                    (tmp_path / "prompts" / f"{prompt_id}.json").write_text(json.dumps({"id": prompt_id, "category": "two_hop", "n_tokens": positions}), encoding="utf-8")
    prompt_file = tmp_path / "prompts.jsonl"
    prompt_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return tmp_path, prompt_file


def test_a_value_written_from_pass_two_on_is_found_there_and_not_before(run_folder):
    folder, prompt_file = run_folder
    cfg = {"test_share": 0.3, "seed": 0, "l2": 1e-3, "min_prompts": 20, "mlp": False}
    rows = content.probe_run(folder, prompt_file, HIDDEN, cfg, decodable=0.5)
    by = {(r["label"], r["site"]): r for r in rows if r["category"] == "two_hop"}
    assert {site for _, site in by} == {"prelude output", "state of pass 1", "state of pass 2", "state of pass 3"}
    for site in ("state of pass 2", "state of pass 3"):
        row = by[("bridge_country", site)]
        assert row["linear"]["accuracy"] > 0.9 and row["linear"]["selectivity"] > 0.6 and row["decodable"] is True
        assert row["classes"] == 6 and row["chance"] == pytest.approx(1 / 6) and row["test_prompts"] == 6 * 2 * 8
    for site in ("prelude output", "state of pass 1"):
        row = by[("bridge_country", site)]
        assert row["linear"]["accuracy"] < 0.4 and row["decodable"] is False
    assert by[("relation", "state of pass 3")]["decodable"] is False  # the relation was never written into these states
    text = content.table(rows)
    assert "bridge_country" in text and "state of pass 2" in text
    json.dumps(rows)


def test_labels_with_too_few_prompts_or_one_class_are_left_out(run_folder):
    folder, prompt_file = run_folder
    cfg = {"test_share": 0.3, "seed": 0, "l2": 1e-3, "min_prompts": 10_000, "mlp": False}
    assert content.probe_run(folder, prompt_file, HIDDEN, cfg, decodable=0.5) == []
