"""The Phase 5 training config: one spec per arm and seed, with what each arm changes."""

from pathlib import Path

import yaml

from loopmem.runs import toy_phase5_train as p5


def test_the_config_builds_one_spec_per_arm_and_seed():
    cfg = yaml.safe_load(Path("configs/phase5_toy_train.yaml").read_text(encoding="utf-8"))
    specs = {s.id: s for s in p5.build_specs(cfg)}
    assert len(specs) == 2 * len(cfg["arms"]) == 24
    tuned = specs["ptr-msg-ftreg8S-loop-s1"]
    assert tuned.init_from == "results/phase1/models/ptr-msg-fixed-s1.pt" and tuned.trainable == "loop" and tuned.variant == "sampled"
    assert tuned.steps == 6000 and tuned.lr == 3e-4 and tuned.model_args == {"d_model": 64, "n_heads": 4, "outer_attention": False, "core_attention": "last", "register": 8}
    scratch = specs["ptr-msg-carry-fixed-s0"]
    assert scratch.init_from == "" and scratch.trainable == "all" and scratch.steps == 12000 and scratch.lr == 1e-3 and scratch.model_args["carry"] is True
    assert specs["ptr-msg-ftS12-loop-s0"].n_max == 12 and specs["ptr-msg-ftS-loop-s0"].n_max == 6
    assert scratch.model_config().carry and tuned.model_config().register == 8 and specs["ptr-msg-reg16-fixed-s0"].model_config().register == 16
    for spec in specs.values():  # the task and the model are those of the Phase 1 baselines
        assert spec.task == "ptr" and spec.arch == "msg" and spec.task_args == {"n_nodes": 10, "max_hops": 4, "n_queries": 4} and spec.n_fixed == 4
        assert not spec.init_from or Path(spec.init_from).name.startswith("ptr-msg-fixed-s")
    order = sorted(specs.values(), key=lambda s: (not s.init_from, -p5.cost(s)))
    assert all(s.init_from for s in order[:12]) and not any(s.init_from for s in order[12:])
