"""Freeze ``thresholds.yaml`` from the Phase 1 fit report.

    uv run python -m loopmem.runs.freeze_thresholds results/phase1/thresholds_fit.json <much_less ratio>

Copies the fitted numbers into the file, marks it frozen with the date and the commit the fit was made at, and keeps
the selection rule in place. It refuses to touch a file that is already frozen: after the freeze, a change is a
decision to record in ``NOTES/decisions.md`` and to make by hand (LOOPMEM.md section 4).
"""

import hashlib
import json
import sys
import time
from pathlib import Path

import yaml

from loopmem.metrics.classify import Thresholds
from loopmem.runs.common import git_commit


def freeze(target: Path, fit_report: Path, commit: str, date: str, much_less: float) -> None:
    text = Path(target).read_text(encoding="utf-8")
    data = yaml.safe_load(text)
    if data.get("status") == "frozen":
        raise RuntimeError(f"{target} is already frozen (at {data.get('frozen_at_commit')}); changes are made by hand and recorded")
    fit = json.loads(Path(fit_report).read_text(encoding="utf-8"))
    chosen = Thresholds(**fit["thresholds"])  # fails loudly if the report and the classifier disagree on the fields
    rule = data["selection_rule"]["trajectory_classes"]["fixed_in_advance"]

    block = {
        "thresholds": fit["thresholds"],
        "other_frozen_values": {
            "twin_rel_eps": rule["twin_rel_eps"],
            "chaos_saturation": rule["chaos_saturation"],
            "probe_decodable_selectivity": 0.5,
            "random_controls_per_subspace": 20,
            "scratch_much_less_ratio": much_less,
            "jacobian_near_unit_circle": 0.05,
        },
        "fit": {
            "report": Path(fit_report).as_posix(),
            "report_sha256": hashlib.sha256(Path(fit_report).read_bytes()).hexdigest(),
            "fit_score": fit["fit_score"],
            "held_out_score": fit["held_out_score"],
            "fitted_at_commit": fit["git_commit"],
        },
    }
    replacements = [
        ("status: unset\n", "status: frozen\n"),
        ("frozen_at_commit: null\n", f"frozen_at_commit: {commit}\nfrozen_on: {date}\n"),
        ("\nthresholds: {}\n", "\n" + yaml.safe_dump(block, sort_keys=False)),
    ]
    for old, new in replacements:
        if text.count(old) != 1:
            raise RuntimeError(f"expected exactly one {old!r} in {target}")
        text = text.replace(old, new)
    not_set = [line for line in text.splitlines() if line.startswith("# STATUS: NOT SET")]
    if len(not_set) != 1:
        raise RuntimeError("expected one status comment line")
    text = text.replace(
        not_set[0],
        f"# STATUS: FROZEN on {date}. The numbers under `thresholds` were chosen by the selection rule below, which was\n"
        "# fixed before any toy-model data existed. Do not edit them; see the protocol.",
    )
    assert chosen == Thresholds(**yaml.safe_load(text)["thresholds"])
    Path(target).write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    freeze(Path("thresholds.yaml"), Path(sys.argv[1]), commit=git_commit(), date=time.strftime("%Y-%m-%d"), much_less=float(sys.argv[2]))
    print("thresholds.yaml frozen")
