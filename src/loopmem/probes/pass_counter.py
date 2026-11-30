"""Which pass a state came from: finding the directions that tell passes apart (plan revision, Phase 3 step 4).

One linear probe gives at most ``classes - 1`` directions, and removing them need not remove the information: a
variable can be written more than once. ``iterated_probe_subspace`` therefore repeats the fit on what is left
(iterative nullspace projection, Ravfogel et al. 2020) and reports held-out accuracy and the shuffled-label control
at every round. How many rounds it takes for the selectivity to go is itself a measurement: the number of
directions that carry the pass index linearly.

Fit and test sets must come from disjoint prompts (``split_by_prompt``).
"""

import random

import torch

from loopmem.interventions.subspace import orthonormalise, project
from loopmem.probes.linear import probe_selectivity


def split_by_prompt(prompt_ids: list[str], test_share: float, seed: int) -> tuple[list[str], list[str]]:
    """Fit and test prompt ids, whole prompts on one side. Depends only on the set of ids and the seed."""
    ordered = sorted(set(prompt_ids))
    test = set(random.Random(seed).sample(ordered, round(test_share * len(ordered))))
    return [i for i in ordered if i not in test], [i for i in ordered if i in test]


def class_mean_directions(x: torch.Tensor, y: torch.Tensor, n_classes: int) -> torch.Tensor:
    """Orthonormal basis of the differences between class means: at most ``n_classes - 1`` directions."""
    means = torch.stack([x[y == c].mean(dim=0) for c in range(n_classes)])
    return orthonormalise(means[1:] - means[0])


def iterated_probe_subspace(
    x_fit: torch.Tensor,
    y_fit: torch.Tensor,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    n_classes: int,
    rounds: int,
    generator: torch.Generator,
    **fit_args,
) -> dict:
    """Fit a probe, take the directions it reads, project them out of the data, and repeat.

    Returns ``rounds``: for each round the held-out accuracy, the shuffled-label control accuracy, their difference
    and the number of directions already removed when that round's probe was fitted; and ``bases``: the cumulative
    orthonormal basis after each round, ``bases[r]`` being what rounds 0..r found.
    """
    basis = x_fit.new_zeros(0, x_fit.shape[1])
    out_rounds, bases = [], []
    for _ in range(rounds):
        result = probe_selectivity(x_fit - project(x_fit, basis), y_fit, x_test - project(x_test, basis), y_test, n_classes, generator, **fit_args)
        probe = result.pop("probe")
        out_rounds.append({**result, "dimension_removed_before": basis.shape[0]})
        found = probe.subspace()
        basis = orthonormalise(torch.cat([basis, found - project(found, basis)]))
        bases.append(basis)
    return {"rounds": out_rounds, "bases": bases}


def rounds_needed(rounds: list[dict], selectivity_below: float) -> int | None:
    """How many rounds of directions had to be removed before a probe's selectivity fell below the value given;
    None if it never did in the rounds that were run."""
    for index, r in enumerate(rounds):
        if r["selectivity"] < selectivity_below:
            return index
    return None
