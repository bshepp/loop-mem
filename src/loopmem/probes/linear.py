"""Linear probes with a shuffled-label control.

A probe is multinomial logistic regression on standardised states. *Selectivity* is held-out accuracy minus the
held-out accuracy of the same probe fitted to shuffled labels (after Hewitt and Liang, as used in arXiv 2610.24135):
it is high only when the state carries the variable, not when the probe is merely expressive. Fit and test sets must
come from disjoint prompts; that is the caller's job.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from loopmem.interventions.subspace import orthonormalise


@dataclass
class LinearProbe:
    weight: torch.Tensor  # [classes, dim], applied to standardised inputs
    bias: torch.Tensor  # [classes]
    mean: torch.Tensor  # [dim]
    scale: torch.Tensor  # [dim]

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self.mean) / self.scale) @ self.weight.T + self.bias

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        return self.logits(x).argmax(dim=-1)

    def accuracy(self, x: torch.Tensor, y: torch.Tensor) -> float:
        return float((self.predict(x) == y).float().mean())

    def subspace(self) -> torch.Tensor:
        """Orthonormal basis, in state coordinates, of the directions the probe reads: at most ``classes - 1`` of them."""
        directions = (self.weight - self.weight.mean(dim=0)) / self.scale
        return orthonormalise(directions)


def fit_probe(x: torch.Tensor, y: torch.Tensor, n_classes: int, *, l2: float = 1e-3, steps: int = 200) -> LinearProbe:
    """Fit by full-batch L-BFGS. ``l2`` is the weight penalty on standardised inputs."""
    x = x.detach()
    mean, scale = x.mean(dim=0), x.std(dim=0).clamp_min(1e-6)
    z = (x - mean) / scale
    weight = torch.zeros(n_classes, x.shape[1], dtype=x.dtype, device=x.device, requires_grad=True)
    bias = torch.zeros(n_classes, dtype=x.dtype, device=x.device, requires_grad=True)
    optimiser = torch.optim.LBFGS([weight, bias], max_iter=steps, line_search_fn="strong_wolfe", tolerance_grad=1e-6)

    def closure():
        optimiser.zero_grad()
        loss = F.cross_entropy(z @ weight.T + bias, y) + l2 * weight.pow(2).sum()
        loss.backward()
        return loss

    optimiser.step(closure)
    return LinearProbe(weight.detach(), bias.detach(), mean, scale)


def probe_selectivity(
    x_fit: torch.Tensor,
    y_fit: torch.Tensor,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    n_classes: int,
    generator: torch.Generator,
    **fit_args,
) -> dict:
    """Accuracy, shuffled-label control accuracy and their difference, on the held-out set."""
    probe = fit_probe(x_fit, y_fit, n_classes, **fit_args)
    shuffled = y_fit[torch.randperm(y_fit.shape[0], generator=generator).to(y_fit.device)]
    control = fit_probe(x_fit, shuffled, n_classes, **fit_args)
    accuracy, control_accuracy = probe.accuracy(x_test, y_test), control.accuracy(x_test, y_test)
    return {"accuracy": accuracy, "control_accuracy": control_accuracy, "selectivity": accuracy - control_accuracy, "probe": probe}
