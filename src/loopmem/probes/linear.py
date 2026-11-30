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


def _fit_mlp(x: torch.Tensor, y: torch.Tensor, n_classes: int, hidden: int, steps: int, lr: float, weight_decay: float, seed: int):
    """One-hidden-layer classifier on standardised inputs, full-batch AdamW. Returns a function ``x -> predicted class``."""
    x = x.detach().float()
    mean, scale = x.mean(dim=0), x.std(dim=0).clamp_min(1e-6)
    z = (x - mean) / scale
    generator = torch.Generator().manual_seed(seed)
    first = torch.nn.Linear(x.shape[1], hidden)
    second = torch.nn.Linear(hidden, n_classes)
    with torch.no_grad():
        for layer in (first, second):
            layer.weight.copy_(torch.randn(layer.weight.shape, generator=generator) / layer.weight.shape[1] ** 0.5)
            layer.bias.zero_()
    net = torch.nn.Sequential(first, torch.nn.GELU(), second)
    optimiser = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    with torch.enable_grad():
        for _ in range(steps):
            optimiser.zero_grad()
            F.cross_entropy(net(z), y).backward()
            optimiser.step()

    @torch.no_grad()
    def predict(inputs: torch.Tensor) -> torch.Tensor:
        return net((inputs.detach().float() - mean) / scale).argmax(dim=-1)

    return predict


def mlp_probe_selectivity(
    x_fit: torch.Tensor,
    y_fit: torch.Tensor,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    n_classes: int,
    generator: torch.Generator,
    *,
    seed: int = 0,
    hidden: int = 128,
    steps: int = 400,
    lr: float = 3e-3,
    weight_decay: float = 1e-2,
) -> dict:
    """The same three numbers as ``probe_selectivity`` for a small non-linear probe.

    A linear probe misses a value that is present but read out non-linearly by the model's own output layers. A
    probe with one hidden layer can find it; the shuffled-label control is what keeps that extra capacity honest.
    """
    args = (n_classes, hidden, steps, lr, weight_decay, seed)
    shuffled = y_fit[torch.randperm(y_fit.shape[0], generator=generator).to(y_fit.device)]
    accuracy = float((_fit_mlp(x_fit, y_fit, *args)(x_test) == y_test).float().mean())
    control_accuracy = float((_fit_mlp(x_fit, shuffled, *args)(x_test) == y_test).float().mean())
    return {"accuracy": accuracy, "control_accuracy": control_accuracy, "selectivity": accuracy - control_accuracy}
