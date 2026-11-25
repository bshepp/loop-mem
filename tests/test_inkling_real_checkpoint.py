"""Per-expert decoding of the REAL Inkling 2 Mini checkpoint against transformers' own de-quantisation.

Stock transformers cannot be loaded whole on a 48 GB machine (it de-quantises all experts, about 53 GB), but its
de-quantisation step can be run on one layer at a time. This runs it on one NVFP4 layer and one MXFP8 layer of the
official file and requires every expert our store decodes to be bit-identical to the library's float32 result.

Slow (about a minute per layer, several GB of RAM) and needs the downloaded checkpoint plus the Inkling
environment; skipped otherwise. Run with: pytest -m needs_inkling_weights
"""

import numpy as np
import pytest
import torch

pytest.importorskip("transformers.models.inkling2_loop", reason="needs the Inkling environment (transformers >= 5.24)")

from safetensors import safe_open  # noqa: E402
from transformers.core_model_loading import Inkling2LoopDequantizeExperts, Interleave  # noqa: E402

from loopmem.hooks import inkling  # noqa: E402
from loopmem.hooks.inkling_packed import PackedExpertStore  # noqa: E402

pytestmark = pytest.mark.needs_inkling_weights

_SNAPSHOT = inkling.snapshot_dir()
if not list(_SNAPSHOT.glob("model-*.safetensors")):
    pytest.skip("Inkling 2 Mini checkpoint not in the local Hugging Face cache", allow_module_level=True)


class _Float32Target:
    """The library op asks the model only for the dtype of the parameter it is filling."""

    def get_parameter(self, name):
        return torch.zeros(1, dtype=torch.float32)


def _library_dequantise(path, layer: int, kind: str) -> torch.Tensor:
    base = f"model.llm.layers.{layer}.mlp.experts.{kind}_weight"
    patterns = [base, f"{base}_scale", f"{base}_amax", f"{base}_outer_scale_denominator"]
    with safe_open(str(path), framework="pt") as fh:
        present = set(fh.keys())
        tensors = {name: fh.get_tensor(name) for name in patterns if name in present}
    dense = Inkling2LoopDequantizeExperts().convert(
        tensors, source_patterns=patterns, target_patterns=["dense"], model=_Float32Target(), full_layer_name="dense"
    )["dense"]
    if kind == "w13":
        dense = Interleave(dim=1).convert({"dense": dense}, source_patterns=["dense"], target_patterns=["dense"])["dense"]
    return dense


@pytest.mark.parametrize("layer", [0, 23], ids=["nvfp4_layer0", "mxfp8_layer23"])
@pytest.mark.parametrize("kind", ["w13", "w2"])
def test_every_expert_of_a_real_layer_decodes_bit_identically_to_the_library(layer, kind):
    path = inkling.checkpoint_file(_SNAPSHOT)
    reference = _library_dequantise(path, layer, kind)
    assert reference.dtype == torch.float32
    assert reference.shape[0] == 128

    store = PackedExpertStore(path)
    decode = store.gate_up if kind == "w13" else store.down
    mismatched = [e for e in range(reference.shape[0]) if not np.array_equal(decode(layer, e), reference[e].numpy())]
    assert mismatched == []
