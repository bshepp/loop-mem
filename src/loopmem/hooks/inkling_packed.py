"""Decode Inkling's packed expert weights one expert at a time.

The official Inkling 2 checkpoints store expert weights in the precision they were trained in: NVFP4 for layers
0-19 and MXFP8 for layers 20-23. Stock transformers de-quantises all of them at load (about 53 GB in bf16). Decoding
only the experts a forward pass selects keeps the footprint near the 20 GB checkpoint and gives the exact float32
value each stored weight encodes. The arithmetic follows transformers' ``Inkling2LoopDequantizeExperts`` step for
step, in float32, so the two agree bit for bit. See NOTES/architecture_inkling.md section 6.
"""

import json
import struct
import threading
from collections import OrderedDict
from pathlib import Path

import numpy as np

E2M1_VALUES = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32
)
# byte -> (value of low nibble, value of high nibble): the low nibble holds the even-indexed element
_BYTE_TO_PAIR = np.stack([E2M1_VALUES[np.arange(256) & 0xF], E2M1_VALUES[np.arange(256) >> 4]], axis=-1)


def e4m3_table() -> np.ndarray:
    """Value of every FP8 E4M3 bit pattern (1 sign, 4 exponent with bias 7, 3 mantissa bits; no infinities)."""
    byte = np.arange(256)
    sign = np.where(byte >> 7, -1.0, 1.0)
    exponent = (byte >> 3) & 0xF
    mantissa = byte & 0x7
    normal = (1.0 + mantissa / 8.0) * 2.0 ** (exponent - 7.0)
    subnormal = (mantissa / 8.0) * 2.0**-6
    values = sign * np.where(exponent == 0, subnormal, normal)
    values[[0x7F, 0xFF]] = np.nan
    return values.astype(np.float32)


_E4M3 = e4m3_table()


def decode_nvfp4(codes: np.ndarray, scale: np.ndarray, factor: float) -> np.ndarray:
    """NVFP4 rows to float32.

    ``codes``: uint8 ``[rows, cols / 2]``, two E2M1 codes per byte. ``scale``: FP8 bytes ``[rows, cols / 16]``, one
    per block of 16 values. ``factor``: the expert's ``amax / outer_scale_denominator`` (a float32 quotient).
    """
    rows = codes.shape[0]
    values = _BYTE_TO_PAIR[codes].reshape(rows, scale.shape[1], 16)
    values = values * _E4M3[scale][..., None]
    return (values * np.float32(factor)).reshape(rows, -1)


def decode_mxfp8(weight: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """MXFP8 rows to float32. ``weight``: FP8 bytes ``[rows, cols]``; ``scale``: uint8 exponents ``[rows, cols / 32]``."""
    rows = weight.shape[0]
    values = _E4M3[weight].reshape(rows, scale.shape[1], 32)
    values = values * np.exp2(scale.astype(np.float32) - np.float32(127.0))[..., None]
    return values.reshape(rows, -1)


def deinterleave_rows(w13: np.ndarray) -> np.ndarray:
    """Checkpoint order (gate, up, gate, up, ...) to model order (all gate rows, then all up rows)."""
    rows, cols = w13.shape
    return w13.reshape(rows // 2, 2, cols).transpose(1, 0, 2).reshape(rows, cols)


class PackedExpertStore:
    """Memory-mapped access to the packed expert tensors of an original-format Inkling 2 safetensors file.

    Nothing is read until an expert is asked for; each request decodes that one expert's matrix to float32. A layer
    is treated as NVFP4 if it has ``*_amax`` tensors and as MXFP8 otherwise, the same rule transformers uses.

    With ``cache_bytes`` above zero, decoded matrices are kept up to that many bytes and the one used longest ago
    is dropped first. Decoding is the slow step (about 0.2 s per expert of the full-size model), and the passes of a
    loop and repeated runs on one prompt select mostly the same experts. Cached arrays are handed out as they are:
    callers must not write to them. Safe to call from several threads.
    """

    def __init__(self, path: Path, layer_prefix: str = "model.llm.layers", cache_bytes: int = 0):
        self.path = Path(path)
        self.layer_prefix = layer_prefix
        self.cache_budget = int(cache_bytes)
        self._cache: OrderedDict = OrderedDict()
        self._cache_bytes = 0
        self._hits = self._misses = 0
        self._lock = threading.Lock()
        with open(self.path, "rb") as fh:
            (header_len,) = struct.unpack("<Q", fh.read(8))
            header = json.loads(fh.read(header_len))
        header.pop("__metadata__", None)
        self._entries = header
        self._data = np.memmap(self.path, dtype=np.uint8, mode="r", offset=8 + header_len)

    def _bytes(self, name: str) -> np.ndarray:
        start, end = self._entries[name]["data_offsets"]
        return self._data[start:end]

    def _expert_rows(self, name: str, expert: int) -> np.ndarray:
        """One expert's slice of a one-byte-per-element tensor shaped ``[experts, rows, cols]``."""
        _, rows, cols = self._entries[name]["shape"]
        start = expert * rows * cols
        return np.asarray(self._bytes(name)[start : start + rows * cols]).reshape(rows, cols)

    def _float32(self, name: str) -> np.ndarray:
        return np.frombuffer(np.asarray(self._bytes(name)).tobytes(), dtype="<f4")

    def _decode(self, layer: int, kind: str, expert: int) -> np.ndarray:
        base = f"{self.layer_prefix}.{layer}.mlp.experts.{kind}_weight"
        weight = self._expert_rows(base, expert)
        scale = self._expert_rows(f"{base}_scale", expert)
        if f"{base}_amax" in self._entries:
            amax = self._float32(f"{base}_amax")[expert]
            denominator = self._float32(f"{base}_outer_scale_denominator")[0]
            return decode_nvfp4(weight, scale, factor=amax / denominator)
        return decode_mxfp8(weight, scale)

    def _cached(self, key: tuple, decode) -> np.ndarray:
        if not self.cache_budget:
            return decode()
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                self._hits += 1
                return self._cache[key]
            self._misses += 1
        value = decode()  # outside the lock: several experts are decoded at once
        with self._lock:
            if key not in self._cache and value.nbytes <= self.cache_budget:
                self._cache[key] = value
                self._cache_bytes += value.nbytes
                while self._cache_bytes > self.cache_budget:
                    _, dropped = self._cache.popitem(last=False)
                    self._cache_bytes -= dropped.nbytes
        return value

    def cache_statistics(self) -> dict:
        with self._lock:
            return {"hits": self._hits, "misses": self._misses, "held": len(self._cache), "bytes": self._cache_bytes, "budget": self.cache_budget}

    def gate_up(self, layer: int, expert: int) -> np.ndarray:
        """``[2 * intermediate, hidden]`` in model order: gate rows, then up rows."""
        return self._cached((layer, "w13", expert), lambda: deinterleave_rows(self._decode(layer, "w13", expert)))

    def down(self, layer: int, expert: int) -> np.ndarray:
        """``[hidden, intermediate]``."""
        return self._cached((layer, "w2", expert), lambda: self._decode(layer, "w2", expert))
