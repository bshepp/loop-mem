"""Decoding Inkling's packed expert weights (NVFP4 and MXFP8) one expert at a time.

Layout, from transformers' ``Inkling2LoopDequantizeExperts`` (see NOTES/architecture_inkling.md section 6):
NVFP4 stores two 4-bit E2M1 codes per byte, low nibble first, one FP8 (E4M3) scale per 16 values and one float
factor per expert; MXFP8 stores FP8 (E4M3) values with one power-of-two scale ``2 ** (s - 127)`` per 32 values.
Expected values below are worked by hand from those definitions.
"""

import numpy as np
import pytest

from loopmem.hooks.inkling_packed import decode_mxfp8, decode_nvfp4, deinterleave_rows, e4m3_table

E4M3_ONE, E4M3_TWO, E4M3_HALF = 0x38, 0x40, 0x30  # sign 0 | exponent (bias 7) | mantissa 000


def test_e4m3_table_decodes_sign_exponent_and_mantissa():
    table = e4m3_table()
    assert table.shape == (256,)
    assert table[E4M3_ONE] == 1.0
    assert table[E4M3_TWO] == 2.0
    assert table[E4M3_HALF] == 0.5
    assert table[0x3C] == 1.5  # mantissa 100 -> 1 + 4/8
    assert table[0xB8] == -1.0  # sign bit
    assert table[0x00] == 0.0
    assert table[0x01] == pytest.approx(2.0**-9)  # smallest subnormal: (1/8) * 2**-6
    assert table[0x7E] == 448.0  # largest finite value: 1.75 * 2**8


def test_nvfp4_reads_the_low_nibble_first_and_maps_codes_to_e2m1_values():
    # Sixteen codes 0..15 in order: byte k holds code 2k in its low nibble and 2k+1 in its high nibble.
    codes = np.array([[0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE]], dtype=np.uint8)
    scale = np.array([[E4M3_ONE]], dtype=np.uint8)
    out = decode_nvfp4(codes, scale, factor=1.0)
    assert out.dtype == np.float32
    assert out.tolist() == [[0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]]


def test_nvfp4_applies_one_block_scale_per_sixteen_values_and_the_expert_factor():
    # Two blocks of 16 values, every code = 2 (value 1.0); block scales 2.0 and 0.5; expert factor 3.0.
    codes = np.full((1, 16), 0x22, dtype=np.uint8)
    scale = np.array([[E4M3_TWO, E4M3_HALF]], dtype=np.uint8)
    out = decode_nvfp4(codes, scale, factor=3.0)
    assert out.shape == (1, 32)
    assert out[0, :16].tolist() == [6.0] * 16
    assert out[0, 16:].tolist() == [1.5] * 16


def test_mxfp8_scales_each_block_of_thirty_two_values_by_a_power_of_two():
    weight = np.full((1, 64), E4M3_ONE, dtype=np.uint8)
    weight[0, 0] = 0x3C  # 1.5
    scale = np.array([[128, 126]], dtype=np.uint8)  # 2**1 and 2**-1
    out = decode_mxfp8(weight, scale)
    assert out.dtype == np.float32
    assert out[0, 0] == 3.0
    assert out[0, 1:32].tolist() == [2.0] * 31
    assert out[0, 32:].tolist() == [0.5] * 32


def test_deinterleave_rows_puts_even_rows_first_then_odd_rows():
    # Checkpoint rows alternate gate, up, gate, up; the model wants all gate rows, then all up rows.
    w13 = np.array([[0.0], [10.0], [1.0], [11.0], [2.0], [12.0]], dtype=np.float32)
    assert deinterleave_rows(w13)[:, 0].tolist() == [0.0, 1.0, 2.0, 10.0, 11.0, 12.0]


# --- reading experts out of a checkpoint file ----------------------------------------------------------------


def _write_checkpoint(path):
    """A two-layer original-format file: layer 0 is NVFP4 (has amax), layer 1 is MXFP8 (no amax); 2 experts each."""
    from safetensors.numpy import save_file

    p0, p1 = "model.llm.layers.0.mlp.experts", "model.llm.layers.1.mlp.experts"
    # Layer 0: hidden 16, intermediate 16. Every code is 2 (value 1.0); even rows have block scale 1, odd rows 2.
    w13_scale0 = np.where(np.arange(32)[None, :, None] % 2 == 0, E4M3_ONE, E4M3_TWO).astype(np.uint8)
    tensors = {
        f"{p0}.w13_weight": np.full((2, 32, 8), 0x22, dtype=np.uint8),
        f"{p0}.w13_weight_scale": np.broadcast_to(w13_scale0, (2, 32, 1)).copy(),
        f"{p0}.w13_weight_amax": np.array([2.0, 6.0], dtype=np.float32),
        f"{p0}.w13_weight_outer_scale_denominator": np.array([2.0], dtype=np.float32),
        f"{p0}.w2_weight": np.full((2, 16, 8), 0x33, dtype=np.uint8),  # code 3 = 1.5
        f"{p0}.w2_weight_scale": np.full((2, 16, 1), E4M3_ONE, dtype=np.uint8),
        f"{p0}.w2_weight_amax": np.array([2.0, 6.0], dtype=np.float32),
        f"{p0}.w2_weight_outer_scale_denominator": np.array([2.0], dtype=np.float32),
        # Layer 1: hidden 32, intermediate 32. Every value is 1.0; expert 0 is scaled by 2, expert 1 by 1/2.
        f"{p1}.w13_weight": np.full((2, 64, 32), E4M3_ONE, dtype=np.uint8),
        f"{p1}.w13_weight_scale": np.array([128, 126], dtype=np.uint8)[:, None, None].repeat(64, axis=1),
        f"{p1}.w2_weight": np.full((2, 32, 32), E4M3_ONE, dtype=np.uint8),
        f"{p1}.w2_weight_scale": np.array([128, 126], dtype=np.uint8)[:, None, None].repeat(32, axis=1),
        "model.llm.norm.weight": np.ones(16, dtype=np.float32),  # an unrelated tensor, to shift the offsets
    }
    save_file(tensors, str(path))


def test_store_decodes_one_nvfp4_expert_with_its_own_factor_and_gate_rows_first(tmp_path):
    from loopmem.hooks.inkling_packed import PackedExpertStore

    _write_checkpoint(tmp_path / "model.safetensors")
    store = PackedExpertStore(tmp_path / "model.safetensors")
    # expert 1: factor 6 / 2 = 3. Gate rows (even checkpoint rows, scale 1) come first, then up rows (scale 2).
    gate_up = store.gate_up(layer=0, expert=1)
    assert gate_up.shape == (32, 16)
    assert gate_up.dtype == np.float32
    assert np.all(gate_up[:16] == 3.0)
    assert np.all(gate_up[16:] == 6.0)
    # expert 0: factor 2 / 2 = 1
    assert np.all(store.gate_up(layer=0, expert=0)[:16] == 1.0)


def test_store_decodes_the_down_projection_of_an_nvfp4_expert(tmp_path):
    from loopmem.hooks.inkling_packed import PackedExpertStore

    _write_checkpoint(tmp_path / "model.safetensors")
    down = PackedExpertStore(tmp_path / "model.safetensors").down(layer=0, expert=1)
    assert down.shape == (16, 16)
    assert np.all(down == 4.5)  # 1.5 * block scale 1 * factor 3


def test_store_uses_mxfp8_decoding_for_a_layer_without_amax(tmp_path):
    from loopmem.hooks.inkling_packed import PackedExpertStore

    _write_checkpoint(tmp_path / "model.safetensors")
    store = PackedExpertStore(tmp_path / "model.safetensors")
    assert store.gate_up(layer=1, expert=1).shape == (64, 32)
    assert np.all(store.gate_up(layer=1, expert=1) == 0.5)
    assert np.all(store.down(layer=1, expert=0) == 2.0)


def test_a_cached_store_returns_the_same_arrays_and_does_not_decode_twice(tmp_path):
    from loopmem.hooks.inkling_packed import PackedExpertStore

    _write_checkpoint(tmp_path / "model.safetensors")
    plain = PackedExpertStore(tmp_path / "model.safetensors")
    cached = PackedExpertStore(tmp_path / "model.safetensors", cache_bytes=1 << 20)
    for layer in (0, 1):
        for expert in (0, 1):
            np.testing.assert_array_equal(cached.gate_up(layer, expert), plain.gate_up(layer, expert))
            np.testing.assert_array_equal(cached.down(layer, expert), plain.down(layer, expert))
    assert cached.cache_statistics() == {"hits": 0, "misses": 8, "held": 8, "bytes": 2 * (2048 + 1024) + 2 * (8192 + 4096), "budget": 1 << 20}
    first = cached.gate_up(1, 0)
    assert first is cached.gate_up(1, 0)  # the array that was decoded before, not a new one
    assert cached.cache_statistics()["hits"] == 2 and cached.cache_statistics()["misses"] == 8
    assert plain.cache_statistics()["held"] == 0 and plain.gate_up(1, 0) is not plain.gate_up(1, 0)  # no cache unless asked for


def test_the_cache_stays_within_its_budget_and_drops_what_was_used_longest_ago(tmp_path):
    from loopmem.hooks.inkling_packed import PackedExpertStore

    _write_checkpoint(tmp_path / "model.safetensors")
    store = PackedExpertStore(tmp_path / "model.safetensors", cache_bytes=8192 + 4096)  # room for one layer-1 expert
    gate_up, down = store.gate_up(1, 0), store.down(1, 0)
    store.gate_up(1, 0)  # used again: the down matrix of expert 0 is now the one used longest ago
    store.down(1, 1)  # needs 4096 bytes
    assert store.cache_statistics()["bytes"] == 8192 + 4096 and store.cache_statistics()["held"] == 2
    assert store.gate_up(1, 0) is gate_up
    again = store.down(1, 0)
    assert again is not down
    np.testing.assert_array_equal(again, down)
    tiny = PackedExpertStore(tmp_path / "model.safetensors", cache_bytes=100)
    tiny.gate_up(1, 0)
    assert tiny.cache_statistics()["held"] == 0  # larger than the whole budget: returned, not kept


def test_reading_and_mapping_the_file_give_the_same_experts(tmp_path):
    from loopmem.hooks.inkling_packed import PackedExpertStore

    _write_checkpoint(tmp_path / "model.safetensors")
    read = PackedExpertStore(tmp_path / "model.safetensors")
    mapped = PackedExpertStore(tmp_path / "model.safetensors", mapped=True)
    assert read._data is None and mapped._data is not None  # the default holds no map of the file
    for layer in (0, 1):
        for expert in (0, 1):
            np.testing.assert_array_equal(read.gate_up(layer, expert), mapped.gate_up(layer, expert))
            np.testing.assert_array_equal(read.down(layer, expert), mapped.down(layer, expert))
    assert read.gate_up(0, 1).flags.writeable  # an array of its own, not a view of the file


def test_memory_is_read_and_a_floor_ends_the_run(capsys):
    from loopmem.runs import common

    status = common.memory_status()
    assert status is not None and status["available_physical"] > 0 and 0 < status["process_private"] < status["process_working_set"] + 64
    assert common.memory_line().startswith("memory: process ")
    common.require_memory(0)  # no floor, no check
    common.require_memory(1e-6)
    with pytest.raises(SystemExit) as stopped:
        common.require_memory(1e6)
    assert stopped.value.code == 3 and "below the floor" in capsys.readouterr().out
