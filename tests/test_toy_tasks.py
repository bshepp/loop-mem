"""Toy tasks (Phase 1): every target and every intermediate value is checked against an independent computation."""

import torch

from loopmem.toy.tasks import AddTask, CounterTask, ParityTask, PointerTask


def gen(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


# --- pointer traversal -------------------------------------------------------------------------------------------


def test_pointer_table_is_one_cycle_through_all_nodes():
    task = PointerTask(n_nodes=10, max_hops=6, n_queries=4)
    batch = task.sample(32, gen())
    perm = batch.truth["perm"]  # perm[b, i] = successor of node i
    for row in perm:
        seen, node = set(), 0
        for _ in range(10):
            seen.add(node)
            node = int(row[node])
        assert node == 0 and len(seen) == 10


def test_pointer_chain_and_answer_follow_the_table():
    task = PointerTask(n_nodes=10, max_hops=6, n_queries=4)
    batch = task.sample(16, gen(1))
    perm, start, hops, chain = (batch.truth[k] for k in ("perm", "start", "hops", "chain"))
    assert chain.shape == (16, 4, 7)
    for b in range(16):
        for q in range(4):
            node = int(start[b, q])
            for j in range(7):
                assert int(chain[b, q, j]) == node
                node = int(perm[b, node])
            answer = int(chain[b, q, int(hops[b, q])])
            assert int(batch.targets[b, 10 + q]) == answer
    assert (batch.targets[:, :10] == -100).all()
    assert hops.min() >= 1 and hops.max() <= 6


def test_pointer_fields_encode_the_table_in_shuffled_order_and_the_queries():
    task = PointerTask(n_nodes=10, max_hops=6, n_queries=4)
    batch = task.sample(8, gen(2))
    key, val, start_f, hops_f = batch.fields.unbind(-1)
    assert batch.fields.shape == (8, 14, 4) and task.seq_len == 14
    # table positions: key and value present (stored +1 so that 0 means "no value"), query fields empty
    assert (key[:, :10] >= 1).all() and (val[:, :10] >= 1).all()
    assert (start_f[:, :10] == 0).all() and (hops_f[:, :10] == 0).all()
    for b in range(8):
        keys = (key[b, :10] - 1).tolist()
        assert sorted(keys) == list(range(10))
        for slot in range(10):
            assert int(val[b, slot]) - 1 == int(batch.truth["perm"][b, keys[slot]])
    assert any((key[b, :10] - 1).tolist() != list(range(10)) for b in range(8))  # order is shuffled
    # query positions
    assert (key[:, 10:] == 0).all() and (val[:, 10:] == 0).all()
    assert torch.equal(start_f[:, 10:] - 1, batch.truth["start"])
    assert torch.equal(hops_f[:, 10:], batch.truth["hops"])
    assert all(int(batch.fields[..., f].max()) < size for f, size in enumerate(task.field_sizes))


# --- running parity ----------------------------------------------------------------------------------------------


def test_parity_targets_are_prefix_parities():
    task = ParityTask(n_bits=12)
    batch = task.sample(64, gen(3))
    bits = batch.truth["bits"]
    assert torch.equal(batch.fields[..., 0], bits)
    assert torch.equal(batch.targets, bits.cumsum(dim=1) % 2)
    assert task.local_attention and task.seq_len == 12 and task.n_classes == 2
    assert 0.3 < bits.float().mean() < 0.7


def test_parity_can_be_built_from_given_bits():
    task = ParityTask(n_bits=6)
    batch = task.from_bits(torch.tensor([[0, 1, 0, 1, 0, 1], [1, 1, 1, 1, 1, 1]]))
    assert batch.targets.tolist() == [[0, 1, 1, 0, 0, 1], [1, 0, 1, 0, 1, 0]]


# --- addition ----------------------------------------------------------------------------------------------------


def test_addition_digits_sum_to_the_integer_sum():
    task = AddTask(n_digits=8)
    batch = task.sample(64, gen(4))
    a, b = batch.truth["a"], batch.truth["b"]  # least significant digit first; the last position holds zeros
    assert batch.fields.shape == (64, 9, 2)
    assert torch.equal(batch.fields[..., 0], a) and torch.equal(batch.fields[..., 1], b)
    assert (a[:, -1] == 0).all() and (b[:, -1] == 0).all()
    weights = 10 ** torch.arange(9)
    total = (a * weights).sum(1) + (b * weights).sum(1)
    assert torch.equal((batch.targets * weights).sum(1), total)
    assert batch.targets.min() >= 0 and batch.targets.max() <= 9


def test_addition_carries_and_ripple_depth():
    task = AddTask(n_digits=8)
    batch = task.sample(128, gen(5))
    a, b, carry, depth = (batch.truth[k] for k in ("a", "b", "carry_in", "carry_depth"))
    for row in range(128):
        c, d = 0, 0
        for i in range(9):
            assert int(carry[row, i]) == c
            assert int(depth[row, i]) == d
            s = int(a[row, i]) + int(b[row, i])
            # depth of the carry out of digit i: one ripple step, plus the depth of the carry in if this digit
            # only passes a carry on (digit sum 9)
            d = 1 + (d if s == 9 else 0)
            c = int(s + c >= 10)
    assert depth.max() >= 4, "carry chains should be common enough to need several ripple steps"


# --- pass counter ------------------------------------------------------------------------------------------------


def test_counter_target_depends_on_the_number_of_passes():
    mod = CounterTask(modulus=5, cyclic=True, max_passes=12)
    batch = mod.sample(32, gen(6))
    start = batch.truth["start"]
    assert mod.targets(batch, 3)[:, -1].tolist() == ((start + 3) % 5).tolist()
    assert mod.targets(batch, 13)[:, -1].tolist() == ((start + 13) % 5).tolist()  # a cycle has a target at any count
    assert (mod.targets(batch, 3)[:, :-1] == -100).all()
    assert mod.n_classes == 5

    lin = CounterTask(modulus=5, cyclic=False, max_passes=12)
    batch = lin.sample(32, gen(7))
    start = batch.truth["start"]
    assert lin.targets(batch, 12)[:, -1].tolist() == (start + 12).tolist()
    assert lin.n_classes == 5 + 12
    # past the trained range the unbounded counter has no class to name: no target
    assert (lin.targets(batch, 13) == -100).all()


def test_tasks_without_a_pass_dependent_target_ignore_the_pass_count():
    task = ParityTask(n_bits=6)
    batch = task.sample(4, gen(8))
    assert torch.equal(task.targets(batch, 1), batch.targets) and torch.equal(task.targets(batch, 9), batch.targets)


def test_sampling_is_reproducible_from_the_generator():
    for task in (PointerTask(10, 6, 4), ParityTask(12), AddTask(8), CounterTask(5, True, 12)):
        one, two = task.sample(8, gen(9)), task.sample(8, gen(9))
        assert torch.equal(one.fields, two.fields) and torch.equal(one.targets, two.targets)


def test_pointer_hop_count_can_be_fixed_for_a_whole_batch():
    task = PointerTask(n_nodes=10, max_hops=4, n_queries=4)
    batch = task.sample(16, gen(10), hops=3)
    assert (batch.truth["hops"] == 3).all() and (batch.fields[:, 10:, 3] == 3).all()
    assert torch.equal(batch.targets[:, 10:], batch.truth["chain"][..., 3])
