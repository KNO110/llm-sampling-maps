"""Check the restricted equal-depth argument used by the Qwen4 laboratory profile."""

import random


def padded(pools):
    return max(64, (pools + 64) // 64 * 64)


def test_pooled_capacity_recovers_the_single_sequence_padding():
    for batch in range(1, 9):
        for count in range(4609):
            total = padded(count * batch)
            recovered = ((total + batch - 1) // batch + 63) // 64 * 64
            assert recovered == padded(count)
            assert min(512, recovered) == min(512, padded(count))


def test_equal_history_pool_ranking_retains_selected_offsets():
    # The physical keys can be shared or interleaved. The visibility mask
    # still names one consecutive run of logical pools for each query.
    rng = random.Random(137)
    for count in (0, 1, 63, 64, 65, 500, 512, 513, 2555):
        local = min(padded(count), 512)
        for width in (2, 3, 7):
            for i in range(width):
                offset = i * count
                used = rng.sample(range(count), min(count, local))
                choices = [x + offset for x in used]
                inactive = [
                    x for x in range(padded(count * width)) if not offset <= x < offset + count
                ]
                choices += rng.sample(inactive, local - len(choices))
                rng.shuffle(choices)

                def visible(j, lo=offset, hi=offset + count):
                    return lo <= j < hi

                ordered = sorted(choices, key=lambda p: (not visible(p), p))
                assert [p - offset for p in ordered if visible(p)] == sorted(used)
                assert [visible(p) for p in ordered] == [True] * len(used) + [False] * (
                    local - len(used)
                )


def test_unequal_histories_are_not_a_valid_extension():
    # The same total number of pools can hide two different row capacities.
    assert padded(65 + 61) == padded(63 + 63)
    assert padded(65) != padded(63)
