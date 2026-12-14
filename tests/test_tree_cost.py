from experiments.tree_cost import ngram, widths


def test_widths_and_leaf_split():
    # A branch on the very last token adds no new nonterminal.
    assert widths([(3, 5, 2, 1), (3, 4, 2), (3, 4, 7), (0, 1)]) == [1, 2, 2, 1]
    assert widths([(4,), (5,)]) == [1]


def test_suffix_reuse_is_causal():
    # In a constant path, a suffix can only be extended as far as the
    # already observed end of that same path.
    assert ngram([(3, 3, 3, 3, 3)], 2, 3) == {"rounds": 4, "accepted": 1, "proposed": 1, "heads": 5}
    r = ngram([(2, 3, 4, 5, 6), (1, 3, 4, 5, 6)], 2, 4)
    assert r == {"heads": 9, "rounds": 8, "proposed": 2, "accepted": 1}
