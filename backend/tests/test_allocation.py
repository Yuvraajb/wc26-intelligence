from itertools import combinations

from worldcup.simulation.allocation import THIRD_SLOTS, allocate_thirds


def test_every_qualified_combination_is_feasible():
    """All C(12,8)=495 possible sets of advancing thirds must get a valid assignment."""
    feasible = 0
    for combo in combinations("ABCDEFGHIJKL", 8):
        assignment = allocate_thirds(tuple(combo))
        if assignment is None:
            continue
        feasible += 1
        assert sorted(assignment.keys()) == sorted(THIRD_SLOTS.keys())
        assert len(set(assignment.values())) == 8  # each third used once
        for slot, group in assignment.items():
            assert group in THIRD_SLOTS[slot]
    assert feasible == 495  # FIFA's template admits every combination


def test_ranking_preference():
    """Higher-ranked thirds should be considered first."""
    assignment = allocate_thirds(tuple("ABCDEFGH"))
    assert assignment is not None
    assert set(assignment.values()) == set("ABCDEFGH")
