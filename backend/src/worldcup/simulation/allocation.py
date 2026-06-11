"""Third-place allocation for the 48-team format.

Eight of twelve group thirds advance. Each round-of-32 slot may only receive a
third from a fixed set of groups (FIFA's published template). Given which
eight groups' thirds qualified, we find a feasible slot assignment by
backtracking, preferring higher-ranked thirds for earlier slots. Results are
memoized on the qualified-group combination (at most C(12,8)=495 entries).
"""

from __future__ import annotations

from functools import lru_cache

# slot id -> groups whose third-placed team may fill it (official template)
THIRD_SLOTS: dict[int, str] = {
    74: "ABCDF",
    77: "CDFGH",
    79: "CEFHI",
    80: "EHIJK",
    81: "BEFIJ",
    82: "AEHIJ",
    85: "EFGIJ",
    87: "DEIJL",
}


@lru_cache(maxsize=None)
def allocate_thirds(qualified: tuple[str, ...]) -> dict[int, str] | None:
    """Map slot match-number -> group letter, or None if infeasible.

    ``qualified`` is the ranked tuple of the 8 qualifying groups' letters
    (best third first). Slots are processed from most-constrained first;
    backtracking guarantees a perfect matching when one exists.
    """
    slots = sorted(THIRD_SLOTS, key=lambda s: sum(g in qualified for g in THIRD_SLOTS[s]))
    assignment: dict[int, str] = {}
    used: set[str] = set()

    def backtrack(k: int) -> bool:
        if k == len(slots):
            return True
        slot = slots[k]
        for g in qualified:  # ranked order: better thirds get picked first
            if g in THIRD_SLOTS[slot] and g not in used:
                assignment[slot] = g
                used.add(g)
                if backtrack(k + 1):
                    return True
                used.remove(g)
                del assignment[slot]
        return False

    return dict(assignment) if backtrack(0) else None
