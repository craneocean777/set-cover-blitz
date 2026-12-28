#!/usr/bin/env python3
"""Exact minimum set cover solver (Set Cover Blitz).

Input (stdin):  T, then T cases.  Each case: "U M" followed by M lines,
each "k e0 e1 ... e(k-1)" describing one subset of {0..U-1}.
Output: one integer per case -- the minimum number of subsets whose union
is {0..U-1}, or -1 when the subsets cannot cover the universe.

Method (exact optimum, built for speed on U <= 40, M <= 64):
  * subsets as Python int bitmasks; fast bulk integer parsing;
  * reductions: drop empty/duplicate subsets, drop dominated subsets
    (a subset of another subset is never needed), force essential
    subsets (the only one covering some element) and repeat;
  * upper bound from several deterministic greedy runs;
  * lower bounds: ceil(uncovered / largest new coverage) and a packing
    bound (elements no single subset covers two of each need their own
    subset);
  * IDA* decision search "cover within k subsets?" branching on the
    uncovered element with the fewest non-dominated covering subsets,
    with memoisation of proven-impossible (uncovered, k) states.
Standard library only, no network.
"""

import random
import sys

sys.setrecursionlimit(10000)


def popcount(x):
    return x.bit_count()


def bits_of(mask):
    """Yield indices of set bits, low to high."""
    while mask:
        low = mask & -mask
        yield low.bit_length() - 1
        mask ^= low


def drop_dominated(masks):
    """Remove duplicates and any mask that is a subset of another mask."""
    uniq = list(dict.fromkeys(m for m in masks if m))
    uniq.sort(key=popcount, reverse=True)
    kept = []
    for m in uniq:
        for big in kept:
            if m & ~big == 0:  # m subset of big
                break
        else:
            kept.append(m)
    return kept


def reduce_instance(masks, full):
    """Force essential subsets until none remain.

    Returns (forced_count, masks, remaining_full) or None if uncoverable.
    """
    forced = 0
    while True:
        masks = drop_dominated(masks)
        union = 0
        for m in masks:
            union |= m
        if union != full:
            return None
        if full == 0:
            return forced, [], 0
        # Count, per element, how many subsets cover it; remember the last.
        cover_count = {}
        cover_owner = {}
        for m in masks:
            for e in bits_of(m):
                cover_count[e] = cover_count.get(e, 0) + 1
                cover_owner[e] = m
        essential = None
        for e in bits_of(full):
            if cover_count.get(e, 0) == 1:
                essential = cover_owner[e]
                break
        if essential is None:
            return forced, masks, full
        forced += 1
        full &= ~essential
        masks = [m & full for m in masks if m & full]


def greedy_bound(masks, full, weight_power=1.0, rarity=None):
    """One greedy cover; returns its size (an upper bound on the optimum)."""
    uncovered = full
    chosen = 0
    while uncovered:
        best = None
        best_score = -1.0
        for m in masks:
            new = m & uncovered
            if not new:
                continue
            if rarity is None:
                score = popcount(new) ** weight_power
            else:
                score = 0.0
                for e in bits_of(new):
                    score += rarity[e]
                score = score ** weight_power
            if score > best_score:
                best_score = score
                best = m
        if best is None:
            return 10 ** 9
        uncovered &= ~best
        chosen += 1
    return chosen


def packing_bound(uncovered, conflict, order):
    """Greedy maximal set of pairwise-conflicting uncovered elements.

    conflict[e] = bitmask of elements that share no subset with e.
    Two conflicting elements can never be covered by one subset, so a
    pairwise-conflicting set of size p forces at least p subsets.
    """
    candidates = uncovered
    bound = 0
    for e in order:
        bit = 1 << e
        if candidates & bit:
            bound += 1
            candidates &= conflict[e]
            if not candidates:
                break
    return bound


def greedy_restarts(masks, full, lower, upper, restarts=48):
    """Randomised greedy restarts (fixed seed) to tighten the upper bound.

    A tighter bound means fewer, easier decision checks in the search.
    """
    rng = random.Random(0x5EED ^ full ^ (len(masks) << 7))
    best = upper
    for _ in range(restarts):
        if best <= lower:
            break
        uncovered = full
        chosen = 0
        while uncovered and chosen + 1 < best:
            total = 0.0
            weighted = []
            for m in masks:
                new = (m & uncovered).bit_count()
                if new:
                    w = float(new) ** 4
                    total += w
                    weighted.append((w, m))
            if not weighted:
                chosen = best
                break
            pick = rng.random() * total
            for w, m in weighted:
                pick -= w
                if pick <= 0:
                    uncovered &= ~m
                    chosen += 1
                    break
        else:
            if uncovered == 0 and chosen < best:
                best = chosen
    return best


class Decision:
    """IDA* test: can `full` be covered with at most k subsets?"""

    def __init__(self, masks, full):
        self.masks = masks
        self.full = full
        self.max_size = max(popcount(m) for m in masks)
        # Subsets covering each element.
        self.covering = {}
        for m in masks:
            for e in bits_of(m):
                self.covering.setdefault(e, []).append(m)
        # conflict[e]: elements sharing no subset with e (within full).
        self.conflict = {}
        for e in bits_of(full):
            together = 0
            for m in self.covering.get(e, ()):
                together |= m
            self.conflict[e] = full & ~together
        # Packing order: rarest elements first tends to pack tighter.
        self.pack_order = sorted(
            bits_of(full), key=lambda e: len(self.covering.get(e, ()))
        )
        self.failed = {}  # uncovered mask -> largest k proven impossible

    def lower_bound(self, uncovered):
        need = popcount(uncovered)
        bound = -(-need // self.max_size)
        packed = packing_bound(uncovered, self.conflict, self.pack_order)
        return bound if bound >= packed else packed

    def search(self, uncovered, k):
        if uncovered == 0:
            return True
        if k <= 0:
            return False
        if self.failed.get(uncovered, -1) >= k:
            return False
        # Cheap bound first; the packing bound only matters near k.
        cheap = -(-uncovered.bit_count() // self.max_size)
        if cheap > k or (
            cheap >= k - 1
            and packing_bound(uncovered, self.conflict, self.pack_order) > k
        ):
            self.failed[uncovered] = k
            return False
        if k == 1:
            ok = any(m & uncovered == uncovered for m in self.masks)
            if not ok:
                self.failed[uncovered] = k
            return ok

        # Branch on a least-covered uncovered element (fewest subsets
        # cover it, so fewest branches); options are the distinct,
        # non-dominated coverage masks of the subsets covering it.
        covering = self.covering
        branch_element = None
        fewest = 1 << 30
        rest = uncovered
        while rest:
            low = rest & -rest
            e = low.bit_length() - 1
            degree = len(covering.get(e, ()))
            if degree < fewest:
                fewest = degree
                branch_element = e
                if degree <= 1:
                    break
            rest ^= low
        seen = set()
        options = []
        for m in covering.get(branch_element, ()):
            cov = m & uncovered
            if cov not in seen:
                seen.add(cov)
                options.append(cov)
        options.sort(key=int.bit_count, reverse=True)
        kept = []
        for cov in options:
            for big in kept:
                if cov & ~big == 0:
                    break
            else:
                kept.append(cov)
        for cov in kept:
            if self.search(uncovered & ~cov, k - 1):
                return True
        self.failed[uncovered] = k
        return False


def solve_case(u, masks):
    full = (1 << u) - 1
    reduced = reduce_instance(masks, full)
    if reduced is None:
        return -1
    forced, masks, full = reduced
    if full == 0:
        return forced

    # Upper bound: a few deterministic greedy flavours.
    rarity = {}
    for m in masks:
        for e in bits_of(m):
            rarity[e] = rarity.get(e, 0) + 1
    rarity = {e: 1.0 / c for e, c in rarity.items()}
    upper = min(
        greedy_bound(masks, full),
        greedy_bound(masks, full, weight_power=2.0),
        greedy_bound(masks, full, rarity=rarity),
        greedy_bound(masks, full, weight_power=0.5, rarity=rarity),
    )

    decision = Decision(masks, full)
    lower = decision.lower_bound(full)
    if upper > lower:
        upper = greedy_restarts(masks, full, lower, upper)
    # Descend from just under the greedy bound: feasible checks find a
    # cover quickly, so only the single hardest infeasibility proof
    # (k = optimum - 1) is paid in full.
    best = upper
    for k in range(upper - 1, lower - 1, -1):
        if decision.search(full, k):
            best = k
        else:
            break
    return forced + best


def main():
    data = list(map(int, sys.stdin.buffer.read().split()))
    if not data:
        return
    pos = 0
    t = data[pos]
    pos += 1
    out_lines = []
    for _ in range(t):
        if pos >= len(data):
            break
        u = data[pos]
        m = data[pos + 1]
        pos += 2
        masks = []
        for _ in range(m):
            k = data[pos]
            pos += 1
            mask = 0
            for _ in range(k):
                mask |= 1 << data[pos]
                pos += 1
            masks.append(mask)
        out_lines.append(str(solve_case(u, masks)))
    sys.stdout.write("\n".join(out_lines) + "\n")


if __name__ == "__main__":
    main()
