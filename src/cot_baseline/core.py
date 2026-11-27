"""Share of long direct answers (w) and the corrected chain-of-thought gain."""
from __future__ import annotations

from itertools import combinations
from typing import Iterable, Mapping, Sequence

DEFAULT_CUTOFF = 16


def is_long(n_tokens: int, cutoff: int = DEFAULT_CUTOFF) -> bool:
    """True when an answer runs past `cutoff` tokens."""
    if n_tokens < 0:
        raise ValueError("token counts cannot be negative")
    return n_tokens > cutoff


def long_share(lengths: Iterable[int], cutoff: int = DEFAULT_CUTOFF) -> float:
    """w: the share of requested answers longer than `cutoff` tokens.

    `cutoff` should equal the number of tokens the forced baseline allows (16 in the paper; 64 where answers
    are long names). Count tokens with the evaluated model's own tokenizer, over the whole reply.
    """
    lengths = list(lengths)
    if not lengths:
        raise ValueError("no answers to count")
    return sum(is_long(n, cutoff) for n in lengths) / len(lengths)


def corrected_gain(forced_gain: float, w: float) -> float:
    """Forced-baseline gain multiplied by (1 - w).

    Use it only on gains measured against a forced baseline. It estimates the gain the model would show
    against a requested baseline, so models can be ranked as they would be used with a request for the
    answer alone.
    """
    if not 0.0 <= w <= 1.0:
        raise ValueError("w must lie between 0 and 1")
    return forced_gain * (1.0 - w)


def correct_panel(rows: Sequence[Mapping]) -> list[dict]:
    """Corrected gains and ranks for a panel.

    Each row needs `model`, `forced_gain` and `w`. Returns the rows with `corrected_gain` and `rank`
    (1 = largest corrected gain; ties share the better rank).
    """
    out = []
    for r in rows:
        missing = {"model", "forced_gain", "w"} - set(r)
        if missing:
            raise KeyError(f"row is missing {sorted(missing)}")
        g = corrected_gain(float(r["forced_gain"]), float(r["w"]))
        out.append({**r, "corrected_gain": g})
    order = sorted(out, key=lambda x: -x["corrected_gain"])
    for x in out:
        x["rank"] = 1 + sum(1 for y in order if y["corrected_gain"] > x["corrected_gain"])
    return out


def share_reordered(gains_a: Mapping[str, float], gains_b: Mapping[str, float], tol: float = 1e-9) -> float:
    """Share of model pairs that two sets of gains put in opposite order.

    Only models present in both are used. A pair tied (within `tol`) under either set counts as neither.
    """
    models = sorted(set(gains_a) & set(gains_b))
    opposite = compared = 0
    for m1, m2 in combinations(models, 2):
        da = gains_a[m1] - gains_a[m2]
        db = gains_b[m1] - gains_b[m2]
        if abs(da) <= tol or abs(db) <= tol:
            continue
        compared += 1
        opposite += (da > 0) != (db > 0)
    if compared == 0:
        raise ValueError("no untied pairs to compare")
    return opposite / compared
