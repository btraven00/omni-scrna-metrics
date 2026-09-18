"""Modal-k stability: the number is (runs returning the modal k) / repeats."""
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).parent / "../stability"))
from stability import stability  # noqa: E402


def frame(*per_repeat_k, n=60):
    """One column per repeat, each split into k contiguous blocks."""
    cols = {"cell_id": [f"c{i}" for i in range(n)]}
    for j, k in enumerate(per_repeat_k):
        cols[f"repeat_{j}"] = [str(i % k) for i in range(n)]
    return pl.DataFrame(cols)


def test_unanimous_is_one():
    s = stability(frame(8, 8, 8, 8))
    assert s == {"repeats": 4, "modal_k": 8, "modal_n": 4, "stability": 1.0,
                 "k_min": 8, "k_max": 8, "k_distinct": 1}


def test_modal_frequency_is_the_metric():
    s = stability(frame(8, 8, 8, 9))          # 3 of 4 agree
    assert s["modal_k"] == 8 and s["modal_n"] == 3
    assert s["stability"] == 0.75


def test_spread_separates_near_misses_from_chaos():
    """Same stability, very different failure -- why k_min/k_max are reported."""
    tight = stability(frame(8, 8, 9, 10))
    wild  = stability(frame(8, 8, 2, 30))
    assert tight["stability"] == wild["stability"] == 0.5
    assert (tight["k_max"] - tight["k_min"]) < (wild["k_max"] - wild["k_min"])


def test_ties_pick_one_and_stay_consistent():
    s = stability(frame(8, 8, 9, 9))
    assert s["modal_n"] == 2 and s["stability"] == 0.5
    assert s["modal_k"] in (8, 9) and s["k_distinct"] == 2


def test_single_repeat_is_vacuously_stable():
    """repeats=1 is the default; the metric is meaningless but must not crash."""
    assert stability(frame(8)) == {"repeats": 1, "modal_k": 8, "modal_n": 1,
                                   "stability": 1.0, "k_min": 8, "k_max": 8,
                                   "k_distinct": 1}
