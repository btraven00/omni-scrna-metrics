"""CLUSTBOUND emits partitions, not scores -- poem scores them via CLUST-M.

So what has to hold here is that the partitions are well-formed and that they
actually bracket a real clustering once scored. The scoring itself is checked
with the same adjusted_rand_score poem agrees with exactly (unlike AMI, where
sklearn's arithmetic normalisation differs from poem's max -- the reason this
module stopped computing metrics at all).
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, str(Path(__file__).parent / "../bounds"))
from bounds import chance_partition, oracle_partition  # noqa: E402


def blobs(n_per=120, seed=0):
    rng = np.random.default_rng(seed)
    centers = np.array([[0, 0], [8, 0], [0, 8]], dtype=float)
    X = np.repeat(centers, n_per, axis=0) + rng.normal(0, 1.0, (3 * n_per, 2))
    y = np.repeat(["a", "b", "c"], n_per)
    ids = np.array([f"cell{i}" for i in range(len(y))])
    return ids, X, y


def test_chance_partition_is_well_formed_and_near_zero():
    ids, _, y = blobs()
    out_ids, clusters = chance_partition(ids, y, n_clusters=3, seed=1)
    assert np.array_equal(out_ids, ids)          # every cell keeps a label
    assert len(np.unique(clusters)) == 3         # k is what was asked for
    assert abs(adjusted_rand_score(y, clusters)) < 0.05


def test_chance_k_defaults_to_the_truths_own_k():
    ids, _, y = blobs()
    _, clusters = chance_partition(ids, y, n_clusters=0, seed=1)
    assert len(np.unique(clusters)) == len(np.unique(y))


def test_seed_is_the_spread_axis():
    """One run is one draw; sweeping --random_seed is what gives a distribution."""
    ids, _, y = blobs()
    a = chance_partition(ids, y, n_clusters=3, seed=1)[1]
    b = chance_partition(ids, y, n_clusters=3, seed=2)[1]
    assert not np.array_equal(a, b)
    assert np.array_equal(a, chance_partition(ids, y, n_clusters=3, seed=1)[1])


def test_oracle_recovers_separable_blobs():
    ids, X, y = blobs()
    out_ids, pred = oracle_partition(ids, X, y, n_splits=5, classifier="logreg", seed=1)
    assert np.array_equal(out_ids, ids)
    assert adjusted_rand_score(y, pred) > 0.9


def test_bounds_bracket_a_real_clustering():
    ids, X, y = blobs()
    rng = np.random.default_rng(2)
    # a deliberately mediocre clusterer: right on 70% of cells, noise on the rest
    arm = np.where(rng.random(len(y)) < 0.7, y, rng.choice(["a", "b", "c"], len(y)))
    floor = adjusted_rand_score(y, chance_partition(ids, y, 3, 1)[1])
    ceiling = adjusted_rand_score(y, oracle_partition(ids, X, y, 5, "logreg", 1)[1])
    assert floor < adjusted_rand_score(y, arm) < ceiling


def test_rare_classes_are_dropped_not_fatal():
    ids, X, y = blobs()
    # two cells of a fourth label: fewer than n_splits, so StratifiedKFold would raise
    ids = np.concatenate([ids, ["rare1", "rare2"]])
    X = np.vstack([X, [[20.0, 20.0], [20.1, 20.1]]])
    y = np.concatenate([y, ["rare", "rare"]])
    out_ids, pred = oracle_partition(ids, X, y, n_splits=5, classifier="logreg", seed=1)
    assert len(out_ids) == len(ids) - 2       # the rare cells are gone
    assert "rare1" not in set(out_ids)        # CLUST-M reports these as n_dropped
    assert len(pred) == len(out_ids)
