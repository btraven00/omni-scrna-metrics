#!/usr/bin/env python3
# CLUSTBOUND: a floor and a ceiling for what any clustering of this embedding
# could recover from the ground truth.
#
# This module scores NOTHING. It emits a partition in CLUST's own output shape
# ({name}_clusters.tsv, cell_id<TAB>cluster) under the shared `clusters_tsv`
# output id, so CLUST-M picks it up and poem scores it with the exact call it
# makes on a real clustering arm. A bound and an arm are then the same number
# by construction rather than by two implementations agreeing -- which they did
# not: sklearn normalises AMI by the arithmetic mean where poem uses max.
#
# Needs an ob with shared-output-id fan-in (gather-lean-3); on main CLUST-M
# silently takes only one producer of clusters_tsv.
#
# --bound chance (floor)
#   A uniform random partition at k. ARI/AMI are chance-corrected so this
#   scores ~0 by construction; the point is the SPREAD, which is what a weak
#   arm has to clear and is not negligible when k is large relative to n.
#   One run is one draw -- sweep --random_seed in the plan to get the
#   distribution, the same way permutation_seed is swept on NNG.
#
#   This permutes LABELS, not genes. A gene-permutation null (shuffle each gene
#   across cells, keep the marginals) is the stronger test -- it asks whether
#   the pipeline manufactures structure from none -- but it has to re-enter at
#   FILT and rerun everything, so it is a benchmark arm, not a module here.
#
# --bound oracle (ceiling)
#   Cross-validated predictions from a classifier that was handed the truth
#   labels. NOT a strict upper bound: an unsupervised method could in principle
#   beat a given classifier, and the ceiling is only ever as good as the
#   classifier -- sweep --classifier and take the max. What it answers is the
#   question a low ARI leaves open: is the clusterer weak, or does the
#   embedding simply not carry the labels? If the oracle is also low, no arm
#   was ever going to score well and the fault is upstream of CLUST.

import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent / "../src"))  # vendored `common` (src/common)
from common import cli  # noqa: E402

# Measured on tm-facs-marrow (5015 cells, 50 PCs, 22 labels): logreg reaches
# ARI 0.88 and knn 0.67, while HistGradientBoosting collapses to 0.07 and does
# not move between 100 and 400 boosting rounds -- converging somewhere
# degenerate, not underfitting. A ceiling that low would read as "the embedding
# does not carry the labels" on an embedding that plainly does, which is the
# one error this stage must not make, so boosting is available but not default.
# Scaling is in the pipeline because PC columns differ ~10x in spread here.
CLASSIFIERS = {
    "logreg": lambda seed: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    "knn": lambda seed: make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15)),
    "hgb": lambda seed: HistGradientBoostingClassifier(random_state=seed),
}


def parse_args():
    # We own the parser; src/common/cli injects the shared contract (base args +
    # the CLUSTBOUND stage I/O). Method params are hand-rolled below.
    p = argparse.ArgumentParser(description="CLUSTBOUND module (floor/ceiling partitions)")
    cli.add_base_args(p)                 # --output_dir, --name
    cli.add_stage_args(p, "CLUSTBOUND")  # --embedding_tsv, --rawdata_clusters_truth
    p.add_argument("--bound", choices=["chance", "oracle"], required=True,
                   help="chance = permutation floor, oracle = supervised ceiling")
    p.add_argument("--n_clusters", type=int, default=0,
                   help="--bound chance: k of the random partition (0 = the truth's own k)")
    p.add_argument("--classifier", choices=sorted(CLASSIFIERS), default="logreg",
                   help="--bound oracle: which classifier defines the ceiling")
    p.add_argument("--n_splits", type=int, default=5,
                   help="--bound oracle: stratified CV folds")
    p.add_argument("--random_seed", type=int, required=True,
                   help="Seeds the random partition (chance) and the CV split (oracle)")
    return p.parse_args()


def load(embedding_tsv, truth_tsv):
    """Embedding and labels, aligned on cell_id. Same join as EMBED-M."""
    emb_df = pl.read_csv(embedding_tsv, separator="\t")
    truth_df = pl.read_csv(truth_tsv, separator="\t")
    merged = emb_df.join(truth_df.select(["cell_id", "truths"]), on="cell_id", how="inner")
    X = merged.drop(["cell_id", "truths"]).to_numpy()
    y = merged["truths"].cast(str).to_numpy()
    return merged["cell_id"].to_numpy(), X, y


def chance_partition(cell_ids, y, n_clusters, seed):
    """Uniform random labels at k. One draw -- the spread comes from the seed sweep."""
    k = n_clusters if n_clusters > 0 else len(np.unique(y))
    rng = np.random.default_rng(seed)
    return cell_ids, rng.integers(0, k, size=len(cell_ids))


def oracle_partition(cell_ids, X, y, n_splits, classifier, seed):
    """Cross-validated predictions: what a classifier with the answers recovers."""
    # StratifiedKFold needs >= n_splits members per class. Single-digit classes
    # are normal here (Tabula Muris FACS carries 81 labels, several tiny), so
    # drop those cells rather than let the CV raise. CLUST-M inner-joins on
    # cell_id and reports the shortfall as n_dropped.
    labels, counts = np.unique(y, return_counts=True)
    keep = np.isin(y, labels[counts >= n_splits])
    cell_ids, X, y = cell_ids[keep], X[keep], y[keep]

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    pred = cross_val_predict(CLASSIFIERS[classifier](seed), X, y, cv=cv)
    return cell_ids, pred


def main():
    args = parse_args()
    print(f"Full command: {' '.join(sys.argv)}")
    for k in ("output_dir", "name", "embedding_tsv", "rawdata_clusters_truth", "bound",
              "n_clusters", "classifier", "n_splits", "random_seed"):
        print(f"  {k}: {getattr(args, k)}")

    cell_ids, X, y = load(args.embedding_tsv, args.rawdata_clusters_truth)

    if args.bound == "chance":
        cell_ids, clusters = chance_partition(cell_ids, y, args.n_clusters, args.random_seed)
    else:
        cell_ids, clusters = oracle_partition(
            cell_ids, X, y, args.n_splits, args.classifier, args.random_seed)

    print(f"LOG: {len(cell_ids)} cells, {len(np.unique(clusters))} clusters")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{args.name}_clusters.tsv"
    pl.DataFrame({"cell_id": cell_ids, "cluster": [str(c) for c in clusters]}).write_csv(
        out, separator="\t")
    print(f"  wrote: {out}")


if __name__ == "__main__":
    main()
