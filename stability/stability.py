#!/usr/bin/env python3
# CLUSTREP-M: how reproducible a clustering's cluster COUNT is across seeds.
#
# stability = (runs returning the modal k) / repeats
#
# 1.0 means every seed agreed on k; 0.5 means the most popular answer only won
# half the time. Deliberately a modal count on k rather than on the partition:
# Leiden relabels freely, so two identical partitions differ as strings and a
# naive modal count over labelings would read ~1/N always. Counting k sidesteps
# that with no canonicalisation, and k is the quantity ARI is most sensitive to
# here -- at fixed resolution it is largely what ranks the arms.
#
# What this does NOT say: two runs can agree on k and still partition the cells
# differently. That needs pairwise ARI/NVI over the same repeats file, which
# cluster/pairwise_stability.py already computes. This is the cheap screen.
#
# Python, not R: the repeats file is the whole point of internalising the loop,
# and paying poem's 7.4s library load to compute a mode would undo it.

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).parent / "../src"))  # vendored `common` (src/common)
from common import cli  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="CLUSTREP-M module (cluster-count stability)")
    cli.add_base_args(p)                  # --output_dir, --name
    cli.add_stage_args(p, "CLUSTREP-M")   # --clusters_repeats_tsv
    return p.parse_args()


def stability(df: pl.DataFrame) -> dict:
    """Modal-k frequency over the repeat columns."""
    cols = [c for c in df.columns if c.startswith("repeat_")]
    ks = [df[c].n_unique() for c in cols]
    counts = Counter(ks)
    modal_k, modal_n = counts.most_common(1)[0]
    return {
        "repeats": len(cols),
        "modal_k": int(modal_k),
        "modal_n": int(modal_n),
        "stability": modal_n / len(cols),
        # The spread matters when stability is low: k in {14,15} is a different
        # failure from k in {7,28}, and the ratio alone cannot tell them apart.
        "k_min": int(min(ks)),
        "k_max": int(max(ks)),
        "k_distinct": len(counts),
    }


def main():
    args = parse_args()
    print(f"Full command: {' '.join(sys.argv)}")
    for k in ("output_dir", "name", "clusters_repeats_tsv"):
        print(f"  {k}: {getattr(args, k)}")

    df = pl.read_csv(args.clusters_repeats_tsv, separator="\t")
    result = stability(df)
    print(f"LOG: modal k={result['modal_k']} seen {result['modal_n']}/{result['repeats']} "
          f"(k {result['k_min']}..{result['k_max']})")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{args.name}_cluster_stability.json"
    out.write_text(json.dumps(result, indent=2))
    print(f"  wrote: {out}")


if __name__ == "__main__":
    main()
