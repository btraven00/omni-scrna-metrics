#!/usr/bin/env Rscript
# Partition metrics for omnibenchmark.
#
# Implementation notes
# --------------------
# - Compares predicted clusters against ground truth labels.
# - All metrics require >= 2 labels; returns NA otherwise.
# - Plus one intrinsic score: Newman-Girvan modularity of the predicted
#   partition on the KNN connectivity graph it was clustered from. Read from
#   --neighbors_h5, a module-local flag until the CLUST-M contract carries it;
#   NA when the plan does not supply it.

# NOT `library(poem)`. poem Imports SpatialExperiment and elsa for its spatial
# metrics, which this module never uses, and loading them costs 9.8s of the
# ~10.8s job -- 19 of the 32 hours of a full run, repeated 5,146 times, for
# metrics whose own compute is milliseconds. aricode and clevr are poem's own
# dependencies for these quantities and load in 0.9s together.
#
# Verified against poem on 40 real partitions (see validate_vs_poem.R):
#   ARI, AMI (aricode)            max|diff| <= 1.1e-16
#   VM, EH, EC (clevr)            max|diff| == 0
#   FM                            see fmeasure() below -- NOT Fowlkes-Mallows
suppressPackageStartupMessages({
  library(aricode)
  library(clevr)
  library(jsonlite)
  library(data.table)
  library(rhdf5)
  library(Matrix)
  library(igraph)
})


# poem's "FM" is NOT the Fowlkes-Mallows index, despite the name: it dispatches
# to an internal F-measure. clevr::fowlkes_mallows, mclustcomp's "fmi" and the
# textbook pair-counting closed form all agree with each other and all differ
# from poem by up to 0.104 on this data. Implemented here from the definition --
# the class-weighted maximum F1 over predicted clusters -- rather than copied,
# because poem is GPL-3 and this module is MIT.
#
#   precision(i,j) = n_ij / |pred_j|      recall(i,j) = n_ij / |true_i|
#   F(i,j)         = 2PR/(P+R)
#   FM             = sum_i (|true_i|/N) * max_j F(i,j)
fmeasure <- function(true, pred) {
  a <- table(true, pred)
  if (sum(a) == 0) return(0)
  # sweep(), NOT apply(): apply() DROPS the matrix dimension when the table has
  # a single row or column, so a k=1 partition gives a length-n vector for one
  # term and an n x 1 matrix for the other -> "non-conformable arrays". poem's
  # FMeasure has the same construction and the same latent bug; it never fired
  # because no arm had returned a single cluster until cl-seurat did on
  # duo-trapnell (213 cells, 3 truth classes, k=1).
  prec <- sweep(a, 2, colSums(a), "/")   # n_ij / |pred_j|
  rec  <- sweep(a, 1, rowSums(a), "/")   # n_ij / |true_i|
  f <- 2 * rec * prec / (rec + prec)
  f[is.na(f)] <- 0
  sum(apply(f, 1, max) * (rowSums(a) / sum(a)))
}

partition_metrics <- function(true, pred, metrics) {
  all <- list(
    ARI = function() aricode::ARI(true, pred),
    AMI = function() aricode::AMI(true, pred),
    VM  = function() clevr::v_measure(true, pred),
    EH  = function() clevr::homogeneity(true, pred),
    EC  = function() clevr::completeness(true, pred),
    FM  = function() fmeasure(true, pred)
  )
  unknown <- setdiff(metrics, names(all))
  if (length(unknown)) stop("Unknown metric(s): ", paste(unknown, collapse = ", "))
  setNames(lapply(metrics, function(m) as.numeric(all[[m]]())), metrics)
}

# Add or remove metrics here; must be provided by partition_metrics() above.
METRICS <- c(
  "ARI",
  "AMI",
  "FM",
  "VM",
  "EH",
  "EC"
)

# arg parsing
source("src/common/cli.R")
source("src/graph_utils.R")
p <- arg_parser("CLUST-M module")
p <- add_base_args(p)                    # --output_dir, --name
p <- add_stage_args(p, "CLUST-M")     # the stage I/O contract
# your own method params — argparser directly (its add_argument requires `help`):
p <- add_argument(p, "--neighbors_h5", type = "character",
                  help = "Neighbors H5 the clustering was run on (enables modularity)")
args <- parse_args(p)                    # argparser's own parser

# logging
cat(sprintf("Full command: %s\n", paste(commandArgs(trailingOnly = FALSE), collapse = " ")))
cat(sprintf("LOG: command line args\n----------------------------------\n"))
for (i in 1:length(args)) {
  cat(sprintf("  %s: %s\n", names(args)[i], args[[i]]))
}
cat(sprintf("----------------------------------\n"))


dir.create(args$output_dir, showWarnings = FALSE, recursive = TRUE)

pred <- fread(args$clusters_tsv, header = TRUE)
truth <- fread(args$rawdata_clusters_truth, header = TRUE)

merged <- merge(pred, truth, by = "cell_id", all = FALSE)

n_cells <- nrow(merged)
n_dropped <- nrow(pred) - n_cells
n_labels <- length(unique(merged$truths))
# Clusters the arm actually returned, counted AFTER the join so it is consistent
# with the metrics below -- a cluster made entirely of cells the truth does not
# cover contributes to neither. n_labels is the truth's count; without k_found
# beside it there is no way to tell a genuinely poor partition from one that is
# merely at the wrong granularity, and at fixed resolution ARI ranks largely by
# this number.
k_found <- length(unique(merged$cluster))

if (n_labels >= 2) {
  scores <- partition_metrics(merged$truths, merged$cluster, METRICS)
} else {
  scores <- setNames(as.list(rep(NA_real_, length(METRICS))), METRICS)
}

# Intrinsic: how well the predicted partition cuts the graph it was built from.
mod <- if (is.na(args$neighbors_h5)) list(modularity = NA_real_, n_cells = 0L) else
  modularity_from_graph(args$neighbors_h5, pred$cell_id, pred$cluster)

result <- c(
  list(n_cells = n_cells, n_labels = n_labels, k_found = k_found, n_dropped = n_dropped,
       modularity = mod$modularity, modularity_n_cells = mod$n_cells),
  scores
)
out <- file.path(args$output_dir, sprintf("%s_cluster_metrics.json", args$name))
# digits = 10, not jsonlite's default of 4. At 4 decimals the stored value
# carries a +/-5e-05 rounding quantum, and some real effects here are only a few
# quanta wide (paired arm differences of 0.0003-0.0014 were measured), so the
# storage precision was within an order of magnitude of the signal. Costs
# nothing; removes the question.
writeLines(toJSON(result, auto_unbox = TRUE, pretty = TRUE, digits = 10), out)
