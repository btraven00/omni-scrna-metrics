#!/usr/bin/env Rscript
# Partition metrics (R/poem) for omnibenchmark.
#
# Implementation notes
# --------------------
# - Compares predicted clusters against ground truth labels.
# - All metrics require >= 2 labels; returns NA otherwise.
# - Plus one intrinsic score: Newman-Girvan modularity of the predicted
#   partition on the KNN connectivity graph it was clustered from. Read from
#   --neighbors_h5, a module-local flag until the CLUST-M contract carries it;
#   NA when the plan does not supply it.

suppressPackageStartupMessages({
  library(poem)
  library(jsonlite)
  library(data.table)
  library(rhdf5)
  library(Matrix)
  library(igraph)
})


# Add or remove metrics here; must be valid for level = "dataset".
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
  result_df <- getPartitionMetrics(
    true = merged$truths,
    pred = merged$cluster,
    metrics = METRICS,
    level = "dataset"
  )
  scores <- as.list(result_df[1, ])
  scores <- lapply(scores, as.numeric)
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
writeLines(toJSON(result, auto_unbox = TRUE, pretty = TRUE), out)
