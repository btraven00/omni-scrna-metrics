#!/usr/bin/env Rscript
# Self-checks for src/graph_utils.R. Base R only.
# Run from the repo root:  pixi run Rscript tests/test_graph_utils.R
source("src/graph_utils.R")

ok <- function(label, cond) {
  if (!isTRUE(cond)) stop("FAIL: ", label, call. = FALSE)
  cat("ok -", label, "\n")
}
near <- function(a, b) isTRUE(abs(a - b) < 1e-9)

# ---------------------------------------------------------------- fixture
# Two triangles joined by a single bridge edge (3-4). 7 edges, 2m = 14.
adj <- matrix(0, 6, 6, dimnames = list(paste0("c", 1:6), paste0("c", 1:6)))
adj[1:3, 1:3] <- 1
adj[4:6, 4:6] <- 1
diag(adj) <- 0
adj[3, 4] <- adj[4, 3] <- 1
m <- Matrix::Matrix(adj, sparse = TRUE)
split <- c(1, 1, 1, 2, 2, 2)

# ------------------------------------------------------- graph_modularity
# Q = 2 * (3/7 - (7/14)^2), by hand.
ok("natural split scores the hand-computed Q",
   near(graph_modularity(m, split), 0.3571428571))
ok("interleaved partition is worse than random",
   graph_modularity(m, c("a", "b", "a", "b", "a", "b")) < 0)
ok("one cluster for everything gives Q = 0",
   near(graph_modularity(m, rep(1, 6)), 0))
# Singletons: -sum(d_i^2) / (2m)^2 = -34/196.
ok("all-singleton partition gives the degree term alone",
   near(graph_modularity(m, 1:6), -34 / 196))
ok("labels are used as a partition, not as numbers",
   near(graph_modularity(m, c("x", "x", "x", "y", "y", "y")),
        graph_modularity(m, split)) &&
   near(graph_modularity(m, factor(c(9, 9, 9, 0, 0, 0))), graph_modularity(m, split)))

# Weights count: a heavy bridge makes the same split look worse.
heavy <- m
heavy[3, 4] <- heavy[4, 3] <- 10
ok("edge weights are honoured", graph_modularity(heavy, split) < 0.3)

# Directed/asymmetric input is symmetrized with max(i,j) before scoring.
half <- m
half[4, 3] <- 0                       # keep only one direction of the bridge
ok("asymmetric input is symmetrized", near(graph_modularity(half, split),
                                           graph_modularity(m, split)))
loopy <- m
Matrix::diag(loopy) <- 5
ok("self-loops are dropped", near(graph_modularity(loopy, split),
                                  graph_modularity(m, split)))

# ------------------------------------------------------------ read_csr_h5
write_fixture <- function(path, mat, ids, nested_only = FALSE) {
  # Matrix() detects symmetry and stores one triangle; force general CSR first.
  csr <- as(as(mat, "generalMatrix"), "RsparseMatrix")
  rhdf5::h5createFile(path)
  rhdf5::h5write(ids, path, "cell_ids")
  rhdf5::h5createGroup(path, "connectivities")
  rhdf5::h5write(csr@x, path, "connectivities/data")
  rhdf5::h5write(csr@j, path, "connectivities/indices")   # already 0-based
  rhdf5::h5write(csr@p, path, "connectivities/indptr")
  if (!nested_only) {                                     # NNG spec: distances at the root
    rhdf5::h5write(csr@x * 2, path, "data")
    rhdf5::h5write(csr@j, path, "indices")
    rhdf5::h5write(csr@p, path, "indptr")
  }
  path
}

ids <- rownames(adj)
h5 <- write_fixture(tempfile(fileext = ".h5"), m, ids)

flat <- read_csr_h5(h5)
nested <- read_csr_h5(h5, "connectivities")
ok("root-flat read keeps shape and cell ids",
   all(dim(flat) == c(6, 6)) && identical(rownames(flat), ids))
ok("nested group read round-trips the matrix",
   near(sum(abs(as.matrix(nested) - adj)), 0))
ok("the two groups are read independently",
   near(sum(as.matrix(flat)), 2 * sum(as.matrix(nested))))

# --------------------------------------------------- modularity_from_graph
res <- modularity_from_graph(h5, ids, split)
ok("end-to-end Q matches the direct call", near(res$modularity, 0.3571428571))
ok("all cells are used when both sides agree", res$n_cells == 6)

# Clusters given in a different order must still line up by cell id.
perm <- c(4, 2, 6, 1, 5, 3)
shuffled <- modularity_from_graph(h5, ids[perm], split[perm])
ok("clusters are aligned by cell id, not by position",
   near(shuffled$modularity, res$modularity))

# Cells the graph does not know about are dropped.
partial <- modularity_from_graph(h5, c(ids[1:4], "ghost"), c(split[1:4], 9))
ok("unknown cells are dropped", partial$n_cells == 4)
ok("no overlap yields NA rather than an error", {
  none <- modularity_from_graph(h5, c("ghost1", "ghost2"), c(1, 2))
  is.na(none$modularity) && none$n_cells == 0L
})

cat("\nall graph_utils checks passed\n")
