# Module-local graph helpers (shared by graph/ and cluster/ entrypoints).
# Qualified calls only, so sourcing this needs no packages attached.

# CSR (scipy layout) from HDF5: root-flat when `group` is NULL, else under group/.
# The NNG spec keeps distances flat at the root and nests connectivities.
read_csr_h5 <- function(path, group = NULL) {
  at <- function(name) if (is.null(group)) name else paste0(group, "/", name)
  cell_ids <- as.character(rhdf5::h5read(path, "cell_ids"))
  data <- as.numeric(rhdf5::h5read(path, at("data")))
  indices <- as.integer(rhdf5::h5read(path, at("indices"))) + 1L # 0-indexed → 1-indexed
  indptr <- as.integer(rhdf5::h5read(path, at("indptr")))
  n <- length(indptr) - 1L
  rows <- rep(seq_len(n), diff(indptr))
  mat <- Matrix::sparseMatrix(i = rows, j = indices, x = data, dims = c(n, n))
  rownames(mat) <- colnames(mat) <- cell_ids
  mat
}

# Newman-Girvan modularity Q of a partition on a (weighted) adjacency matrix.
# mode = "max" symmetrizes: the connectivity CSR is symmetric up to rounding.
graph_modularity <- function(mat, membership) {
  g <- igraph::graph_from_adjacency_matrix(mat, mode = "max", weighted = TRUE, diag = FALSE)
  igraph::modularity(g, as.integer(factor(membership)))
}

# Q of `clusters` (parallel to `cell_ids`) on the neighbor graph's connectivities.
# Cells missing from either side are dropped; NA when the overlap is empty.
modularity_from_graph <- function(path, cell_ids, clusters) {
  conn <- read_csr_h5(path, "connectivities")
  keep <- intersect(rownames(conn), cell_ids)
  if (length(keep) == 0L) return(list(modularity = NA_real_, n_cells = 0L))
  list(modularity = graph_modularity(conn[keep, keep], clusters[match(keep, cell_ids)]),
       n_cells = length(keep))
}
