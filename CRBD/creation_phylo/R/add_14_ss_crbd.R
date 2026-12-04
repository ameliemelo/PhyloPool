library(ape)

input_file <- "/data/100k-crbd.rds"
output_file <- "/data/crbd_chains.csv"

trees <- readRDS(input_file)
library(ape)

get_children <- function(tree, node) {
  tree$edge[tree$edge[,1] == node, 2]
}

get_edge_length <- function(tree, parent, child) {
  idx <- which(tree$edge[,1] == parent & tree$edge[,2] == child)
  tree$edge.length[idx]
}

get_chain <- function(tree, start, order=4) {

  chain <- c()
  node <- start

  for (i in 1:order) {

    children <- get_children(tree, node)

    if (length(children) == 0) break

    # Choose the child with the shorter branch
    lengths <- sapply(children, function(ch)
      get_edge_length(tree, node, ch)
    )

    idx <- which.min(lengths)

    chain <- c(chain, lengths[idx])

    node <- children[idx]
  }

  return(chain)
}

compute_chain_stats <- function(tree, order=4) {

  nodes <- unique(tree$edge[,1])

  chain_lengths <- c()

  for (n in nodes) {

    chain <- get_chain(tree, n, order)

    if (length(chain) == order) {
      chain_lengths <- c(chain_lengths, sum(chain))
    }
  }

  if (length(chain_lengths) <= 1) {
    return(rep(0, 14))
  }

  qs <- quantile(chain_lengths, seq(0,1,0.1))

  return(c(
    length(chain_lengths),
    mean(chain_lengths),
    qs,
    var(chain_lengths)
  ))
}
results <- t(sapply(trees, compute_chain_stats))

colnames(results) <- c(
  "number_sumchain", "mean_sumchain",
  "p0","p10","p20","p30","p40",
  "p50","p60","p70","p80","p90","p100",
  "var_sumchain"
)

write.csv(results, output_file, row.names=FALSE)

cat("DONE\n")