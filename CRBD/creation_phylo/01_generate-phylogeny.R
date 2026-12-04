
# Import libraries
source("R/phylo-inference-ml.R")

# Set up
model <- "bisse" # type of the model, either: "crbd" or "bisse"
n_trees <-1000 # number of trees to generate
n_taxa <- c(100, 1000) # range size of the generated phylogenies 100 a 1000

# Define space parameters.
# For the CRBD model
lambda_range <- c(0.1, 1.0) # speciation rate
epsilon_range <- c(0.0, 0.9) # turnover rate
param.range.crbd <- list(
  "lambda" = lambda_range,
  "epsilon" = epsilon_range
)

# Select the parameter space of the chosen diversification model
param.range.list <- list(
  "crbd" = param.range.crbd,
)
param.range <- param.range.list[[model]]

# Generating and saving phylogenies
out <- generatePhylo(model, n_trees, n_taxa, param.range)
phylo <- out$trees
params <- out$param


saveRDS(phylo, "data/tree-100k-crbd.rds")
saveRDS(params, "data/true-parameters-100k-crbd.rds")

