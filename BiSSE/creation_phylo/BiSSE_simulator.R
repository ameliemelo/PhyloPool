#!/usr/bin/env Rscript
#
# Simulations of the binary state dependent
## speciation and extinction
## conditionned on having 200-500 tips (prior to sampling)

## library required :
library("TreeSim")
library("castor")

# Get command line arguments
args <- commandArgs(trailingOnly = TRUE)

# Check if file index is provided
if (length(args) == 0) {
  cat("Usage: Rscript BiSSE_simulator.R <file_index>\n")
  cat("Where file_index is a number from 1 to 11\n")
  quit(status = 1)
}

file_index <- as.integer(args[1])

# Validate file index
if (is.na(file_index) || file_index < 1 || file_index > 11) {
  cat("Error: file_index must be an integer between 1 and 11\n")
  quit(status = 1)
}

# Set parameters using the file index
input_file <- paste0("creation_bisse/big/parameters_BiSSE", file_index, ".txt")
params <- read.table(file=input_file, sep="\t", header=FALSE)
colnames(params) = c("index", 'lambda1', 'lambda2', 'turnover', 'sampling_frac', 'tree_size', 'mu1', 'mu2', 'net_rate1', 'net_rate2', 'q01', 'q10', 'lambda2_ratio', "q01_ratio")
indice <- 1
seed_base <- 12345
step <- 10
nb_retrials <- 100

# Output files using the index
outtreefile <- paste0("creation_bisse/big/output_trees", file_index, ".nhx")
outstatsfile <- paste0("creation_bisse/big/output_stats", file_index, ".txt")
outparamfile <- paste0("creation_bisse/big/output_params", file_index, ".txt")

cat("Processing file:", input_file, "\n")
cat("Output files:\n")
cat("  Trees:", outtreefile, "\n")
cat("  Stats:", outstatsfile, "\n")
cat("  Params:", outparamfile, "\n")
cat("Number of parameters to process:", nrow(params), "\n")

# initialize count of tip states and forest
subpop_measures_out = c()
forest=c()
successful_params = c()  # Track successful parameter sets

# simulation
for (i in 1:nrow(params)) {
  # counter retrials of simulation
  j <- 0

  # set seed
  set.seed(seed_base+indice*step+3+j)

  # prepare parameter matrices
  q=params[i,11]
  A = matrix(c(-q, q, q, -q), nrow=2, ncol=2)
  parameters = list(birth_rates         = c(as.numeric(params[i, 2]), as.numeric(params[i, 3])),
                    death_rates         = c(as.numeric(params[i, 7]), as.numeric(params[i, 8])),
                    transition_matrix_A = A)



  sim_bissentips <- list()
  sim_bissentips$success=FALSE
  simulation_failed <- FALSE


  
  while (sim_bissentips$success=="FALSE") {  # retry simulations
    set.seed(seed_base+indice*step+3+j)
    sim_bissentips = castor::simulate_dsse(Nstates       = 2,
                                             parameters    = parameters,
                                             max_tips      = as.integer(params[i,6]/params[i,5]), # prior to sampling
                                             sampling_fractions = params[i,5],
                                             no_full_extinction = FALSE,
                                             coalescent = TRUE)
    if(sim_bissentips$success=="FALSE"){
      j <- j+1
    }

    if(j > nb_retrials) {
      # Skip this simulation - too many failed attempts
      cat("Max retrials exceeded for tree", i, ", skipping this simulation\n")
      simulation_failed <- TRUE
      break  # Exit the while loop
    }
  }
  
  # If simulation failed, skip to next parameter set
  if(simulation_failed) {
    next
  }

  # systematically, the most abundant tip type should be t1:
  if (sum(sim_bissentips$tip_states==1) < sum(sim_bissentips$tip_states==2)) {
    to_convert = sim_bissentips$tip_states==2
    # switch the states:
    sim_bissentips$tip_states[to_convert] = 1
    sim_bissentips$tip_states[!to_convert] = 2
    # switch node states
    if(!is.null(sim_bissentips$node_states)){
      to_convert_nodes = sim_bissentips$node_states==2
      sim_bissentips$node_states[to_convert_nodes] = 1
      sim_bissentips$node_states[!to_convert_nodes] = 2
    }
    # switch root state
    if (sim_bissentips$start_state==1) {
      sim_bissentips$start_state = 2
    } else {
      sim_bissentips$start_state = 1
    }
    # switch corresponding rates
    a <- params[i,2]
    params[i,2] <- params[i,3]
    params[i,3] <- a

    a <- params[i,7]
    params[i,7] <- params[i,8]
    params[i,8] <- a

    a <- params[i,9]
    params[i,9] <- params[i,10]
    params[i,10] <- a

  }

  tree_bissentips <- sim_bissentips$tree

  tree_bissentips$tip.label=paste0(tree_bissentips$tip.label,"[&&NHX:t_s=",sim_bissentips$tip_states,"]")
  # Add internal node states in NHX format
  tree_bissentips$node.label <- paste0(
    "[&&NHX:n_s=",
    sim_bissentips$node_states,
    "]"
  )
  tot_time <- max(TreeSim::getx(tree_bissentips))
  Ntot <- length(tree_bissentips$tip.label)

  # get stats
  stats = c(format(params[i,1], scientific=FALSE), sum(sim_bissentips$tip_states==1), sum(sim_bissentips$tip_states==2), Ntot, sim_bissentips$start_state, as.numeric(tot_time), j)
  if (length(successful_params) == 0) {
    stats_tab = matrix(stats, nrow=1, ncol=7)
    successful_params = matrix(as.numeric(params[i,]), nrow=1, ncol=ncol(params))
    colnames(successful_params) = colnames(params)
  }
  else {
    stats = matrix(stats, nrow=1, ncol=7)
    stats_tab = rbind(stats_tab, stats)
    new_row = matrix(as.numeric(params[i,]), nrow=1, ncol=ncol(params))
    colnames(new_row) = colnames(params)
    successful_params = rbind(successful_params, new_row)
  }

  # write tree
  forest <- c(forest, c(tree_bissentips))
}



class(forest) = "multiPhylo"

# writing output files
write.table(successful_params, file=outparamfile, sep='\t', col.names=F, row.names=F, quote=FALSE)
write.table(stats_tab, file=outstatsfile, sep='\t', col.names=F, row.names=F, quote=FALSE)
write.tree(forest, file=outtreefile, append=FALSE, digits=10)