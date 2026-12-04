library(MLmetrics)
library(dplyr)
library(ape)
library(diversitree)
library(RPANDA)
library(latex2exp)
library(castor)
library(phangorn)
library(svMisc)
library(torch)
library(igraph)
library(scales)


#' Create the edges dataframe of a phylo tree 
#'
#' For a graph with N edges, the dataframe has a shape (N, 2). One row 
#' corresponds to one edge, the two columns give the indexes of the two nodes 
#' linked. 
#'
#' @param tree phylo tree 
#'              
#' @return df (edges data frame)
#' 
#' @export
#' @examples
get_edge_df <- function(tree){
  df <- as.data.frame(tree$edge)
  colnames(df) <- c("node1", "node2")
  
  return(df)
}
compute_bisse_ratio <- function(tree, raw_states) {
  n_nodes <- length(raw_states)
  n_tips <- length(tree$tip.label)
  
  # Count the leaves in state 1
  count_s1 <- numeric(n_nodes)
  # Count the total number of leaves (tips)
  count_leaves <- numeric(n_nodes)
  
  # Initialize the tips (indices 1 through n_tips are the leaves in ape)
  for (i in 1:n_tips) {
    if (raw_states[i] == 1) { count_s1[i] <- 1 }
    count_leaves[i] <- 1
  }
  
  # Traverse the tree in post-order to accumulate descendants
  edges <- tree$edge
  for (i in rev(seq_len(nrow(edges)))) {
    parent <- edges[i, 1]
    child  <- edges[i, 2]
    count_s1[parent] <- count_s1[parent] + count_s1[child]
    count_leaves[parent] <- count_leaves[parent] + count_leaves[child]
  }
  
  # Ratio final
  ratio <- count_s1 / ifelse(count_leaves == 0, 1, count_leaves)
  return(ratio)
}

#' Create the nodes dataframe of a phylo tree 
#'
#' For a graph with N and considering M attributes per node, the dataframe has a
#' shape (N, M). One row corresponds to one node, each column corresponds to one 
#' attribute. 
#' Examples of nodes attribute: distance to root, number of children, etc.
#'
#' @param tree phylo tree 
#'              
#' @return df (nodes data frame)
#' 
#' @export
#' @examples
get_node_df <- function(tree, tree_index = 1, f_val = 1.0){
  n_nodes <- 2*tree$Nnode+1
  
  # 1. Distances (unchanged)
  distances <- get_all_distances_to_root(tree, as_edge_count = FALSE)
  max_value <- max(distances)
  dist_attr <- distances - max_value
  dist_attr[abs(dist_attr) < 1e-9] <- 0
  
  # 2. Retrieve the raw states (1, 2, or 0)
  raw_states <- numeric(n_nodes)
  for (i in 1:n_nodes){
    raw_states[i] <- get_node_state(tree, i, tree_index)
  }
  # Calculate the proportion of descendants in state 1
  prop_s1 <- compute_bisse_ratio(tree, raw_states) 
  
  df <- data.frame(
    node_index = seq_len(n_nodes),
    dist = dist_attr,
    state = raw_states,
    prop_s1 = prop_s1, # New column
    sampling_f = rep(f_val, n_nodes),
    is_tip = sapply(1:n_nodes, is_tip, tree = tree)
  )
  
  # 3. Sort by distance (for the GNN)
  df_sorted <- df[order(df$dist), ]
  
  # 4. Convert the states (updated rule)
  tip_mask <- df_sorted$is_tip == TRUE
  df_sorted$state[tip_mask & df_sorted$state == 1] <- 1   # State 1 -> 1
  df_sorted$state[tip_mask & df_sorted$state == 2] <- -1  # State 2 -> -1
  
  # Nettoyage final
  df_sorted <- df_sorted[, !names(df_sorted) %in% "is_tip"]
  return(df_sorted)
}


is_root <- function(tree, node){
  return(node == Ntip(tree) + 1)
}

is_tip <- function(node, tree){
  node <= length(tree$tip.label)
}


get_in.edge.length <- function(tree, node){
  if (is_root(tree, node)){length <- 0.} # no incoming edge if node is root 
  else{
    parent <- Ancestors(tree, node, "parent") # get node's parent 
    bool   <- tree$edge[,1] == parent & tree$edge[,2] == node
    index  <- which(bool == TRUE) # edge index 
    length <- tree$edge.length[index] # edge length 
  }
  return(length)
}

get_mean.edge.length <- function(tree, node){
  
  # Node is root - mean of two outcoming edges 
  if (is_root(tree, node)){
    children <- Children(tree, node) # get children
    length1  <- get_in.edge.length(tree, children[1]) # length: root --> child1
    length2  <- get_in.edge.length(tree, children[2]) # length: root --> child2
    mean     <- mean(c(length1, length2)) # compute the mean 
  }
  
  # Node is tip - unique incoming edge 
  else if (is_tip(node, tree)){
    mean <- get_in.edge.length(tree, node)
  }
  
  # Node is internal node - mean of two outcoming edges and one incoming edge 
  else {
    children <- Children(tree, node) # get children
    length1  <- get_in.edge.length(tree, children[1]) # length: node --> child1
    length2  <- get_in.edge.length(tree, children[2]) # length: node --> child2
    length3  <- get_in.edge.length(tree, node)        # length: parent --> node
    mean     <- mean(c(length1, length2, length3)) # compute the mean 
  }
  return(mean)
}


get_clade.asym <- function(tree, node){
  
  # If node has no child, returns 0
  if (is_tip(node, tree)){
    asym <- 0.
  }
  
  # Else compute the branch asymmetry 
  else{
    children <- Children(tree, node) # get children
    length1  <- get_in.edge.length(tree, children[1]) # length: node --> child1
    length2  <- get_in.edge.length(tree, children[2]) # length: node --> child2
    asym     <- abs(length1 - length2) / mean(c(length1, length2))
  }
  return(asym)
}

rescale_tree_mean_branch <- function(tree) {
  # Mean branch length
  mean_length <- mean(tree$edge.length, na.rm = TRUE)
  
  # Safety check
  if (is.na(mean_length) || mean_length == 0) {
    stop("Mean branch length is zero or NA, cannot rescale.")
  }
  
  # Rescaling
  tree$edge.length <- tree$edge.length / mean_length
  
  return(list(
    tree = tree,
    rescale_factor = mean_length
  ))
} 

get_time.asym <- function(tree, node){
  if (is_tip(node, tree) | is_root(tree, node)){
    asym <- 0.
  }
  else{ 
    length1 <- get_in.edge.length(tree, node) # length: parent --> node
    children <- Children(tree, node) # get children
    length2  <- get_in.edge.length(tree, children[1]) # length: node --> child1
    length3  <- get_in.edge.length(tree, children[2]) # length: node --> child2
    asym     <- abs(length1 - mean(c(length2, length3))) / mean(c(length1, length2, length3))
  }
  return(asym)
}

get_node_state <- function(tree, i, tree_index = 1){
  if (is_tip(i, tree)){
    # Use the pre-extracted states from global variable
    if (tree_index <= length(all_tree_states) && i <= length(all_tree_states[[tree_index]])) {
      state <- all_tree_states[[tree_index]][i]
      if (is.na(state)) {
        state <- 0  # Unknown states -> 0
      }
    } else {
      state <- 0  # Default state for tips if extraction failed -> 0
    }
  } else {
    state <- 0 # Internal nodes with unknown states -> 0
  }
  return(state)
}

generate_phylogeny_graph <- function(phylogenies, sampling_fractions) {
  out <- list()
  n <- length(phylogenies)
  rescale_factors <- numeric(n)
  for (i in 1:n){
    progress(i, max.value = n, progress.bar = TRUE, init = (i == 1))
    phylo <- phylogenies[[i]]
    f_val <- sampling_fractions[i]
    res <- rescale_tree_mean_branch(phylo)
    phylo <- res$tree
    rescale_factors[i] <- res$rescale_factor
    df.edge <- get_edge_df(phylo)
    df.node <- get_node_df(phylo, i, f_val)  # Pass tree index and sampling fraction for state extraction

    node_index_map <- integer(nrow(df.node))
    node_index_map[df.node$node_index] <- seq_len(nrow(df.node))
    df.edge$node1 <- node_index_map[df.edge$node1]
    df.edge$node2 <- node_index_map[df.edge$node2]
    df.node$node_index <- NULL

    df.list <- list("node" = df.node, "edge" = df.edge)
    out[[i]] <- df.list
  }
  
  # Return the list: graphs + factors
  return(list(
    graphs = out,
    rescale_factors = rescale_factors
  ))
}

# Get command line arguments
args <- commandArgs(trailingOnly = TRUE)

# Check if file index is provided
if (length(args) == 0) {
  cat("Usage: Rscript graph_encoding.R <file_index>\n")
  cat("Where file_index is a number from 1 to 11\n")
  quit(status = 1)
}

file_index <- as.integer(args[1])

# Validate file index
if (is.na(file_index) || file_index < 1 || file_index > 11) {
  cat("Error: file_index must be an in teger between 1 and 11\n")
  quit(status = 1)
}

# Define input and output files with index
input_trees_file <- paste0("output_trees", file_index, ".nhx")
output_rds_file <- paste0("graphs_data", file_index, ".rds")
output_pkl_file <- paste0("graphs_data", file_index, ".pkl")
rescale_file <- paste0("rescale_factors_", file_index, ".csv")
param_file <- paste0("output_params", file_index, ".txt")


cat("Processing file index:", file_index, "\n")
cat("Input files:\n")
cat("  Trees:", input_trees_file, "\n")
cat("  Parameters:", param_file, "\n")
cat("Output files:\n")
cat("  RDS:", output_rds_file, "\n")
cat("  PKL:", output_pkl_file, "\n")
cat("  Rescale factors csv:", rescale_file, "\n\n")

# Check if input files exist
missing_files <- c(input_trees_file, param_file)[!file.exists(c(input_trees_file, param_file))]
if (length(missing_files) > 0) {
  cat("Error: Input file(s) do not exist:", paste(missing_files, collapse = ", "), "\n")
  quit(status = 1)
}

# Read trees preserving NHX annotations
raw_trees <- readLines(input_trees_file)
trees <- read.tree(input_trees_file)
if (length(raw_trees) != length(trees)) {
  stop("Expected one Newick tree per input line to match NHX annotations.")
}

# Function to extract states from raw NHX string for a given tree
extract_states_from_nhx <- function(nhx_string, tree) {
  states_vector <- numeric(length(tree$tip.label))
  
  # Extract all matches of the pattern: number[&&NHX:t_s=state]
  nhx_pattern <- "(\\d+)\\[&&NHX[:-]t_s=(\\d+)\\]"
  matches <- gregexpr(nhx_pattern, nhx_string)
  
  if (matches[[1]][1] != -1) {
    match_strings <- regmatches(nhx_string, matches)[[1]]
    for (match_str in match_strings) {
      tip_name <- as.numeric(gsub("(\\d+)\\[.*", "\\1", match_str))
      state_val <- as.numeric(gsub(".*t_s=(\\d+)\\]", "\\1", match_str))
      
      tip_index <- which(tree$tip.label == as.character(tip_name))
      if (length(tip_index) > 0) {
        states_vector[tip_index] <- state_val
      }
    }
  }
  return(states_vector)
}

# Extract states for all trees
cat("Extracting states from NHX annotations...\n")
all_tree_states <- list()
n_trees <- length(trees)
for (i in 1:n_trees) {
  all_tree_states[[i]] <- extract_states_from_nhx(raw_trees[i], trees[[i]])
  if (i %% max(1, floor(n_trees/10)) == 0 || i == n_trees) {
    cat(sprintf("  Progress: %d/%d trees (%.1f%%)\n", i, n_trees, (i/n_trees)*100))
  }
}

cat("States extracted successfully!\n\n")

params_df <- read.csv(param_file, sep='\t', header=FALSE)
if (nrow(params_df) != length(trees)) {
  stop("Number of parameter rows does not match the number of trees.")
}
sampling_fractions <- params_df[[5]] # 5th column = sampling_frac

cat("Generating phylogeny graphs...\n")
res <- generate_phylogeny_graph(trees, sampling_fractions)

graphs <- res$graphs
rescale_factors <- res$rescale_factors


cat("Rescale factors summary:\n")
print(summary(rescale_factors))

saveRDS(graphs, file = output_rds_file)
cat("Saved graph data as RDS to:", output_rds_file, "\n")


write.csv(data.frame(rescale_factor = rescale_factors),
          file = rescale_file,
          row.names = FALSE)

cat("Saved rescale factors as CSV to:", rescale_file, "\n")


cat("Converting to PyTorch Geometric format.\n")
library(reticulate)

graphs_for_python <- list()
n_graphs <- length(graphs)
for (i in 1:n_graphs) {

  nodes_matrix <- as.matrix(graphs[[i]]$node)
  edges_matrix <- as.matrix(graphs[[i]]$edge)
  
  edges_matrix_0based <- edges_matrix - 1
  
  edges_transposed <- t(edges_matrix_0based)
  
  # Structure optimized for PyTorch Geometric
  graph_data <- list(
    x = nodes_matrix,                    # [n_nodes, 2] feature matrix (ready for tensor conversion)
    edge_index = edges_transposed,       # [2, n_edges] PyG format (already transposed)
    num_nodes = nrow(nodes_matrix),      # Number of nodes (used by PyG)
    num_edges = ncol(edges_transposed)   # Number of edges (used by PyG)
  )
  graphs_for_python[[i]] <- graph_data
  
  # Progress indicator
  if (i %% max(1, floor(n_graphs/10)) == 0 || i == n_graphs) {
    cat(sprintf("    Progress: %d/%d graphs (%.1f%%)\n", i, n_graphs, (i/n_graphs)*100))
  }
}

cat("Conversion completed!\n")
cat("- x: matrix [n_nodes, 4] features (dist, state, prop_s1, sampling_f)\n")
cat("- edge_index: matrice [2, n_edges] (indexation 0-based, format PyG)\n")
cat("- num_nodes/num_edges: métadonnées pour validation\n")
cat("- Indexation 0-based déjà appliquée (plus de conversion Python)\n")
cat("- Format directement compatible avec torch.tensor()\n\n")

# Use Python optimized saving
py_run_string("
import pickle
import numpy as np

def save_graphs_optimized(graphs_list, filename):
    # Conversion optimized for PyTorch Geometric
    converted_graphs = []
    for graph in graphs_list:
        # Format directly compatible with PyTorch Geometric
        converted_graph = {
            'x': np.array(graph['x'], dtype=np.float32),              # Features (float32 pour PyTorch)
            'edge_index': np.array(graph['edge_index'], dtype=np.int64),  # Edges (int64 for indices)
            'num_nodes': int(graph['num_nodes']),
            'num_edges': int(graph['num_edges'])
        }
        converted_graphs.append(converted_graph)
    
    # Save with compression to speed up loading
    with open(filename, 'wb') as f:
        pickle.dump(converted_graphs, f, protocol=pickle.HIGHEST_PROTOCOL)
    
    print(f'  Saved {len(converted_graphs)} graphs to {filename}')
    print(f'   Format: PyTorch Geometric optimisé')
    print(f'   x: float32, edge_index: int64 (0-based)')
    print(f'   Compression: protocol {pickle.HIGHEST_PROTOCOL}')
")

# Call optimized Python function to save
py$save_graphs_optimized(graphs_for_python, output_pkl_file)

cat("Graph encoding completed successfully!\n")
cat("Files generated:\n")
cat("PyTorch Geometric format:", output_pkl_file, "\n")
