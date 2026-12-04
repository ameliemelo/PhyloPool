library(ape)
library(svMisc)


# Get command line arguments
args <- commandArgs(trailingOnly = TRUE)

# Check if file index is provided
if (length(args) == 0) {
  cat("Usage: Rscript ltt_encoding.R <file_index>\n")
  cat("Where file_index is a number from 1 to 11\n")
  quit(status = 1)
}

file_index <- as.integer(args[1])

# Validate file index
if (is.na(file_index) || file_index < 1 || file_index > 11) {
  cat("Error: file_index must be an integer between 1 and 11\n")
  quit(status = 1)
}

# Define input and output files with index
input_trees_file <- paste0("output_trees", file_index, ".nhx")
output_ltt_file <- paste0("ltt_encoding_rescale", file_index, ".csv")

cat("Processing file index:", file_index, "\n")
cat("Input files:\n")
cat("  Trees:", input_trees_file, "\n")
cat("Output files:\n")
cat("  LTT encoding:", output_ltt_file, "\n")

if (!file.exists(input_trees_file)) {
  stop("Input tree file does not exist: ", input_trees_file)
}

dir.create(dirname(output_ltt_file), recursive = TRUE, showWarnings = FALSE)
trees <- read.tree(input_trees_file)


################## LTT encoding #######################

generate_ltt_dataframe2 <- function(trees, n_taxa){
  
  n_trees <- length(trees)
  n_row <- ifelse(length(n_taxa) == 1, n_taxa, n_taxa[2])
  
  df.ltt <- data.frame(matrix(NA, nrow = n_row, ncol = n_trees))
  colnames(df.ltt) <- paste0("tree", 1:n_trees)
  
  # Store rescaling factors
  rescale_factors <- numeric(n_trees)
  
  cat("Creating LTT dataframe...\n")
  
  for (i in 1:n_trees){
    
    tree <- trees[[i]]
    
    # Compute scaling factor
    mean_branch_length <- mean(tree$edge.length)
    
    # Save factor for later rescaling of parameters
    rescale_factors[i] <- mean_branch_length
    
    # Rescale tree
    tree$edge.length <- tree$edge.length / mean_branch_length
    
    
    # Compute LTT on rescaled tree
    ltt.coord <- ape::ltt.plot.coords(tree)
    ltt.coord <- as.data.frame(ltt.coord)
    
    ltt.time <- ltt.coord$time
    
    n <- length(ltt.time)
    
    df.ltt[1:n, i] <- ltt.time
    
    progress(i, n_trees, progress.bar = TRUE, init = (i==1))
  }
  
  cat("\nCreating LTT dataframe... Done.\n")
  
  out <- list(
    ltt = df.ltt,
    rescale_factors = rescale_factors
  )
  
  return(out)
}


taxa_range <- c(200, 500)

ltt <- generate_ltt_dataframe2(trees, taxa_range)


# Save LTT encoding
write.csv(ltt$ltt, output_ltt_file)


# Save rescaling factors
output_rescale_file <- paste0(
  "rescale_factors_", 
  file_index, 
  ".csv"
)

write.csv(
  data.frame(norm_factor = ltt$rescale_factors),
  output_rescale_file,
  row.names = FALSE
)

cat("LTT encoding generated:", output_ltt_file, "\n")
cat("Rescale factors saved:", output_rescale_file, "\n")