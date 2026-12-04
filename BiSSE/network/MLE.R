#!/usr/bin/env Rscript

library(diversitree)
library(ape)

# --------- Arguments (or defaults) ----------
cmdArgs <- commandArgs(trailingOnly = TRUE)
if (length(cmdArgs) >= 3) {
  treefile  <- cmdArgs[1]
  paramfile <- cmdArgs[2]
  outfile   <- cmdArgs[3]
  start_index <- if (length(cmdArgs) >= 4) as.integer(cmdArgs[4]) else 1L
} else {
  treefile  <- "encoding/output_trees.nhx"
  paramfile <- "encoding/output_params.txt"
  outfile   <- "encoding/output_MLE_results_all_trees.csv"
  start_index <- 1L
}

set.seed(1)

# Record start time
start_time <- Sys.time()

# --------- Load data ----------
# Read the file lines to extract the trees and states
tree_lines <- readLines(treefile)

# Function to extract states from the NHX format
extract_states_from_nhx <- function(nhx_string) {
  # Extract all patterns [&&NHX-t_s=X]
  pattern <- "\\[&&NHX-t_s=([12])\\]"
  matches <- gregexpr(pattern, nhx_string)
  states <- regmatches(nhx_string, matches)[[1]]
  
  # Extract the numeric values
  state_values <- as.numeric(gsub(".*t_s=([12]).*", "\\1", states))
  return(state_values)
}

# Clean the trees (remove NHX annotations for ape)
clean_trees <- gsub("\\[&&NHX-t_s=[12]\\]", "", tree_lines)

# Read the trees with ape
trees <- read.tree(text = clean_trees)

# Ensure that trees is a list
if (class(trees) == "phylo") {
  trees <- list(trees)
  class(trees) <- "multiPhylo"
}

# Extract the states for each tree
all_states <- lapply(tree_lines, extract_states_from_nhx)

params <- read.table(paramfile, header = FALSE)
colnames(params) <- c('index','lambda1','lambda2','turnover','sampling_frac',
                      'tree_size','mu1','mu2','net_rate1','net_rate2',
                      'q01','q10','lambda2_ratio','q01_ratio')

# --------- Storage ----------
results <- list()

# Prepare output files: CSV (incremental) and a log
outfile_log <- paste0(outfile, ".log")
cols <- c('tree_id','lambda1','lambda2','mu1','mu2','q01','q10','converged')
# Prepare or resume output file
processed_ids <- integer(0)
if (file.exists(outfile)) {
  existing <- try(read.csv(outfile, stringsAsFactors = FALSE), silent = TRUE)
  if (!inherits(existing, "try-error") && nrow(existing) > 0 && "tree_id" %in% colnames(existing)) {
    processed_ids <- existing$tree_id
    write(paste0("Resuming run; found ", length(processed_ids), " processed trees."), file = outfile_log, append = TRUE)
  } else {
    header_df <- as.data.frame(matrix(ncol = length(cols), nrow = 0))
    colnames(header_df) <- cols
    write.csv(header_df, outfile, row.names = FALSE)
    write(paste0("MLE run started at: ", format(start_time)), file = outfile_log)
  }
} else {
  header_df <- as.data.frame(matrix(ncol = length(cols), nrow = 0))
  colnames(header_df) <- cols
  write.csv(header_df, outfile, row.names = FALSE)
  write(paste0("MLE run started at: ", format(start_time)), file = outfile_log)
}


save_failed_tree <- function(i) {
  results[[i]] <<- data.frame(
    tree_id = i,
    lambda1 = NA,
    lambda2 = NA,
    mu1 = NA,
    mu2 = NA,
    q01 = NA,
    q10 = NA,
    converged = FALSE
  )
  append_result(results[[i]], i)
}

# helper to append a single-row data.frame to CSV and log progress
append_result <- function(df_row, i) {
  write.table(df_row, file = outfile, sep = ",", row.names = FALSE,
              col.names = FALSE, append = TRUE)
  write(paste0(Sys.time(), " - wrote tree ", i, " to ", outfile), file = outfile_log, append = TRUE)
}

# --------- Loop over trees ----------
for (i in seq_along(trees)) {
  # If this tree was already processed in a previous run, skip it
  if (i %in% processed_ids) {
    cat(sprintf("Tree %d already processed; skipping.\n", i))
    flush.console()
    next
  }
  # Also honour explicit start_index (useful to resume at a known index)
  if (!is.null(start_index) && i < start_index) {
    cat(sprintf("Tree %d < start_index %d; skipping.\n", i, start_index))
    next
  }
  cat(sprintf("\nTree %d / %d\n", i, length(trees)))
  flush.console()

  tree <- trees[[i]]

  # --- extract states for tree i ---
  states <- all_states[[i]]
  
  # Check that we have the correct number of states
  if (length(states) != length(tree$tip.label)) {
    cat("Warning: Number of states doesn't match number of tips for tree", i, "\n")
    cat("States:", length(states), ", Tips:", length(tree$tip.label), "\n")
    # record an NA row so progress isn't lost
    results[[i]] <- data.frame(
      tree_id = i,
      lambda1 = NA, lambda2 = NA,
      mu1 = NA, mu2 = NA,
      q01 = NA, q10 = NA,
      converged = FALSE
    )
    append_result(results[[i]], i)
    next
  }
  
  names(states) <- tree$tip.label
  states <- states - 1   # 1/2 → 0/1 (diversitree convention)
  
  # Check that both states 0 and 1 are present
  unique_states <- unique(states)
  if (length(unique_states) == 1) {
    cat("Warning: Tree", i, "has only one state type. Skipping...\n")
    results[[i]] <- data.frame(
      tree_id = i,
      lambda1 = NA, lambda2 = NA,
      mu1 = NA, mu2 = NA,
      q01 = NA, q10 = NA,
      converged = FALSE
    )
    append_result(results[[i]], i)
    next
  }
  
  if (!all(states %in% c(0, 1))) {
    cat("Error: Invalid states in tree", i, "\n")
    # record an NA row so progress isn't lost
    results[[i]] <- data.frame(
      tree_id = i,
      lambda1 = NA, lambda2 = NA,
      mu1 = NA, mu2 = NA,
      q01 = NA, q10 = NA,
      converged = FALSE
    )
    append_result(results[[i]], i)
    next
  }

  # --- likelihood ---
  lik <- try(
    make.bisse(
      tree       = tree,
      states     = states,
      sampling.f = params$sampling_frac[i]
    ),
    silent = TRUE
  )

  if (inherits(lik, "try-error")) {
    cat("make.bisse failed on tree", i, "\n")
    save_failed_tree(i)
    next
  }

  # Try to get a valid starting point. The default starting.point.bisse sometimes
  # returns values that give -Inf/NaN likelihoods; try fallbacks (true params, defaults,
  # and a few random restarts) before giving up.
  p_raw <- try(starting.point.bisse(tree), silent = TRUE)
  if (inherits(p_raw, "try-error") || !is.numeric(p_raw)) {
    p_raw <- NULL
  }
  # --- constrained model q01 = q10 ---
  lik_c <- try(
    constrain(lik, q10 ~ q01),
    silent = TRUE
  )

  if (inherits(lik_c, "try-error")) {
    cat("constrain failed on tree", i, "\n")
    save_failed_tree(i)
    next
  }
  # Use the previously obtained p_raw as the sole starting-point source.
  if (is.null(p_raw) || !is.numeric(p_raw) || length(p_raw) < 5 || any(!is.finite(p_raw[1:5]))) {
    cat(sprintf("No valid starting.point.bisse for tree %d; recording NA and continuing.\n", i))
    write(paste0(Sys.time(), " - no valid starting.point for tree ", i), file = outfile_log, append = TRUE)
    save_failed_tree(i)
    next
  }

  p_use <- p_raw[1:5]
  cat("  Starting MLE...\n")
  flush.console()
  fit <- try(find.mle(lik_c, p_use), silent = TRUE)

  if (inherits(fit, "try-error")) {
    cat(sprintf("find.mle failed on tree %d; recording NA and continuing.\n", i))
    write(paste0(Sys.time(), " - find.mle error on tree ", i, ": ", as.character(fit)), file = outfile_log, append = TRUE)
    save_failed_tree(i)
    next
  }

  converged <- is.numeric(fit$convergence) &&
    length(fit$convergence) == 1L &&
    is.finite(fit$convergence) &&
    fit$convergence == 0
  if (!converged) {
    cat(sprintf("find.mle did not converge on tree %d; recording NA and continuing.\n", i))
    write(paste0(Sys.time(), " - find.mle did not converge on tree ", i), file = outfile_log, append = TRUE)
    save_failed_tree(i)
    next
  }

  est <- coef(fit)
  results[[i]] <- data.frame(
    tree_id = i,
    lambda1 = unname(est["lambda0"]),
    lambda2 = unname(est["lambda1"]),
    mu1     = unname(est["mu0"]),
    mu2     = unname(est["mu1"]),
    q01     = unname(est["q01"]),
    q10     = unname(est["q01"]),
    converged = converged
  )
  append_result(results[[i]], i)

}
# --------- Save / Summary ----------
# --------- Save / Summary ----------
results_df <- read.csv(outfile, stringsAsFactors = FALSE)

# write a final aggregated file (do not overwrite incremental file)
if (grepl("\\.csv$", outfile)) {
  final_outfile <- sub("\\.csv$", "_final.csv", outfile)
} else {
  final_outfile <- paste0(outfile, "_final.csv")
}
write.csv(results_df, final_outfile, row.names = FALSE)

end_time <- Sys.time()
duration <- difftime(end_time, start_time, units = "secs")
cat("✔ MLE finished for", nrow(results_df), "trees\n")
cat("Start:", format(start_time), "\n")
cat("End:", format(end_time), "\n")
cat("Duration (s):", as.numeric(duration), "\n")

write(paste0("MLE run finished at: ", format(end_time)), file = outfile_log, append = TRUE)
write(paste0("Duration (secs): ", as.numeric(duration)), file = outfile_log, append = TRUE)
write(paste0("Wrote final aggregated results to: ", final_outfile), file = outfile_log, append = TRUE)
