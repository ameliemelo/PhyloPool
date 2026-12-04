
library(ape)

trees <- readRDS("CRBD/arbre_crbd_test.rds")

n <- length(trees)

cat("Number of trees:", n, "\n")
cat("Starting MLE estimation...\n\n")

start_time <- Sys.time()

lambda_est <- numeric(n)
mu_est <- numeric(n)

for (i in seq_along(trees)) {

  tree <- trees[[i]]

  fit <- birthdeath(tree)


  epsilon <- fit$para[1]
  r <- fit$para[2]

  lambda_est[i] <- r / (1 - epsilon)
  mu_est[i] <- epsilon * lambda_est[i]

  elapsed <- difftime(Sys.time(), start_time, units = "secs")

  cat("Tree", i, "/", n, "done | Elapsed time:",
      round(elapsed, 2), "seconds\n")
}

total_time <- difftime(Sys.time(), start_time, units = "secs")

results <- data.frame(
  lambda = lambda_est,
  mu = mu_est
)

write.csv(results, "CRBD/MLE_CRBD_ape_test_timing.csv", row.names = FALSE)

cat("\n----------------------------------\n")
cat("MLE estimation completed!\n")
cat("Number of trees:", n, "\n")
cat("Total time:", round(total_time, 2), "seconds\n")
cat("Average time per tree:", round(as.numeric(total_time) / n, 3), "seconds\n")
cat("----------------------------------\n")
