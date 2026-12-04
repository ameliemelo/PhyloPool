import pandas as pd

# Load the CSV
df = pd.read_csv("output_MLE_results_selected.csv")

# Columns to clamp
params = ["lambda1", "lambda2", "mu1", "mu2", "q01", "q10"]

bounds = {
    "lambda1": (0.01, 1.0),
    "lambda2": (0.001, 1.0),
    "mu1": (0.0, 1.0),
    "mu2": (0.0, 1.0),
    "q01": (0.0001, 0.1),
    "q10": (0.0001, 0.1),
}

for p, (low, high) in bounds.items():
    df[p] = df[p].clip(low, high)

df.to_csv("mle_results_clamped.csv", index=False)