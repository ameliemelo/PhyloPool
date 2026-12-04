#!/usr/bin/env python3

import numpy as np
from pyDOE import lhs
import sys

def generate_parameter_samples(n_samples, bounds, random_state=None):
    """
    Generates Latin Hypercube samples within specified bounds.

    Parameters
    ----------
    n_samples : int
        Number of samples to generate.
    bounds : numpy.ndarray
        Array of shape (p, 2) where p is the number of parameters.
        Each row contains the lower and upper bounds for a parameter.
    random_state : int, optional
        Random state for reproducibility.

    Returns
    -------
    samples : numpy.ndarray
        Array of shape (n_samples, p) containing the parameter samples.
    """
    p = bounds.shape[0]
    # Generate Latin Hypercube samples with random state for reproducibility
    try:
        # Try using the random_state parameter if supported
        lh_samples = lhs(p, samples=n_samples, random_state=random_state)
    except TypeError:
        # If random_state is not supported, use the previously set np.random.seed
        lh_samples = lhs(p, samples=n_samples)
    
    # Scale samples to the specified bounds
    samples = lh_samples * (bounds[:, 1] - bounds[:, 0]) + bounds[:, 0]
    return samples

def main():
    # Parameters defined directly in the script
    model = "BISSE"
    n_samples = 10000  # Number of samples
    output_file = "parameters_BiSSE.txt"
    seed = 8  # Seed for reproducibility
    np.random.seed(seed)
    
    print(f"Generating {n_samples} parameter samples for {model} model")
    print(f"Output file: {output_file}")
    print(f"Random seed: {seed}")
    
    # Define default bounds and parameter names for BiSSE model
    param_names = ['lambda1', 'turnover', 'lambda2_ratio', 'q01_ratio', 'tree_size', 'sampling_frac']
    default_bounds = {
        'lambda1': [0.01, 1.0],
        'turnover': [0.0, 1.0], 
        'lambda2_ratio': [0.1, 1.0],
        'q01_ratio': [0.01, 0.1],
        'tree_size': [200, 500],
        'sampling_frac': [0.01, 1.0]
    }

    # Build bounds array using default values
    bounds_list = []
    for param in param_names:
        lower, upper = default_bounds[param]
        bounds_list.append([lower, upper])
        print(f"  {param}: [{lower}, {upper}]")

    bounds = np.array(bounds_list)

    # Generate parameter samples with seed for reproducibility
    params = generate_parameter_samples(n_samples, bounds, random_state=seed)

    # Extract parameters
    lambda1 = params[:, 0]
    turnover = params[:, 1]
    lambda2_ratio = params[:, 2]
    q01_ratio = params[:, 3]
    tree_size = params[:, 4].astype(int)
    sampling_frac = params[:, 5]

    # Compute intermediate values
    lambda2 = lambda1 * lambda2_ratio
    mu1 = lambda1 * turnover
    mu2 = lambda2 * turnover
    net_rate1 = lambda1 - mu1
    net_rate2 = lambda2 - mu2
    q01 = lambda1 * q01_ratio
    q10 = lambda1 * q01_ratio  # Assuming q10_ratio is the same as q01_ratio

    # Prepare the final parameter array
    index = np.arange(n_samples)

    params_final = np.column_stack((
        index,
        lambda1,
        lambda2,
        turnover,
        sampling_frac,
        tree_size,
        mu1,
        mu2,
        net_rate1,
        net_rate2,
        q01,
        q10,
        lambda2_ratio,
        q01_ratio
    ))

    # Save the final parameters to the specified output file
    np.savetxt(
        output_file,
        params_final,
        delimiter='\t',
        comments='',
        fmt='%f'
    )

    print(f"\nParameter samples for model '{model}' have been saved to {output_file}")
    print(f"Generated parameters shape: {params_final.shape}")

if __name__ == "__main__":
    main()