# PhyloPool: Understanding Graph Neural Networks for Likelihood-Free Inference in Diversification Models

<p align="center">
  <img src="https://github.com/user-attachments/assets/e5810315-3d64-471b-8824-0bf8cb58ba1d" alt="Logo" width="400"/>
</p>


This repository contains the code for phylogeny generation, data
encoding, and neural-network inference under the **BiSSE** and **CRBD**
models for our paper : 

## Requirements

-   **Python** 3.12.7 --- package versions are listed in
    `requirements.txt`.
-   **R** 4.4.3 --- package versions are listed in
    `r_packages_with_versions.txt`.

## Repository structure

``` text
BiSSE/
├── creation_phylo/   Parameter generation, simulation, and encoding scripts
├── network/          Neural-network implementations
├── checkpoints/      Trained model checkpoints

CRBD/
├── creation_phylo/   Phylogeny generation and conversion scripts
├── network/          Neural-network implementations
├── checkpoints/      Trained model checkpoints
```

## Workflow

### CRBD

1.  **Generate and convert phylogenies**\
    From `CRBD/creation_phylo/`, run `01_generate-phylogeny.R` followed
    by `02_convert-phylogeny.R`.

2.  **Run neural-network inference**\
    The different model architectures are available in `CRBD/network/`.
    Use the corresponding checkpoints from `CRBD/checkpoints/`.

### BiSSE

1.  **Generate phylogenies**\
    The scripts are located in `BiSSE/creation_phylo/`. Run
    `generate_parameters.py` to generate parameter samples, then use
    `BiSSE_simulator.R` to simulate phylogenies.

2.  **Encode phylogenies**\
    Available encoding scripts include `CDV_encoding.py`,
    `graph_encoding.R`, `ltt_encoding.R`, `sumstat_encoding.R`, and
    `add_sumstat_chain.py`.

3.  **Run neural-network inference**\
    The different model architectures are available in `BiSSE/network/`.
    Use the corresponding checkpoints from `BiSSE/checkpoints/`.

## Datasets

To use the phylogenetic trees from the project, download the datasets
from [Dryad]((https://doi.org/10.5061/dryad.g4f4qrg2t) and place the
files in the locations expected by the scripts.
