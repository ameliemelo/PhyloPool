#!/usr/bin/env python3

import numpy as np
import pandas as pd
from ete3 import Tree
import os

# -----------------------------
# Chain-based summary statistics
# -----------------------------

def compute_chain(node, order=4):
    chain = []
    contin = True

    while len(chain) < order and contin:
        children_dist = [child.dist for child in node.children]

        chain.append(min(children_dist))
        node = node.children[children_dist.index(min(children_dist))]

        if node.is_leaf():
            contin = False

    return chain


def compute_chain_stats(tre, order=4):

    chain_sumlengths = []

    for node in tre.traverse():
        if getattr(node, 'height', 0) > (order - 1):
            node_chain = compute_chain(node, order=order)
            if len(node_chain) == order:
                chain_sumlengths.append(sum(node_chain))

    # ---------------- 14 features ----------------
    # 1) count
    out = [len(chain_sumlengths)]

    if len(chain_sumlengths) > 1:
        arr = np.array(chain_sumlengths)

        # 2) mean
        out.append(np.mean(arr))

        # 3–13) deciles (11 values)
        out.extend(np.percentile(arr, np.arange(0, 101, 10)))

        # 14) variance
        out.append(np.var(arr))

    else:
        out = [0] * 14

    return out


# -----------------------------
# MAIN BATCH PROCESSING
# -----------------------------

col_chains = [
    "number_sumchain", "mean_sumchain",
    "p0", "p10", "p20", "p30", "p40",
    "p50", "p60", "p70", "p80", "p90", "p100",
    "var_sumchain"
]

for i in range(1, 12):

    infile = f"output_trees{i}.nhx"
    outfile = f"chains_output_trees{i}.csv"

    print(f"Processing {infile} ...")

    if not os.path.isfile(infile):
        raise FileNotFoundError(f"Input tree file does not exist: {infile}")

    with open(infile, "r") as f:
        forest = f.read().replace("\n", "")
        trees = forest.split(";")

    results = []

    for t in trees:
        if len(t.strip()) == 0:
            continue

        tree = Tree(t + ";", format=1)

        # IMPORTANT: height is required to filter nodes
        for node in tree.traverse("postorder"):
            if node.is_leaf():
                node.add_feature("height", 0)
            else:
                node.add_feature(
                    "height",
                    max([getattr(c, "height", 0) for c in node.children]) + 1
                )

        stats = compute_chain_stats(tree, order=4)
        results.append(stats)

    df = pd.DataFrame(results, columns=col_chains)
    os.makedirs(os.path.dirname(outfile), exist_ok=True)
    df.to_csv(outfile, index=False)

    print(f"Saved: {outfile}")