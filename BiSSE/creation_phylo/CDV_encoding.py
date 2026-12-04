#!/usr/bin/env python3

import sys
import os
import random
import numpy as np
import pandas as pd

from ete3 import Tree


# ============================================================
# Parameters
# ============================================================

MAX_TIPS = 500

random.seed(42)

sys.setrecursionlimit(100000)


# ============================================================
# Read tip states from NHX
# ============================================================

def set_attribs(tree):
    """
    Extract t_s from NHX annotations of tips.

    Expected format:
        [&&NHX:t_s=1]
        [&&NHX:t_s=2]

    Adds:
        leaf.t_s = 1 or 2
    """

    for node in tree.traverse():

        if not node.is_leaf():
            continue

        name = node.name

        if "t_s=1" in name:
            node.add_feature("t_s", 1)

        elif "t_s=2" in name:
            node.add_feature("t_s", 2)

        else:
            raise ValueError(
                f"Tip '{name}' has no t_s state."
            )


# ============================================================
# Average branch length
# ============================================================

def get_average_branch_length(tree):
    """
    Compute the mean branch length.

    The root is excluded because it does not represent a branch.

    This value is kept as the normalization factor.
    """

    branch_lengths = [
        node.dist
        for node in tree.traverse()
        if not node.is_root()
    ]

    if len(branch_lengths) == 0:
        raise ValueError("Tree contains no branches.")

    return float(np.mean(branch_lengths))


# ============================================================
# Rescale tree
# ============================================================

def rescale_tree(tree, normalization_factor):
    """
    Divide all branch lengths by the mean branch length.

    After rescaling, the mean branch length is approximately 1.
    """

    if normalization_factor <= 0:
        raise ValueError(
            f"Invalid normalization factor: {normalization_factor}"
        )

    for node in tree.traverse():

        if not node.is_root():
            node.dist /= normalization_factor


# ============================================================
# Distances to root
# ============================================================

def add_dist_to_root(tree):
    """
    Compute the distance from the root for every node.

    Root:
        0

    Other nodes:
        parent distance to root + branch length

    Returns:
        tree_height
    """

    tree_height = 0.0

    for node in tree.traverse("preorder"):

        if node.is_root():

            node.add_feature(
                "dist_to_root",
                0.0
            )

        else:

            node.add_feature(
                "dist_to_root",
                node.up.dist_to_root + node.dist
            )

            if node.is_leaf():
                tree_height = node.dist_to_root

    return tree_height


# ============================================================
# Ladderization
# ============================================================

def get_ladderized_children(node):
    """
    Ladderize a binary tree.

    LEFT child:
        child further from the root

    RIGHT child:
        child closer to the root

    If both children have the same distance to the root,
    their order is randomized.
    """

    children = node.children

    if len(children) != 2:
        raise ValueError(
            "The CDV encoding requires a strictly binary tree."
        )

    child0 = children[0]
    child1 = children[1]

    dist0 = child0.dist_to_root
    dist1 = child1.dist_to_root

    if dist0 > dist1:
        return child0, child1

    elif dist1 > dist0:
        return child1, child0

    else:
        # Same distance: random attribution
        if random.choice([True, False]):
            return child0, child1
        else:
            return child1, child0


# ============================================================
# Inorder traversal
# ============================================================

def traverse_inorder(node):
    """
    Classical recursive inorder traversal.

    For an internal node:

        left subtree
        node
        right subtree

    The tree is ladderized before traversal.
    """

    if node.is_leaf():
        yield node
        return

    left, right = get_ladderized_children(node)

    yield from traverse_inorder(left)
    yield node
    yield from traverse_inorder(right)


# ============================================================
# CDV encoding
# ============================================================

def encode_cdv(tree):
    """
    CDV encoding following the description in the paper.

    Ladderized tree + inorder traversal.

    Internal node:
        distance to root

    First visited tip:
        distance to root

    Subsequent tips:
        distance to parent

    BiSSE:
        tip states are stored in the same traversal order.

    Returns:
        nodes
        tips
        states
    """

    nodes = []
    tips = []
    states = []

    first_tip = True

    for node in traverse_inorder(tree):

        # ----------------------------------------------------
        # TIP
        # ----------------------------------------------------

        if node.is_leaf():

            # The FIRST tip uses its distance to the root.
            if first_tip:

                tips.append(
                    float(node.dist_to_root)
                )

                first_tip = False

            # All subsequent tips use their distance
            # to their parent.
            else:

                tips.append(
                    float(node.dist)
                )

            # State follows exactly the same tip order
            states.append(
                float(node.t_s)
            )

        # ----------------------------------------------------
        # INTERNAL NODE
        # ----------------------------------------------------

        else:

            # Internal nodes always use their
            # distance to the root.
            nodes.append(
                float(node.dist_to_root)
            )

    return nodes, tips, states


# ============================================================
# Padding
# ============================================================

def pad_to_length(values, target_length):
    """
    Pad a vector with zeros AT THE END.

    Padding is performed independently for each component.
    """

    if len(values) > target_length:

        raise ValueError(
            f"Vector contains {len(values)} values, "
            f"but maximum is {target_length}."
        )

    return values + [
        0.0
    ] * (target_length - len(values))


# ============================================================
# Process one tree
# ============================================================

def process_tree(tree_string, tree_number):
    """
    Process one phylogenetic tree.
    """

    tree = Tree(
        tree_string + ";",
        format=1
    )

    # --------------------------------------------------------
    # Read tip states
    # --------------------------------------------------------

    set_attribs(tree)

    n_tips = len(tree.get_leaves())

    # --------------------------------------------------------
    # Number of tips
    # --------------------------------------------------------

    if n_tips > MAX_TIPS:

        raise ValueError(
            f"Tree {tree_number}: {n_tips} tips, "
            f"but MAX_TIPS={MAX_TIPS}."
        )

    # --------------------------------------------------------
    # Normalization
    #
    # IMPORTANT:
    # The factor is calculated BEFORE rescaling.
    # --------------------------------------------------------

    normalization_factor = (
        get_average_branch_length(tree)
    )

    # Rescale branches so mean branch length = 1
    rescale_tree(
        tree,
        normalization_factor
    )

    # --------------------------------------------------------
    # Distances to root AFTER normalization
    # --------------------------------------------------------

    tree_height = add_dist_to_root(tree)

    # --------------------------------------------------------
    # CDV encoding
    # --------------------------------------------------------

    nodes, tips, states = encode_cdv(tree)

    # --------------------------------------------------------
    # Sanity checks
    # --------------------------------------------------------

    expected_nodes = n_tips - 1

    if len(nodes) != expected_nodes:

        raise ValueError(
            f"Tree {tree_number}: expected "
            f"{expected_nodes} internal-node values, "
            f"got {len(nodes)}."
        )

    if len(tips) != n_tips:

        raise ValueError(
            f"Tree {tree_number}: expected "
            f"{n_tips} tip values, "
            f"got {len(tips)}."
        )

    if len(states) != n_tips:

        raise ValueError(
            f"Tree {tree_number}: expected "
            f"{n_tips} states, "
            f"got {len(states)}."
        )

    # --------------------------------------------------------
    # IMPORTANT:
    #
    # Padding is performed SEPARATELY.
    #
    # nodes:
    #     n-1 values + zeros
    #
    # tips:
    #     n values + zeros
    #
    # states:
    #     n values + zeros
    # --------------------------------------------------------

    nodes_padded = pad_to_length(
        nodes,
        MAX_TIPS
    )

    tips_padded = pad_to_length(
        tips,
        MAX_TIPS
    )

    states_padded = pad_to_length(
        states,
        MAX_TIPS
    )

    # --------------------------------------------------------
    # Final encoding
    #
    # 0:499
    #     internal-node distances
    #
    # 500:999
    #     tip distances
    #
    # 1000:1499
    #     tip states
    #
    # 1500
    #     normalization factor
    # --------------------------------------------------------

    encoding = (
        nodes_padded
        + tips_padded
        + states_padded
        + [normalization_factor]
    )

    if len(encoding) != 1501:

        raise ValueError(
            f"Tree {tree_number}: final encoding has "
            f"{len(encoding)} values instead of 1501."
        )

    return (
        encoding,
        n_tips,
        tree_height,
        normalization_factor
    )


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser(
        description="CDV encoding for BiSSE trees"
    )

    parser.add_argument(
        "file_index",
        type=int,
        help="File index (1-11)"
    )

    args = parser.parse_args()

    file_index = args.file_index

    if file_index < 1 or file_index > 11:

        print(
            "Error: file_index must be an integer "
            "between 1 and 11"
        )

        sys.exit(1)

    # --------------------------------------------------------
    # Files
    # --------------------------------------------------------

    tree_file = (
        f"creation_bisse/big/"
        f"output_trees{file_index}.nhx"
    )

    output_file = (
        f"creation_bisse/big/CDV/"
        f"CDV_1500_encoding{file_index}.csv"
    )

    print(
        f"Processing file index: {file_index}"
    )

    print(
        f"Input file: {tree_file}"
    )

    print(
        f"Output file: {output_file}"
    )

    # --------------------------------------------------------
    # Check input
    # --------------------------------------------------------

    if not os.path.exists(tree_file):

        print(
            f"Error: Input file {tree_file} "
            f"does not exist"
        )

        sys.exit(1)

    os.makedirs(
        os.path.dirname(output_file),
        exist_ok=True
    )

    # --------------------------------------------------------
    # Read trees
    # --------------------------------------------------------

    with open(
        tree_file,
        "r"
    ) as file:

        forest = file.read().replace(
            "\n",
            ""
        )

    tree_strings = forest.split(";")

    tree_strings = [
        tree
        for tree in tree_strings
        if tree.strip()
    ]
    print(
        f"Found {len(tree_strings)} trees in the input file."
    )

    # --------------------------------------------------------
    # Encode trees
    # --------------------------------------------------------

    all_encodings = []

    for i, tree_string in enumerate(
        tree_strings
    ):

        encoding, n_tips, tree_height, norm_factor = (
            process_tree(
                tree_string,
                i + 1
            )
        )

        all_encodings.append(
            encoding
        )

    # --------------------------------------------------------
    # Create dataframe
    # --------------------------------------------------------

    result = pd.DataFrame(
        all_encodings,
        columns=[
            f"id_{i}"
            for i in range(1501)
        ]
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    result.to_csv(
        output_file,
        sep="\t",
        index=True,
        index_label="Index"
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print()
    print("Encoding completed!")
    print(
        f"Number of trees: {len(result)}"
    )
    print(
        f"Encoding shape: {result.shape}"
    )

    print()
    print("Encoding structure:")
    print(
        "  id_0 - id_499      : "
        "internal-node distances"
    )
    print(
        "  id_500 - id_999    : "
        "tip distances"
    )
    print(
        "  id_1000 - id_1499  : "
        "tip states"
    )
    print(
        "  id_1500             : "
        "normalization factor"
    )

    print()
    print(
        f"Output saved to: {output_file}"
    )