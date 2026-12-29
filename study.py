"""Independent Qdrant research pilot."""
from __future__ import annotations
import argparse
import os
import re
import subprocess
import time
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from common import SEED, api, collection, load_data, metrics, overlap, search, wait_indexed, write_result


def geometry(data, output):
    with collection(data["docs"]) as name:
        rankings, _ = search(name, data["vectors"], limit=10, exact=True)
    ndcg, _ = metrics(rankings, data)
    occurrence = np.zeros(len(data["docs"]), dtype=int)
    margins = []
    for row in rankings:
        for idx, _ in row:
            occurrence[idx] += 1
        margins.append(row[0][1] - row[1][1])
    rho = spearmanr(margins, ndcg).statistic
    result = {"dataset": data["name"], "spearman_margin_ndcg10": float(rho),
              "unique_returned_documents": int(np.count_nonzero(occurrence)),
              "max_occurrences": int(occurrence.max()), "ndcg10": float(ndcg.mean()),
              "margins": [float(x) for x in margins], "per_query_ndcg10": ndcg.tolist(),
              "document_occurrences": occurrence.tolist()}
    def draw(path):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].scatter(margins, ndcg, alpha=.3, s=12)
        axes[0].set(xlabel="Cosine similarity margin: top-1 minus top-2", ylabel="nDCG@10")
        axes[1].hist(occurrence, bins=np.arange(occurrence.max() + 2) - .5)
        axes[1].set_yscale("log")
        axes[1].set(xlabel="Number of top-10 appearances", ylabel="Document count (log)")
        fig.tight_layout()
        fig.savefig(path, dpi=160)
        plt.close(fig)
    write_result(output, result, draw)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("scifact", "nfcorpus"), default="scifact")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    geometry(load_data(args.dataset), args.output)
