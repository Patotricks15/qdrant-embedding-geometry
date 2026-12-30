"""Two-dataset exact-search replication of the geometry pilot."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import requests
import scipy
from scipy.stats import spearmanr

from common import BASE, DATA, SEED, collection, load_data, metrics, search


def bootstrap(values, statistic, seed=SEED, samples=2000):
    """Query-level percentile interval; undefined resamples are discarded."""
    values = np.asarray(values)
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(samples):
        sample = values[rng.integers(0, len(values), len(values))]
        estimate = float(statistic(sample))
        if np.isfinite(estimate):
            estimates.append(estimate)
    if len(estimates) < samples * .95:
        raise ValueError("Too many undefined bootstrap estimates")
    return [float(x) for x in np.percentile(estimates, [2.5, 97.5])]


def margin_rho(values):
    ndcg = np.round(values[:, 1], 12)
    if np.ptp(values[:, 0]) == 0 or np.ptp(ndcg) == 0:
        return float("nan")
    return float(spearmanr(values[:, 0], ndcg).statistic)


def summarize(data, rankings):
    if len(rankings) != len(data["query_ids"]) or any(len(row) != 10 for row in rankings):
        raise ValueError("Expected exactly ten results for every query")
    ndcg, recall = metrics(rankings, data)
    margins = np.array([row[0][1] - row[1][1] for row in rankings])
    occurrence = np.zeros(len(data["doc_ids"]), dtype=int)
    top1_relevant = []
    for qi, row in enumerate(rankings):
        ids = [idx for idx, _ in row]
        if len(set(ids)) != 10 or any(idx < 0 or idx >= len(occurrence) for idx in ids):
            raise ValueError("Invalid or duplicate document ID in ranking")
        occurrence[ids] += 1
        top1_relevant.append(int(data["doc_ids"][ids[0]] in data["qrels"][data["query_ids"][qi]]))
    values = np.column_stack((margins, ndcg))
    return {
        "dataset": data["name"],
        "documents": len(occurrence),
        "queries": len(ndcg),
        "embedding_sha256": hashlib.sha256((DATA / f"{data['name']}.npz").read_bytes()).hexdigest(),
        "embedding_metadata": data["metadata"],
        "ndcg10_mean": float(ndcg.mean()),
        "ndcg10_mean_ci95": bootstrap(ndcg, np.mean),
        "recall10_mean": float(recall.mean()),
        "recall10_mean_ci95": bootstrap(recall, np.mean),
        "margin_ndcg10_spearman": margin_rho(values),
        "margin_ndcg10_spearman_ci95": bootstrap(values, margin_rho),
        "top1_relevant_fraction": float(np.mean(top1_relevant)),
        "documents_returned": int(np.count_nonzero(occurrence)),
        "max_top10_occurrences": int(occurrence.max()),
        "document_occurrences": occurrence.tolist(),
        "per_query": [
            {"query_id": qid, "margin": float(margins[i]), "ndcg10": float(ndcg[i]),
             "recall10": float(recall[i]), "top1_relevant": top1_relevant[i],
             "ranking": [{"document_id": data["doc_ids"][idx], "score": score}
                         for idx, score in rankings[i]]}
            for i, qid in enumerate(data["query_ids"])
        ],
    }


def draw(results, path):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for row, result in enumerate(results):
        queries = result["per_query"]
        axes[row, 0].scatter([q["margin"] for q in queries], [q["ndcg10"] for q in queries],
                             alpha=.35, s=12)
        axes[row, 0].set(xlabel="Top-1 − top-2 cosine score", ylabel="nDCG@10",
                         title=f"{result['dataset']}: ρ = {result['margin_ndcg10_spearman']:.3f}")
        counts = np.asarray(result["document_occurrences"])
        x = np.arange(1, counts.max() + 1)
        axes[row, 1].step(x, [np.mean(counts >= n) for n in x], where="mid")
        axes[row, 1].set_yscale("log")
        axes[row, 1].set(xlabel="At least this many top-10 appearances",
                         ylabel="Fraction of all documents (log)",
                         title=f"{result['dataset']}: document exposure")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--from-summary", type=Path, help="Reanalyze saved rankings without a server")
    args = parser.parse_args()
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        raise FileExistsError(f"Refusing to overwrite: {args.output}")
    if args.from_summary:
        source = json.loads(args.from_summary.read_text())
        version = source["qdrant"]
        saved = {item["dataset"]: item for item in source["datasets"]}
    else:
        response = requests.get(BASE + "/", timeout=10)
        response.raise_for_status()
        version = response.json()
    results = []
    for dataset in ("scifact", "nfcorpus"):
        data = load_data(dataset)
        if args.from_summary:
            digest = hashlib.sha256((DATA / f"{dataset}.npz").read_bytes()).hexdigest()
            if digest != saved[dataset]["embedding_sha256"]:
                raise ValueError("Saved rankings refer to different embedding bytes")
            ids = {doc_id: i for i, doc_id in enumerate(data["doc_ids"])}
            rows = saved[dataset]["per_query"]
            if [row["query_id"] for row in rows] != data["query_ids"]:
                raise ValueError("Saved query IDs do not match the dataset")
            rankings = [[(ids[p["document_id"]], p["score"]) for p in row["ranking"]]
                        for row in rows]
        else:
            with collection(data["docs"]) as name:
                rankings, _ = search(name, data["vectors"], limit=10, exact=True)
        result = summarize(data, rankings)
        results.append(result)
        print(f"{dataset}: nDCG@10={result['ndcg10_mean']:.4f}, "
              f"rho={result['margin_ndcg10_spearman']:.4f}", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    payload = {
        "description": ("Exact cosine search; nDCG rounded to 12 decimals for Spearman ties; "
                        "query-level percentile bootstrap, 2000 resamples."),
        "seed": SEED, "qdrant": version, "python": platform.python_version(),
        "numpy": np.__version__, "scipy": scipy.__version__, "matplotlib": matplotlib.__version__,
        "ranking_provenance": ("Saved Qdrant rankings, reanalyzed" if args.from_summary
                               else "Qdrant exact-search response"),
        "datasets": results,
    }
    (args.output / "summary.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    draw(results, args.output / "figure.png")
    subprocess.run([sys.executable, str(Path(__file__).with_name("verify_expanded.py")),
                    str(args.output / "summary.json")], check=True)


if __name__ == "__main__":
    main()
