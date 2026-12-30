"""Independently check saved scores, exact top-10s, labels and aggregates."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from common import DATA, load_data


def verify(result, data):
    if hashlib.sha256((DATA / f"{data['name']}.npz").read_bytes()).hexdigest() != result["embedding_sha256"]:
        raise ValueError("Embedding checksum mismatch")
    similarities = data["vectors"] @ data["docs"].T
    counts = np.zeros(len(data["doc_ids"]), dtype=int)
    doc_indices = {doc_id: i for i, doc_id in enumerate(data["doc_ids"])}
    ndcgs, recalls, margins, top1 = [], [], [], []
    if result["documents"] != len(data["doc_ids"]) or result["queries"] != len(data["query_ids"]):
        raise ValueError("Dataset size mismatch")
    if [q["query_id"] for q in result["per_query"]] != data["query_ids"]:
        raise ValueError("Query order differs from source")
    for i, query in enumerate(result["per_query"]):
        ranking = query["ranking"]
        indices = [doc_indices[row["document_id"]] for row in ranking]
        if len(indices) != 10 or len(set(indices)) != 10:
            raise ValueError("Invalid ranking")
        observed = np.array([row["score"] for row in ranking])
        expected = similarities[i, indices]
        np.testing.assert_allclose(observed, expected, atol=2e-6, rtol=0)
        if np.any(np.diff(observed) > 1e-7):
            raise ValueError("Ranking is not descending")
        if np.partition(similarities[i], -10)[-10] - min(expected) > 2e-6:
            raise ValueError("Ranking omits a higher-scoring document")
        counts[indices] += 1
        labels = data["qrels"][query["query_id"]]
        grades = [labels.get(row["document_id"], 0) for row in ranking]
        discounts = 1 / np.log2(np.arange(2, 12))
        ideal = sorted(labels.values(), reverse=True)[:10]
        dcg = sum((2 ** g - 1) * d for g, d in zip(grades, discounts))
        idcg = sum((2 ** g - 1) * d for g, d in zip(ideal, discounts))
        ndcg = dcg / idcg
        recall = sum(g > 0 for g in grades) / len(labels)
        margin = observed[0] - observed[1]
        np.testing.assert_allclose([query["ndcg10"], query["recall10"], query["margin"]],
                                   [ndcg, recall, margin], atol=1e-10)
        if query["top1_relevant"] != int(grades[0] > 0):
            raise ValueError("Top-1 label mismatch")
        ndcgs.append(ndcg)
        recalls.append(recall)
        margins.append(margin)
        top1.append(int(grades[0] > 0))
    np.testing.assert_array_equal(result["document_occurrences"], counts)
    np.testing.assert_allclose([result["ndcg10_mean"], result["recall10_mean"]],
                               [np.mean(ndcgs), np.mean(recalls)], atol=1e-10)
    np.testing.assert_allclose(result["top1_relevant_fraction"], np.mean(top1), atol=1e-10)
    rho = np.corrcoef(rankdata(margins), rankdata(np.round(ndcgs, 12)))[0, 1]
    np.testing.assert_allclose(result["margin_ndcg10_spearman"], rho, atol=1e-10)
    if result["documents_returned"] != np.count_nonzero(counts) or result["max_top10_occurrences"] != counts.max():
        raise ValueError("Exposure summary mismatch")
    print(f"{data['name']}: {len(ndcgs)} rankings, scores, qrels and exposure verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    args = parser.parse_args()
    payload = json.loads(args.summary.read_text())
    for result in payload["datasets"]:
        verify(result, load_data(result["dataset"]))


if __name__ == "__main__":
    main()
