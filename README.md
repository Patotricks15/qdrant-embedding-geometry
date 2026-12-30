# Embedding geometry and retrieval outcomes

An exploratory study of whether score separation is associated with retrieval quality and how unevenly documents appear in results. It uses exact cosine search in a local Qdrant server, not simulated search. The original [SciFact pilot](results/summary.json) and its [figure](results/figure.png) are preserved; the expanded study repeats the analysis on SciFact and adds NFCorpus.

## Design

For each judged BEIR test query, retrieve 10 documents using exact cosine search. Compute graded nDCG@10, recall@10, and the top-1 minus top-2 score margin. Calculate Spearman's rank correlation between margin and nDCG@10 across queries. Count each document's appearances in the top 10 across all test queries, **including documents never returned**. These occurrence counts describe exposure, not a causal explanation of hubness.

Both datasets use the same [`all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, attention-mask mean pooling, 256-token truncation and L2 normalization. Documents are title plus text. Search uses Qdrant v1.21.0 (local image ID `sha256:2cbc4543e574deb7df55e41eea0acfe577765ed5c3eebd850e9b6000466aeb23`) with exact search requested, m=16, ef_construct=100, indexing threshold 1 KB and full-scan threshold 10 KB; these are not default planner settings. The complete index is awaited before querying. Positive test qrels define relevant documents and supply graded gains `2^grade - 1`.

For Spearman correlation, nDCG values are rounded to 12 decimal places before ranking so that floating-point summation differences do not split mathematical ties. We report 95% percentile bootstrap intervals based on 2,000 resamples of **queries**, with seed 2026, separately for each dataset and statistic. They quantify query-sampling uncertainty conditional on this corpus, model, and judgment set; they are not document-sampling or cross-dataset intervals. No hypothesis test, multiple-comparison correction, or causal interpretation is claimed.

## Expanded results

| Dataset | Queries | Mean nDCG@10 (95% CI) | Margin–nDCG Spearman ρ (95% CI) | Documents returned / corpus | Maximum appearances |
|---|---:|---:|---:|---:|---:|
| SciFact | 300 | 0.645 (0.600–0.692) | 0.549 (0.469–0.626) | 2,004 / 5,183 | 6 |
| NFCorpus | 323 | 0.317 (0.284–0.353) | 0.224 (0.126–0.320) | 1,918 / 3,633 | 12 |

Both datasets show a positive association in this sample, weaker on NFCorpus. Differences in judgments and query sets preclude attributing the difference to a single cause. Mean recall@10 is 0.783 and 0.155, respectively.

![Margins, relevance and document exposure](results-expanded/figure.png)

The measured results, per-query IDs, top-10 rankings and scores, document occurrence counts, dataset/model metadata, and software versions are in [the expanded summary](results-expanded/summary.json). The figure plots margin versus nDCG and the complementary distribution of document appearances.

An initial independent check exposed a floating-point tie-handling discrepancy in the correlation calculation. The published analysis was recomputed from the saved Qdrant rankings using the tie rule above; the rankings were not regenerated.

## Reproducibility

Data and model weights are not committed. The scripts use the BEIR public archives, verified by the SHA-256 values in `common.py`, and the model revision above. The `.npz` metadata, archive-to-embedding ID order, vector dimensions, finiteness and normalization are checked before running. The summary records the SHA-256 of each exact `.npz` file used here. That file hash is provenance for these bytes, not a promise that re-encoding or ZIP serialization is bitwise identical on another machine.

For an independently provisioned Python environment, dependencies are pinned in `requirements.txt`; run `python -m unittest -v`. Download the archives with `python download_data.py` and generate each dataset with:

```bash
python prepare.py --dataset scifact --output data/scifact.npz --threads 3
python prepare.py --dataset nfcorpus --output data/nfcorpus.npz --threads 3
```

The download and model preparation commands require external resources unless the archives and pinned model revision are already cached. This study used locally available archives, vectors, dependencies and Docker image; it did not download them during the expanded run.

On Linux with Docker, `flock`, `taskset`, `curl` and the already-present `qdrant/qdrant:v1.21.0` image, run:

```bash
LOCK_FILE=/absolute/path/to/shared-compute.lock PYTHON=/absolute/path/to/python \
  bash run_expanded.sh results-reproduced
```

The script holds the lock for server creation, experiment, independent verification and cleanup. It creates a uniquely named disposable container on an ephemeral loopback port, restricts it and Python to at most three shared CPUs, limits numerical-library threads to three, refuses to pull an image, and stops only the container it created. It does not overwrite a nonempty output directory. Set the lock to the one used by other jobs on the machine. On other platforms, launch an equivalent **dedicated** local Qdrant instance and run `expanded_study.py --output ...` followed by `verify_expanded.py .../summary.json`. Never use a shared or production server.

The independent verifier recomputes all query-document dot products, checks the saved top-10 sets and scores within a floating-point tolerance, and recalculates qrel metrics, exposure counts and Spearman correlation. Ties within tolerance are accepted. It does not prove the provenance of the embeddings or the correctness of their original encoding.

## Limitations

This is an observational, descriptive analysis, not a benchmark of HNSW, latency, quantization or Qdrant defaults. Both datasets are biomedical and use one model and one test split; different corpora, encoders or query populations can produce different associations. BEIR relevance judgments are incomplete, so an unjudged document is treated as nonrelevant and measured quality may underestimate true relevance. Query dependence, ties and finite-sample effects limit bootstrap interpretation. The document exposure plot depends on the specific query set and is not an intrinsic measure of corpus geometry. No confidence interval covers uncertainty in the embedding model or label construction.

## References

- [BEIR benchmark](https://arxiv.org/abs/2104.08663); [SciFact](https://huggingface.co/datasets/BeIR/scifact) and [NFCorpus](https://huggingface.co/datasets/BeIR/nfcorpus).
- [Radovanović et al., Hubs in Space](https://jmlr.org/papers/v11/radovanovic10a.html).
