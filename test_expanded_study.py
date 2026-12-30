import unittest
from unittest.mock import patch

import numpy as np

from expanded_study import bootstrap, margin_rho, summarize
from verify_expanded import verify


class ExpandedStudyTests(unittest.TestCase):
    def test_bootstrap_is_reproducible_and_uses_whole_rows(self):
        values = np.column_stack((np.arange(8), np.arange(8)))
        first = bootstrap(values, margin_rho, seed=3, samples=100)
        self.assertEqual(first, bootstrap(values, margin_rho, seed=3, samples=100))
        np.testing.assert_allclose(first, [1, 1])
        with self.assertRaises(ValueError):
            bootstrap(np.ones((4, 2)), margin_rho, samples=10)

    def test_spearman_treats_roundoff_in_equal_ndcg_as_ties(self):
        values = np.array([[0, .5], [1, .5 + 1e-14], [2, 1.]])
        self.assertAlmostEqual(margin_rho(values), np.sqrt(3) / 2)

    @patch("expanded_study.bootstrap", return_value=[0.0, 1.0])
    @patch("pathlib.Path.read_bytes", return_value=b"test vectors")
    def test_summary_tracks_exposure_and_labels(self, _read, _bootstrap):
        data = {"name": "fixture", "metadata": {}, "doc_ids": [str(i) for i in range(11)],
                "query_ids": ["a", "b"], "qrels": {"a": {"0": 1}, "b": {"10": 1}}}
        rankings = [[(i, 1 - i / 20) for i in range(10)],
                    [(i, 1 - i / 20) for i in range(1, 11)]]
        result = summarize(data, rankings)
        self.assertEqual(result["documents_returned"], 11)
        self.assertEqual(result["max_top10_occurrences"], 2)
        self.assertEqual(result["document_occurrences"], [1] + [2] * 9 + [1])
        self.assertEqual([q["top1_relevant"] for q in result["per_query"]], [1, 0])
        self.assertEqual(result["per_query"][1]["ranking"][-1]["document_id"], "10")

    def test_rejects_short_or_duplicate_rankings(self):
        data = {"query_ids": ["a"], "doc_ids": [str(i) for i in range(10)],
                "qrels": {"a": {"0": 1}}}
        with self.assertRaises(ValueError):
            summarize(data, [[(0, 1.0)]])
        with self.assertRaises(ValueError):
            summarize(data, [[(0, 1.0)] * 10])

    @patch("expanded_study.bootstrap", return_value=[0.0, 1.0])
    @patch("pathlib.Path.read_bytes", return_value=b"test vectors")
    def test_verifier_rejects_a_modified_score(self, _read, _bootstrap):
        docs = np.column_stack((np.arange(11, dtype=float) ** 2, np.ones(11)))
        data = {"name": "fixture", "metadata": {}, "doc_ids": [str(i) for i in range(11)],
                "query_ids": ["a", "b"], "qrels": {"a": {"10": 1}, "b": {"1": 1}},
                "docs": docs, "vectors": np.array([[1., 0.], [-1., 0.]])}
        rankings = [[(i, float(i * i)) for i in range(10, 0, -1)],
                    [(i, float(-i * i)) for i in range(10)]]
        result = summarize(data, rankings)
        verify(result, data)
        result["per_query"][0]["ranking"][0]["score"] += .1
        with self.assertRaises(AssertionError):
            verify(result, data)


if __name__ == "__main__":
    unittest.main()
