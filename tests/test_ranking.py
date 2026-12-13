import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch
from pathlib import Path

import numpy as np
import pandas as pd

from avito_rank.data import FIELDS, batches
from avito_rank.metrics import ranking_metrics
from avito_rank.predict import align


class RankingTests(unittest.TestCase):
    def test_linear_gain_ties_and_empty_search(self):
        # Two tied scores, already sorted by item_id. A second all-zero search is excluded.
        result = ranking_metrics([1, 3, 0], [0, 0, 5], [2, 1])
        discount = 1 / np.log2(3)
        self.assertAlmostEqual(result["ndcg10"], (1 + 3 * discount) / (3 + discount))
        self.assertEqual(result["searches"], 1)

    def test_cutoff_and_equal_query_weight(self):
        target = [0] * 10 + [3, 1]
        result = ranking_metrics(target, np.zeros(12), [11, 1])
        self.assertEqual(result["ndcg10"], 0.5)
        self.assertEqual(result["contact_recall10"], 0)

    def test_groups_survive_csv_chunk_boundary(self):
        with TemporaryDirectory() as tmp, patch("avito_rank.data.RAW", Path(tmp)):
            frame = pd.DataFrame(0, index=range(5), columns=FIELDS)
            frame["search_id"] = ["a", "a", "a", "b", "b"]
            frame["item_id"] = ["2", "10", "1", "x", "y"]
            frame.to_csv(Path(tmp) / "test.csv.gz", index=False)
            chunks = list(batches("test", chunk_size=2))
            self.assertEqual([list(f.item_id) for f in chunks], [["1", "10", "2"], ["x", "y"]])

    def test_align_by_keys_and_reject_invalid_results(self):
        frame = pd.DataFrame({"search_id": ["q", "q"], "item_id": ["2", "1"], "score": [7, 5]})
        self.assertEqual(align(frame, frame.iloc[::-1]).score.tolist(), [7, 5])
        for invalid in [frame.iloc[:1], frame.assign(score=np.inf), frame.assign(item_id=["2", "3"]),
                        frame.assign(item_id="2")]:
            with self.assertRaises(ValueError):
                align(frame, invalid)
