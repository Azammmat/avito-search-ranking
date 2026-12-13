import unittest

import numpy as np
import pandas as pd

from avito_rank.data import BASE, HISTORY
from avito_rank.features import ALL, HASH, features


class FeatureTests(unittest.TestCase):
    def test_query_boundaries_and_missing_text(self):
        frame = pd.DataFrame(0.0, index=range(4), columns=BASE + HISTORY)
        frame["search_id"] = ["a", "a", "b", "b"]
        frame["item_id"] = ["1", "2", "1", "2"]
        frame["pctr"] = [0.1, 0.5, 0.5, 0.6]
        frame["query"] = ["колёса 13", "колёса 13", None, None]
        frame["title"] = ["колеса 13", "колеса", None, "[скрыто]"]
        idf = np.ones(HASH.n_features, dtype="float32")
        combined = features(frame, ALL, idf)
        per_query = np.vstack([features(part, ALL, idf) for _, part in frame.groupby("search_id")])
        np.testing.assert_allclose(combined, per_query, equal_nan=True)
        np.testing.assert_allclose(combined[:, ALL.index("pctr_percentile")], [0.5, 1, 0.5, 1])
        self.assertAlmostEqual(combined[0, ALL.index("char_tfidf")], 1.0, places=5)
        self.assertEqual(combined[1, ALL.index("digit_coverage")], 0)
        self.assertEqual(combined[3, ALL.index("char_tfidf")], 0)
