"""Synthetic tests of training-only fitting and unseen categories."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]


def load_module(project):
    spec = importlib.util.spec_from_file_location(
        project + "_preprocessing", ROOT / project / "preprocessing.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PreprocessingTests(unittest.TestCase):
    def test_census(self):
        data = pd.DataFrame({"age": np.arange(40), "workclass": ["a", "b"] * 20,
                             "income": ["low", "high"] * 20})
        train, test = train_test_split(data, test_size=.15, random_state=0,
                                       stratify=data["income"])
        data.loc[test.index, "workclass"] = "unseen"
        x_train, x_test, y_train, y_test, fitted = load_module("Census").prepare_census(data)
        self.assertEqual((len(x_train), len(x_test)), (34, 6))
        self.assertEqual(x_train.shape[1], x_test.shape[1])
        self.assertNotIn("unseen", fitted.named_transformers_["categories"].categories_[0])
        self.assertAlmostEqual(fitted.named_transformers_["numbers"].mean_[0],
                               train["age"].mean())
        self.assertEqual(len(y_test), 6)

    def test_credit(self):
        data = pd.DataFrame({"age": np.arange(1, 41, dtype=float),
                             "income": np.arange(40) * 1000.,
                             "loan": np.arange(40) * 10.,
                             "default": [0, 1] * 20})
        train, test = train_test_split(data, test_size=.25, random_state=0,
                                       stratify=data["default"])
        data.loc[test.index, "age"] = 10000
        data.loc[train.index[0], "age"] = -1
        x_train, x_test, y_train, y_test, fitted = load_module("Credit-Data").prepare_credit(data)
        expected = data.loc[train.index, "age"].where(lambda x: x > 0).mean()
        self.assertAlmostEqual(fitted.named_steps["imputer"].statistics_[0], expected)
        self.assertEqual(x_train.shape, (30, 3))
        self.assertEqual(x_test.shape, (10, 3))
        self.assertTrue(np.isfinite(x_train).all())
        self.assertTrue(np.isfinite(x_test).all())


if __name__ == "__main__":
    unittest.main()
