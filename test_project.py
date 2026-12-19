"""Run with python -m unittest -v after extracting the project."""
import csv
import json
import unittest
import numpy as np
from scratch import Logistic, objective, sigmoid
from neighbors import Neighbors
from train import load, ROOT, OUT


class ProjectTests(unittest.TestCase):
    def test_gradient_and_hessian(self):
        X = np.array([[1., 2., 1.], [1., 0., -3.], [1., 2., 0.]])
        y = np.array([1., 0., 0.])
        w = np.array([.2, -.1, .4])
        fun = lambda t: objective(t, X, y, .3)
        _, grad, hess = fun(w)
        h = 1e-5
        for i, direction in enumerate(np.eye(3)):
            hi, lo = fun(w + h * direction), fun(w - h * direction)
            self.assertAlmostEqual(grad[i], (hi[0]-lo[0])/(2*h), places=7)
            np.testing.assert_allclose(hess[i], (hi[1]-lo[1])/(2*h), atol=1e-8)

    def test_solver(self):
        data = np.array([[-2], [-1], [1], [2]])
        model = Logistic().fit(data, [0, 0, 1, 1])
        self.assertTrue(np.all(np.diff(model.history) <= 1e-13))
        self.assertEqual(model.predict(data).tolist(), [0, 0, 1, 1])
        np.testing.assert_allclose(sigmoid(np.array([-1000., 0., 1000.])), [0, .5, 1])

    def test_neighbors(self):
        model = Neighbors(3).fit([[1], [2], [4], [5]], [0, 0, 1, 1])
        self.assertEqual(model.predict([[1.5], [4.9]]).tolist(), [0, 1])
        with self.assertRaises(ValueError):
            Neighbors(2).fit([[0], [1]], [0, 1])

    def test_export_and_split(self):
        X, y, names = load()
        def rows(name):
            with (OUT / name).open(encoding="utf-8") as f:
                return list(csv.DictReader(f))
        model = json.loads((OUT / "model.json").read_text())
        self.assertEqual(names, model["names"])
        split = rows("split.csv")
        self.assertEqual(len(split), len(X))
        self.assertEqual({int(r["row"]) for r in split}, set(range(1,len(X)+1)))
        dev = {int(r["row"]) for r in split if r["fold"] != "test"}
        test = rows("test.csv")
        self.assertEqual((len(dev), len(test)), (3048, 762))
        self.assertEqual({int(r["row"]) for r in test}, set(range(1,3811))-dev)
        self.assertEqual({int(r["row"]) for r in rows("oof.csv")}, dev)
        np.testing.assert_allclose(model["mean"], X[np.array(sorted(dev))-1].mean(0))
        for row in test:
            x = X[int(row["row"])-1]
            p = sigmoid((x-model["mean"])/model["scale"] @ model["weight"]+model["bias"])
            self.assertAlmostEqual(float(row["p_cammeo"]), p, places=11)
            review = (max(p,1-p)<model["cutoff"] or np.any(x<model["low"])
                      or np.any(x>model["high"]))
            self.assertEqual(str(review), row["app_review"])
        self.assertTrue(all(int(r["disagreements"])==0 for r in rows("scratch_knn.csv")))
        self.assertLess(json.loads((OUT/"summary.json").read_text())["max_reference_error"], 1e-5)
        self.assertIn((OUT/"model.json").read_text(),
                      (ROOT/"GrainLab.html").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
