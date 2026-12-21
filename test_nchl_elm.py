"""Numerical and functional tests for NCHL-ELM."""
import unittest
import numpy as np
from sklearn.datasets import load_wine
from threadpoolctl import threadpool_limits

from nchl_elm import (NCHLSystem, NCHLELMRegressor, NCHLELMClassifier,
                      NonConvexSystemError, paper_parameters)
from run_experiment import (load_data, task_data, outer_splits, inner_splits,
                            GRID, model_seed, rmse)


class SystemTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.phi = rng.uniform(0, 1, (12, 4))
        self.t = rng.uniform(0, 1, 12)
        self.sys = NCHLSystem(self.phi, .05, .02)

    def test_explicit_matrix(self):
        C, lam = paper_parameters(4, .05, .02)
        self.assertAlmostEqual((C-lam*3)/4, .05)
        for k in range(4):
            for d in range(4):
                expected = self.phi[:, k] @ self.phi[:, d]
                expected = (1/.05 + expected if k == d else 1.02 * expected)
                self.assertAlmostEqual(self.sys.A[k, d], expected)
        np.testing.assert_allclose(self.sys.rhs(self.t),
                                   (4+.02*3)*self.phi.T@self.t)

    def test_objective_gradient_and_hessian(self):
        b = np.array([.5, 1., -2., 3.])
        e = np.eye(4) * 1e-5
        gradient = np.array([(self.sys.objective(b+d, self.t) -
                              self.sys.objective(b-d, self.t))/(2e-5)
                             for d in e])
        np.testing.assert_allclose(gradient,
            (2*.05/4)*(self.sys.A@b - self.sys.rhs(self.t)), atol=1e-8)
        beta, diag = self.sys.solve(self.t)
        self.assertGreater(diag.min_eigenvalue, diag.pd_tolerance)
        self.assertLess(diag.relative_residual, 1e-10)
        for v in (b, np.ones(4), np.arange(4)):
            self.assertGreater(self.sys.objective(beta+v, self.t),
                               self.sys.objective(beta, self.t))

    def test_multitarget_is_independent(self):
        targets = np.column_stack((self.t, 1-self.t, np.zeros(12)))
        beta, _ = self.sys.solve(targets)
        for i in range(3):
            single, _ = self.sys.solve(targets[:, i])
            np.testing.assert_allclose(beta[:, i], single, atol=1e-13)
        self.assertAlmostEqual(self.sys.objective(beta, targets),
            sum(self.sys.objective(beta[:, i], targets[:, i]) for i in range(3)))

    def test_indefinite_and_singular(self):
        for N, eig0 in [(8, -1), (4, 0)]:
            s = NCHLSystem(np.full((N, 2), .5), 1, 1)
            self.assertAlmostEqual(np.linalg.eigvalsh(s.A)[0], eig0)
            with self.assertRaises(NonConvexSystemError):
                s.solve(np.zeros(N))
        s = NCHLSystem(np.full((8, 2), .5), 1, 1)
        self.assertAlmostEqual(s.objective(np.array([10., -10.]), np.zeros(8)), -100.)

    def test_zero_diversity_limit(self):
        s = NCHLSystem(self.phi, .05, 0)
        beta, _ = s.solve(self.t)
        np.testing.assert_allclose(beta/4, np.linalg.solve(
            self.phi.T@self.phi + np.eye(4)/.05, self.phi.T@self.t))

    def test_single_node(self):
        p = self.phi[:, :1]
        a, _ = NCHLSystem(p, .05, 0).solve(self.t)
        b, _ = NCHLSystem(p, .05, 1000).solve(self.t)
        np.testing.assert_array_equal(a, b)

    def test_invalid_inputs(self):
        for gamma, delta in [(0, 1), (-1, 1), (1, -1), (float("inf"), 0)]:
            with self.assertRaises(ValueError):
                NCHLSystem(self.phi, gamma, delta)
        with self.assertRaises(ValueError):
            self.sys.solve(self.t[:-1])
        with self.assertRaises(ValueError):
            self.sys.objective(np.zeros(3), self.t)


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.X, self.labels, _ = load_data()

    def test_dataset_and_feature_targets(self):
        orig = load_wine()
        np.testing.assert_allclose(self.X, orig.data, atol=1e-10)
        np.testing.assert_array_equal(self.labels, orig.target)
        Xr, yr = task_data(self.X, self.labels, "regression")
        np.testing.assert_array_equal(Xr, self.X[:, 1:])
        np.testing.assert_array_equal(yr, self.X[:, 0])

    def test_regression_train_only_scaling(self):
        Xr, yr = task_data(self.X, self.labels, "regression")
        model = NCHLELMRegressor(10, .01, .01, 7).fit(Xr[:140], yr[:140])
        np.testing.assert_allclose(model.mean_, Xr[:140].mean(0))
        self.assertEqual(model.target_min_, yr[:140].min())
        self.assertAlmostEqual(model.target_span_, np.ptp(yr[:140]))
        np.testing.assert_allclose(model.predict(Xr[140:]),
               model.predict_scaled(Xr[140:])*model.target_span_+model.target_min_)
        self.assertGreater(model.scale_target([100])[0], 1)
        self.assertTrue(np.all((model.weights_ >= 0) & (model.weights_ < 1)))

    def test_constant_target_and_feature(self):
        X = np.column_stack((np.arange(12), np.ones(12)))
        model = NCHLELMRegressor(5, .01, .01, 7).fit(X, np.full(12, 3.))
        self.assertEqual(model.scale_[1], 1)
        self.assertEqual(model.target_span_, 1)
        np.testing.assert_array_equal(model.predict(X), np.full(12, 3.))

    def test_classification_argmax(self):
        y = np.array(["a", "b", "c"])[self.labels]
        model = NCHLELMClassifier(10, .01, .01, 7).fit(self.X, y)
        scores = model.decision_function(self.X)
        np.testing.assert_array_equal(model.predict(self.X),
                                      model.classes_[scores.argmax(axis=1)])
        self.assertEqual(scores.shape, (178, 3))
        self.assertFalse(np.allclose(scores.sum(axis=1), 1))

    def test_reproducibility_and_prefix(self):
        a = NCHLELMClassifier(10, .01, .01, 7).fit(self.X, self.labels)
        b = NCHLELMClassifier(20, .01, .01, 7).fit(self.X, self.labels)
        c = NCHLELMClassifier(10, .01, .01, 7).fit(self.X, self.labels)
        np.testing.assert_array_equal(a.weights_, b.weights_[:, :10])
        np.testing.assert_array_equal(a.decision_function(self.X),
                                      c.decision_function(self.X))

    def test_unfitted_prediction(self):
        for model in (NCHLELMRegressor(), NCHLELMClassifier()):
            with self.assertRaises(ValueError):
                model.predict(self.X)

    def test_splits_and_metric(self):
        sets = outer_splits(self.labels)
        np.testing.assert_array_equal(np.sort(np.concatenate([te for _, te in sets])),
                                      np.arange(len(self.labels)))
        self.assertEqual(len(GRID), 75)
        self.assertEqual(len({model_seed(f, r, i) for f in range(10)
                              for r in range(3) for i in [0,1,2,3,4,99]}), 180)
        for f, (tr, te) in enumerate(sets):
            self.assertFalse(np.intersect1d(tr, te).size)
            for itr, iva in inner_splits(self.labels[tr], f):
                self.assertFalse(np.intersect1d(tr[itr], te).size)
                self.assertFalse(np.intersect1d(tr[iva], te).size)
        self.assertAlmostEqual(rmse([0,0], [1,1]), 1.)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        unittest.main(verbosity=2)
