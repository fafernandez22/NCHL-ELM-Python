"""Negative Correlation Hidden Layer ELM (Perales-González et al., 2021).

The analytic system is retained exactly; a strict positive-definiteness
certificate is required before interpreting its solution as a minimum.
"""
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit


class NonConvexSystemError(ValueError):
    """The quadratic objective has no numerically certified unique minimum."""


def _finite_matrix(x, name):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or min(x.shape) < 1 or not np.isfinite(x).all():
        raise ValueError(f"{name} must be a nonempty finite 2-D array")
    return x


def _hyperparameters(D, gamma, delta):
    if isinstance(D, bool) or not isinstance(D, Integral) or D < 1:
        raise ValueError("D must be a positive integer")
    if (isinstance(gamma, bool) or not isinstance(gamma, Real)
            or not np.isfinite(gamma) or gamma <= 0):
        raise ValueError("gamma must be positive and finite")
    if (isinstance(delta, bool) or not isinstance(delta, Real)
            or not np.isfinite(delta) or delta < 0):
        raise ValueError("delta must be nonnegative and finite")


def paper_parameters(D, gamma, delta):
    """Return C and lambda from the reparameterization in Section 2.4."""
    _hyperparameters(D, gamma, delta)
    lam = gamma * delta
    C = D * gamma + (D - 1) * lam
    if not np.isfinite([C, lam]).all():
        raise ValueError("reparameterized C and lambda must be finite")
    return C, lam


@dataclass(frozen=True)
class Diagnostics:
    min_eigenvalue: float
    max_eigenvalue: float
    pd_tolerance: float
    condition_number: float
    relative_residual: float


class NCHLSystem:
    """The joint quadratic objective and analytic system of Sections 2.2–2.4.

    Phi is N x D; targets can be N or N x J. For multiple output columns,
    the objective is summed independently over the J regression problems.
    """

    def __init__(self, phi, gamma, delta):
        self.phi = _finite_matrix(phi, "phi").copy()
        self.N, self.D = self.phi.shape
        self.gamma, self.delta = gamma, delta
        self.C, self.lam = paper_parameters(self.D, gamma, delta)
        G = self.phi.T @ self.phi
        self.A = (1 + delta) * G
        # The diagonal is 1/gamma + <phi_d,phi_d>, without diversity.
        self.A[np.diag_indices(self.D)] = 1 / gamma + np.diag(G)
        if not np.isfinite(self.A).all():
            raise ValueError("system matrix is not finite")

    def _targets(self, t):
        t = np.asarray(t, dtype=float)
        if (t.ndim not in (1, 2) or t.shape[0] != self.N
                or t.size == 0 or not np.isfinite(t).all()):
            raise ValueError("target must be finite with N rows")
        return t

    def rhs(self, t):
        t = self._targets(t)
        return (self.D + self.delta * (self.D - 1)) * (self.phi.T @ t)

    def objective(self, beta, t):
        """Equation (2), squared Euclidean norms (not divided by N)."""
        t = self._targets(t)
        beta = np.asarray(beta, dtype=float)
        expected = (self.D,) if t.ndim == 1 else (self.D, t.shape[1])
        if beta.shape != expected or not np.isfinite(beta).all():
            raise ValueError("beta shape must match D and target columns")
        if t.ndim == 2:
            return sum(self.objective(beta[:, j], t[:, j])
                       for j in range(t.shape[1]))
        B = self.phi * beta[None, :]
        f = B.mean(axis=1)
        return float(beta @ beta / self.D +
                     self.C * np.sum((f - t) ** 2) -
                     self.lam / self.D * np.sum((B - f[:, None]) ** 2))

    def solve(self, t):
        """Solve only a sufficiently positive-definite system, without jitter."""
        rhs = self.rhs(t)
        eig = np.linalg.eigvalsh(self.A)
        tol = 100 * np.finfo(float).eps * self.D * max(
            1.0, float(np.max(np.abs(eig))))
        if eig[0] <= tol:
            raise NonConvexSystemError(
                f"minimum eigenvalue {eig[0]:.6g} <= PD tolerance {tol:.6g}")
        try:
            factor = cho_factor(self.A, lower=True, check_finite=True)
            beta = cho_solve(factor, rhs, check_finite=True)
        except np.linalg.LinAlgError as e:
            raise NonConvexSystemError("Cholesky decomposition failed") from e
        denom = np.linalg.norm(self.A) * np.linalg.norm(beta) + np.linalg.norm(rhs)
        resid = float(np.linalg.norm(self.A @ beta - rhs) / denom) if denom else 0.0
        if not np.isfinite(beta).all() or not np.isfinite(resid) or resid > 1e-10:
            raise NonConvexSystemError("linear-system residual is too large")
        diagnostics = Diagnostics(float(eig[0]), float(eig[-1]), tol,
                                  float(eig[-1] / eig[0]), resid)
        return beta, diagnostics


class _NCHLELM:
    def __init__(self, D=20, gamma=0.01, delta=0.01, random_state=42):
        _hyperparameters(D, gamma, delta)
        self.D, self.gamma, self.delta = D, gamma, delta
        self.random_state = random_state

    def _initialize(self, X):
        X = _finite_matrix(X, "X")
        self.n_features_in_ = X.shape[1]
        self.mean_ = np.mean(X, axis=0)
        self.scale_ = np.std(X, axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        # Figure 2: w_d <- rand(K); no separate bias. Drawing node by node
        # makes smaller widths prefixes of a larger width with the same seed.
        self.weights_ = np.random.default_rng(self.random_state).random(
            (self.D, self.n_features_in_)).T
        return self._hidden(X)

    def _hidden(self, X):
        X = _finite_matrix(X, "X")
        if X.shape[1] != self.n_features_in_:
            raise ValueError("X has a different number of features")
        return expit(((X - self.mean_) / self.scale_) @ self.weights_)

    def _fit_targets(self, phi, t):
        system = NCHLSystem(phi, self.gamma, self.delta)
        self.beta_, self.diagnostics_ = system.solve(t)

    def _scores(self, X):
        if not hasattr(self, "beta_"):
            raise ValueError("fit the model before prediction")
        return self._hidden(X) @ self.beta_ / self.D


class NCHLELMRegressor(_NCHLELM):
    """NCHL-ELM with fold-fitted linear target scaling to [0,1] (Section 3.1)."""

    def fit(self, X, y):
        # Clear any prior fit if the new fit fails.
        self.__dict__.pop("beta_", None)
        phi = self._initialize(X)
        y = np.asarray(y, dtype=float)
        if y.ndim != 1 or len(y) != len(phi) or not np.isfinite(y).all():
            raise ValueError("y must be a finite vector with one value per row")
        self.target_min_ = float(np.min(y))
        span = float(np.max(y) - self.target_min_)
        self.target_span_ = span if span > 0 else 1.0
        self._fit_targets(phi, self.scale_target(y))
        return self

    def scale_target(self, y):
        if not hasattr(self, "target_min_"):
            raise ValueError("fit the model before scaling targets")
        return (np.asarray(y, dtype=float) - self.target_min_) / self.target_span_

    def predict_scaled(self, X):
        return self._scores(X)

    def predict(self, X):
        return self.predict_scaled(X) * self.target_span_ + self.target_min_


class NCHLELMClassifier(_NCHLELM):
    """Section 2.6: one-hot targets, J independent regressions, argmax."""

    def fit(self, X, y):
        self.__dict__.pop("beta_", None)
        phi = self._initialize(X)
        y = np.asarray(y)
        if y.ndim != 1 or len(y) != len(phi):
            raise ValueError("y must be a label vector with one value per row")
        if np.issubdtype(y.dtype, np.number) and not np.isfinite(y).all():
            raise ValueError("numeric labels must be finite")
        self.classes_, indices = np.unique(y, return_inverse=True)
        if len(self.classes_) < 2:
            raise ValueError("classification requires at least two classes")
        targets = np.eye(len(self.classes_))[indices]
        self._fit_targets(phi, targets)
        return self

    def decision_function(self, X):
        """Unconstrained class scores, not probabilities."""
        return self._scores(X)

    def predict(self, X):
        scores = self.decision_function(X)
        return self.classes_[np.argmax(scores, axis=1)]
