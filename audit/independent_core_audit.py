"""Independent derivation directly from NCHL-ELM Eq. (2)."""
import numpy as np
import sys
from pathlib import Path
from numpy.testing import assert_allclose
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nchl_elm import (NCHLSystem, NCHLELMRegressor, NCHLELMClassifier,
                      NonConvexSystemError, paper_parameters)


def objective(phi, beta, target, gamma, delta):
    n, d = phi.shape
    lam = gamma * delta
    C = d * gamma + (d - 1) * lam
    target = np.asarray(target)
    beta = np.asarray(beta)
    # The manuscript presents scalar outputs; apply independently to columns.
    if beta.ndim == 2:
        return sum(objective(phi, beta[:, j], target[:, j], gamma, delta)
                   for j in range(beta.shape[1]))
    # Work in scalar node-output form, rather than the published A formula.
    nodes = np.array([beta[j] * phi[:, j] for j in range(d)])
    f = nodes.mean(axis=0)
    fit = sum((f[i] - target[i])**2 for i in range(n))
    div = sum((nodes[j, i] - f[i])**2 for j in range(d) for i in range(n))
    return sum(beta**2)/d + C * fit - lam * div/d


def quadratic(phi, target, gamma, delta):
    n, d = phi.shape
    lam = gamma * delta
    C = d * gamma + (d - 1) * lam
    # Build the fitness and diversity linear operators independently by
    # activating each basis coefficient in turn, then expanding Eq.(2).
    F = np.empty((n, d))
    Q = np.empty((d, n, d))
    for k in range(d):
        nodes = np.zeros((n, d))
        nodes[:, k] = phi[:, k]
        f = np.mean(nodes, axis=1)
        F[:, k] = f
        for j in range(d):
            Q[j, :, k] = nodes[:, j] - f
    R = np.eye(d)/d + C * F.T @ F
    for j in range(d):
        R -= (lam/d) * Q[j].T @ Q[j]
    h = C * F.T @ target
    return R, h


def independent_solve(phi, target, gamma, delta):
    R, h = quadratic(phi, target, gamma, delta)
    spectrum, basis = np.linalg.eigh(R)
    if spectrum[0] <= 0.0:
        raise ValueError('not positive definite')
    return basis @ ((basis.T @ h) / (spectrum[:, None] if h.ndim == 2 else spectrum)), spectrum


def audit_core():
    rng = np.random.default_rng(42)
    t = rng.normal(size=(19, 3))
    phi = rng.uniform(.03, .97, size=(len(t), 6))
    gamma, delta = .08, .02
    model = NCHLSystem(phi, gamma, delta)
    R, h = quadratic(phi, t, gamma, delta)
    assert_allclose(model.A, R * phi.shape[1]/gamma, rtol=2e-13, atol=2e-13)
    assert_allclose(model.rhs(t), h*phi.shape[1]/gamma, rtol=2e-13, atol=2e-13)
    C, lam = paper_parameters(phi.shape[1], gamma, delta)
    assert_allclose([C, lam], [phi.shape[1]*gamma + (phi.shape[1]-1)*gamma*delta,
                              gamma*delta])
    beta, diagnosis = model.solve(t)
    expected, spectrum = independent_solve(phi, t, gamma, delta)
    assert_allclose(beta, expected, rtol=2e-12, atol=2e-12)
    assert_allclose(beta, np.column_stack([model.solve(t[:, j])[0] for j in range(3)]))
    assert_allclose(diagnosis.min_eigenvalue, spectrum[0]*phi.shape[1]/gamma)
    assert_allclose(diagnosis.max_eigenvalue, spectrum[-1]*phi.shape[1]/gamma)
    assert_allclose(diagnosis.condition_number, spectrum[-1]/spectrum[0])
    assert diagnosis.relative_residual < 1e-12
    assert diagnosis.min_eigenvalue > diagnosis.pd_tolerance
    assert_allclose(model.objective(beta, t), objective(phi,beta,t,gamma,delta))
    # Finite differences on a nonstationary point, using independent scalar objective.
    b = rng.normal(size=phi.shape[1]); eps = 2e-5
    gradient = 2*(R @ b - h[:, 0])
    numerical = np.array([(objective(phi,b+eps*e,t[:,0],gamma,delta)-
                           objective(phi,b-eps*e,t[:,0],gamma,delta))/(2*eps)
                          for e in np.eye(phi.shape[1])])
    assert_allclose(gradient, numerical, rtol=2e-8, atol=2e-8)
    for _ in range(20):
        perturb = rng.normal(size=beta.shape)
        assert objective(phi,beta+perturb,t,gamma,delta) > objective(phi,beta,t,gamma,delta)
    assert np.all(model.solve(np.zeros(len(t)))[0] == 0)
    # D=1 means the diversity penalty vanishes identically; delta must not matter.
    single = phi[:, :1]
    beta1 = NCHLSystem(single, .13, 0).solve(t[:,0])[0]
    beta2 = NCHLSystem(single, .13, 1e3).solve(t[:,0])[0]
    assert_allclose(beta1,beta2,rtol=0,atol=0)
    # delta=0 corresponds exactly to mean-output regularized least squares.
    d=phi.shape[1]
    ridge = np.linalg.solve(np.eye(d)/gamma + phi.T@phi, d*phi.T@t[:,0])
    assert_allclose(ridge,NCHLSystem(phi,gamma,0).solve(t[:,0])[0])
    print('PASS: Eq.(2) independent quadratic, Hessian, finite-difference gradient, analytic optimum, matrix RHS, multi-output and diagnostics')
    print('PASS: D=1 diversity vanishes, delta=0 ridge identity, zero target solution')
    for n, eig in [(8, [-1.,7.]), (4,[0.,4.])]:
        # Valid sigmoid outputs at x=0: positive parameters do NOT ensure PD or invertibility.
        counter = np.full((n,2),0.5)
        system = NCHLSystem(counter,1.,1.)
        assert_allclose(np.linalg.eigvalsh(system.A),eig,atol=1e-12)
        try:
            system.solve(np.zeros(n))
        except NonConvexSystemError:
            pass
        else:
            raise AssertionError('not strictly PD but was accepted')
    assert_allclose(objective(np.full((8,2),.5), np.array([10.,-10.]),np.zeros(8),1.,1.),-100.)
    print('PASS: feasible sigmoid counterexamples, singular and unbounded systems rejected')


def audit_prediction():
    rng = np.random.default_rng(15)
    X = rng.normal(size=(21, 4))*np.array([1.,2.,3.,5.])+np.array([2.,-3.,5.,8.])
    X[:, -1] = 4.
    X_test = rng.normal(size=(5,4))*3+7
    y = X[:, 0]**2 - X[:,1]*3
    labels = np.tile(['A','B','C'],7)
    D, gamma, delta, seed = 8, .01, .01, 42
    mu = X.mean(axis=0); scale=X.std(axis=0); scale[scale==0]=1
    weight = np.random.default_rng(seed).random((D,X.shape[1])).T
    def phi(X1):
        # Independent sigmoid expression (avoids use of production scipy.special.expit).
        return 1/(1+np.exp(-(((X1-mu)/scale) @ weight)))
    reg = NCHLELMRegressor(D=D,gamma=gamma,delta=delta,random_state=seed).fit(X,y)
    assert_allclose(reg.weights_,weight,rtol=0,atol=0)
    assert_allclose(reg.mean_,mu)
    assert_allclose(reg.scale_,scale)
    span=y.max()-y.min()
    assert_allclose(reg.target_min_,y.min())
    assert_allclose(reg.target_span_,span)
    b,_=independent_solve(phi(X),(y-y.min())/span,gamma,delta)
    assert_allclose(reg.beta_,b)
    pred_scaled=phi(X_test)@b/D
    assert_allclose(reg.predict_scaled(X_test),pred_scaled)
    assert_allclose(reg.predict(X_test),pred_scaled*span+y.min())
    # Scaling fitted on training; unconstrained test target values can lie beyond [0,1].
    assert_allclose(reg.scale_target([y.min()-span,y.max()+span]),[-1,2])
    con = NCHLELMRegressor(D=D,gamma=gamma,delta=delta,random_state=seed).fit(X,np.full(len(X),2.5))
    assert_allclose(con.predict(X_test),2.5)
    clf = NCHLELMClassifier(D=D,gamma=gamma,delta=delta,random_state=seed).fit(X,labels)
    target = np.array([[float(label==c) for c in sorted(set(labels))] for label in labels])
    b,_=independent_solve(phi(X),target,gamma,delta)
    assert_allclose(clf.beta_,b)
    scores=phi(X_test)@b/D
    assert_allclose(clf.decision_function(X_test),scores)
    assert np.array_equal(clf.predict(X_test),np.array(sorted(set(labels)))[np.argmax(scores,axis=1)])
    print('PASS: random U[0,1] sigmoid/no bias, training-only scaling, constant feature/target, beta, mean-output prediction, target inverse transform, one-hot/argmax string labels')


if __name__ == '__main__':
    audit_core()
    audit_prediction()
