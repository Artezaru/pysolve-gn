"""Tests of pysolvegn.system_evaluation.evaluate (Term objects only)."""

import numpy
import pytest
import scipy.sparse

from pysolvegn import Parametrization, Term
from pysolvegn.evaluation import _compute_jacobian_P, _compute_term_parameters, _evaluate_system
from pysolvegn.system_evaluation import SystemEvaluation, evaluate

RNG = numpy.random.default_rng(0)
N = 4
A1, B1 = RNG.normal(size=(7, N)), RNG.normal(size=7)
A2, B2 = RNG.normal(size=(5, N)), 3.0 * RNG.normal(size=5)
M = RNG.normal(size=(N, N))
Q = M @ M.T + numpy.eye(N)
P0 = RNG.normal(size=N)


def nonlinear_r(p):
    return numpy.concatenate([A1 @ p - B1, [numpy.sin(p[0]) * p[1], p[2] ** 2 - 1.0]])


def nonlinear_J(p):
    J = numpy.zeros((9, N))
    J[:7] = A1
    J[7, 0], J[7, 1] = numpy.cos(p[0]) * p[1], numpy.sin(p[0])
    J[8, 2] = 2.0 * p[2]
    return J


def make_terms(loss=None, sparse=False, with_gH=False):
    jac2 = (lambda p: scipy.sparse.csr_matrix(A2)) if sparse else (lambda p: A2)
    terms = [
        Term.from_rJ(nonlinear_r, nonlinear_J, weight=2.0),
        Term.from_rJ(lambda p: A2 @ p - B2, jac2, weight=0.5, loss=loss),
    ]
    if with_gH:
        terms.append(Term.from_gH(lambda p: Q @ p, lambda p: Q, weight=0.3,
                                  cost_func=lambda p: 0.5 * p @ Q @ p))
    return terms


def dense(x):
    return x.toarray() if scipy.sparse.issparse(x) else numpy.asarray(x)


def fd_gradient(f, p, eps=1e-6):
    return numpy.array([(f(p + eps * e) - f(p - eps * e)) / (2 * eps) for e in numpy.eye(p.size)])


@pytest.mark.parametrize("loss", [None, "cauchy", "soft_l1", "huber"])
@pytest.mark.parametrize("sparse", [False, True])
def test_consistency_rJ(loss, sparse):
    terms = make_terms(loss=loss, sparse=sparse)
    s = evaluate(terms, P0)
    assert isinstance(s, SystemEvaluation)
    J = dense(s.jacobian)
    assert scipy.sparse.issparse(s.jacobian) == sparse
    assert s.residuals.shape == (14,) and J.shape == (14, N)
    numpy.testing.assert_allclose(J.T @ s.residuals, s.gradient, atol=1e-12)
    numpy.testing.assert_allclose(J.T @ J, dense(s.hessian), atol=1e-12)
    # g is the exact gradient of the cost, robust loss included
    numpy.testing.assert_allclose(
        fd_gradient(lambda p: evaluate(terms, p, "c").cost, P0), s.gradient, rtol=1e-6, atol=1e-7
    )
    if loss is None:
        assert s.cost == pytest.approx(0.5 * s.residuals @ s.residuals)


@pytest.mark.parametrize("loss", [None, "cauchy"])
@pytest.mark.parametrize("with_gH", [False, True])
def test_same_as_solver_internals(loss, with_gH):
    terms = make_terms(loss=loss, with_gH=with_gH)
    ref = _evaluate_system(terms, P0, None, compute_cost=True)
    s = evaluate(terms, P0, "gHc")
    numpy.testing.assert_allclose(s.gradient, ref.second_term, atol=1e-12)
    numpy.testing.assert_allclose(dense(s.hessian), dense(ref.hessian), atol=1e-12)
    assert s.cost == pytest.approx(ref.cost)
    assert s.term_costs == pytest.approx(ref.costs)


def test_parametrization_chain_rule():
    T = RNG.normal(size=(N, 2))
    par = Parametrization(lambda q: T @ q + 1.0, lambda q: T)
    q0 = numpy.array([0.3, -0.7])
    terms = make_terms(loss="cauchy", with_gH=True)
    ref = _evaluate_system(
        terms, _compute_term_parameters(par, q0), _compute_jacobian_P(par, q0, N), compute_cost=True
    )
    s = evaluate(terms, q0, "gHc", parametrization=par)
    numpy.testing.assert_allclose(s.term_parameters, T @ q0 + 1.0)
    numpy.testing.assert_allclose(s.gradient, ref.second_term, atol=1e-12)
    numpy.testing.assert_allclose(dense(s.hessian), dense(ref.hessian), atol=1e-12)
    numpy.testing.assert_allclose(
        fd_gradient(lambda q: evaluate(terms, q, "c", parametrization=par).cost, q0),
        s.gradient, rtol=1e-6, atol=1e-7,
    )
    rJ = evaluate(terms[:2], q0, "rJ", parametrization=par)
    assert rJ.jacobian.shape == (14, 2)


def test_operators_subset_and_raw_quantities():
    terms = make_terms(loss="cauchy")
    full = evaluate(terms, P0)
    r_only = evaluate(terms, P0, "r")
    numpy.testing.assert_allclose(r_only.residuals, full.residuals)
    assert r_only.jacobian is None and r_only.gradient is None and r_only.hessian is None
    assert r_only.cost is None and r_only.term_jacobians is None and r_only.term_costs is None
    numpy.testing.assert_allclose(full.term_residuals[0], nonlinear_r(P0))
    numpy.testing.assert_allclose(full.term_jacobians[0], nonlinear_J(P0))
    # order of the characters does not matter
    other = evaluate(terms, P0, "cHgJr")
    numpy.testing.assert_allclose(other.gradient, full.gradient)


def test_each_function_called_once():
    calls = {"r": 0, "J": 0}

    def r(p):
        calls["r"] += 1
        return A1 @ p - B1

    def J(p):
        calls["J"] += 1
        return A1

    evaluate(Term.from_rJ(r, J), P0)
    assert calls == {"r": 1, "J": 1}
    evaluate(Term.from_rJ(r, J), P0, "rc")
    assert calls == {"r": 2, "J": 1}
    evaluate(Term.from_rJ(r, J, cost_func=lambda p: 1.0), P0, "c")
    assert calls == {"r": 2, "J": 1}


def test_gH_term_rejected_for_r_and_J():
    terms = make_terms(with_gH=True)
    for ops in ("r", "J", "rJgHc"):
        with pytest.raises(ValueError, match="gH"):
            evaluate(terms, P0, ops)
    evaluate(terms, P0, "gHc")


@pytest.mark.parametrize("ops", ["", "x", "rr", "rJgHcx"])
def test_invalid_operators(ops):
    with pytest.raises(ValueError):
        evaluate(make_terms(), P0, ops)


def test_invalid_inputs():
    with pytest.raises(TypeError):
        evaluate(make_terms(), P0, 3)
    with pytest.raises(ValueError):
        evaluate(make_terms(), P0[None])
    with pytest.raises(ValueError):
        evaluate(make_terms(), numpy.full(N, numpy.nan))
    with pytest.raises(ValueError):
        evaluate([], P0)
    with pytest.raises(TypeError):
        evaluate(make_terms(), P0, parametrization=lambda p: p)
    with pytest.raises(ValueError, match="Jacobian of the term 0"):
        evaluate(Term.from_rJ(lambda p: A1 @ p, lambda p: A1[:, :2]), P0)


def test_single_term_accepted():
    s = evaluate(make_terms()[0], P0, "rg")
    numpy.testing.assert_allclose(s.residuals, numpy.sqrt(2.0) * nonlinear_r(P0))
