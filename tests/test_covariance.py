"""
Tests of ``pysolvegn.compute_covariance``: closed forms of linear problems, Monte-Carlo of a
nonlinear problem, regularization, parametrization, blocks and errors.
"""

import numpy
import pytest
import scipy.sparse

import pysolvegn

from problems import TRUE_EXP, X_EXP, exp_data, exp_model, exp_term


def linear_problem(m=40, n=4, seed=0):
    rng = numpy.random.default_rng(seed)
    A = rng.normal(size=(m, n))
    y = A @ rng.normal(size=n) + 0.1 * rng.normal(size=m)
    return A, y


def solve_linear(A, y, w=None):
    w = numpy.ones(len(y)) if w is None else w
    return numpy.linalg.solve(A.T @ (w[:, None] * A), A.T @ (w * y))


# ----------------------------------------------------------------------
# Closed forms
# ----------------------------------------------------------------------


def test_linear_known_variance():
    A, y = linear_problem()
    p = solve_linear(A, y)
    term = pysolvegn.Term.from_rJ(lambda q: A @ q - y, lambda q: A)
    result = pysolvegn.compute_covariance(term, p, noisy_terms=[0], noise_variances=[0.04])
    numpy.testing.assert_allclose(result.covariance, 0.04 * numpy.linalg.inv(A.T @ A), rtol=1e-10)
    assert result.noise_variances == (0.04,)
    assert result.n_residuals == 40 and result.n_observable == 4
    assert result.observable.all()


def test_linear_estimated_variance():
    A, y = linear_problem()
    p = solve_linear(A, y)
    term = pysolvegn.Term.from_rJ(lambda q: A @ q - y, lambda q: A)
    result = pysolvegn.compute_covariance(term, p, noisy_terms=[0])
    s2 = numpy.sum((A @ p - y) ** 2) / (40 - 4)
    numpy.testing.assert_allclose(result.noise_variances[0], s2, rtol=1e-12)
    numpy.testing.assert_allclose(result.covariance, s2 * numpy.linalg.inv(A.T @ A), rtol=1e-10)


@pytest.mark.parametrize("weight", [0.01, 1.0, 7.0])
def test_weight_of_a_single_term_does_not_change_the_covariance(weight):
    A, y = linear_problem()
    p = solve_linear(A, y)
    term = pysolvegn.Term.from_rJ(lambda q: A @ q - y, lambda q: A, weight=weight)
    result = pysolvegn.compute_covariance(term, p, noisy_terms=[0], noise_variances=[0.04])
    numpy.testing.assert_allclose(result.covariance, 0.04 * numpy.linalg.inv(A.T @ A), rtol=1e-10)


def test_weighted_residuals_with_per_residual_variance():
    # r_j = sqrt(w_j) (A p - y)_j with a noise of variance s2 on y: Var(noise of r_j) = w_j s2
    A, y = linear_problem()
    w = numpy.random.default_rng(1).uniform(0.2, 3.0, len(y))
    p = solve_linear(A, y, w)
    sw = numpy.sqrt(w)
    term = pysolvegn.Term.from_rJ(lambda q: sw * (A @ q - y), lambda q: sw[:, None] * A)
    result = pysolvegn.compute_covariance(term, p, noisy_terms=[0], noise_variances=[0.04 * w])
    H_inv = numpy.linalg.inv(A.T @ (w[:, None] * A))
    expected = 0.04 * H_inv @ (A.T @ ((w**2)[:, None] * A)) @ H_inv  # sandwich, not s2 H^-1
    numpy.testing.assert_allclose(result.covariance, expected, rtol=1e-10)


def test_regularization_is_not_noisy_and_reduces_the_covariance():
    A, y = linear_problem()
    means, stds = numpy.zeros(4), numpy.full(4, 0.5)
    data = pysolvegn.Term.from_rJ(lambda q: A @ q - y, lambda q: A)
    prior = pysolvegn.build_squared_regularization(means, stds, weight=3.0)
    H = A.T @ A + 3.0 * numpy.diag(1.0 / stds**2)
    p = numpy.linalg.solve(H, A.T @ y)
    result = pysolvegn.compute_covariance([data, prior], p, noisy_terms=[0], noise_variances=[0.04])
    H_inv = numpy.linalg.inv(H)
    numpy.testing.assert_allclose(result.covariance, 0.04 * H_inv @ (A.T @ A) @ H_inv, rtol=1e-10)
    assert numpy.all(numpy.diag(result.covariance) < numpy.diag(0.04 * numpy.linalg.inv(A.T @ A)))


def test_two_noisy_terms_with_their_own_variances():
    A, y = linear_problem(seed=2)
    B, z = linear_problem(seed=3)
    terms = [pysolvegn.Term.from_rJ(lambda q: A @ q - y, lambda q: A),
             pysolvegn.Term.from_rJ(lambda q: B @ q - z, lambda q: B, weight=2.0)]
    H = A.T @ A + 2.0 * B.T @ B
    p = numpy.linalg.solve(H, A.T @ y + 2.0 * B.T @ z)
    result = pysolvegn.compute_covariance(terms, p, noisy_terms=[0, 1], noise_variances=[0.04, 0.09])
    H_inv = numpy.linalg.inv(H)
    M = 0.04 * A.T @ A + 4.0 * 0.09 * B.T @ B
    numpy.testing.assert_allclose(result.covariance, H_inv @ M @ H_inv, rtol=1e-10)


def test_robust_loss_with_small_residuals_is_close_to_linear():
    y = exp_data(noise=0.01)
    p = pysolvegn.solve(exp_term(y), TRUE_EXP.copy(), max_iteration=50, xtol=1e-14).parameters
    linear = pysolvegn.compute_covariance(exp_term(y), p, noisy_terms=[0], noise_variances=[1e-4])
    robust = pysolvegn.compute_covariance(
        exp_term(y, loss="soft_l1", loss_scale=10.0), p, noisy_terms=[0], noise_variances=[1e-4]
    )
    numpy.testing.assert_allclose(robust.covariance, linear.covariance, rtol=1e-4)


# ----------------------------------------------------------------------
# Monte-Carlo
# ----------------------------------------------------------------------


def test_monte_carlo_nonlinear():
    sigma = 0.05
    y_true = exp_model(TRUE_EXP)
    p_true = pysolvegn.solve(exp_term(y_true), TRUE_EXP.copy(), max_iteration=5).parameters
    predicted = pysolvegn.compute_covariance(
        exp_term(y_true), p_true, noisy_terms=[0], noise_variances=[sigma**2]
    ).covariance
    rng = numpy.random.default_rng(0)
    samples = []
    for _ in range(2000):
        y = y_true + sigma * rng.normal(size=X_EXP.size)
        result = pysolvegn.solve(exp_term(y), TRUE_EXP.copy(), max_iteration=30, xtol=1e-12)
        samples.append(result.parameters)
    empirical = numpy.cov(numpy.array(samples).T)
    numpy.testing.assert_allclose(numpy.diag(empirical), numpy.diag(predicted), rtol=0.1)
    correlation = lambda C: C[0, 1] / numpy.sqrt(C[0, 0] * C[1, 1])
    assert abs(correlation(empirical) - correlation(predicted)) < 0.03


# ----------------------------------------------------------------------
# Parametrization, blocks, sparse, unobservable parameters
# ----------------------------------------------------------------------


def test_parametrization_spaces():
    A, y = linear_problem(n=5)
    term = pysolvegn.Term.from_rJ(lambda q: A @ q - y, lambda q: A)
    fixed = numpy.array([0.0, 0.0, 0.3, 0.0, 0.0])
    parametrization = pysolvegn.build_fixed_parametrization(5, [0, 1, 3, 4], fixed)
    S = A[:, [0, 1, 3, 4]]
    q = numpy.linalg.solve(S.T @ S, S.T @ (y - 0.3 * A[:, 2]))
    kwargs = dict(noisy_terms=[0], noise_variances=[0.04], parametrization=parametrization)
    cov_in = pysolvegn.compute_covariance(term, q, **kwargs)
    numpy.testing.assert_allclose(cov_in.covariance, 0.04 * numpy.linalg.inv(S.T @ S), rtol=1e-10)
    cov_out = pysolvegn.compute_covariance(term, q, space="out", **kwargs)
    expected = numpy.zeros((5, 5))
    expected[numpy.ix_([0, 1, 3, 4], [0, 1, 3, 4])] = cov_in.covariance
    numpy.testing.assert_allclose(cov_out.covariance, expected, atol=1e-14)
    assert cov_out.observable.all()  # the fixed parameter has a zero variance


def test_blocks_match_the_full_covariance_and_sparse_matches_dense():
    A, y = linear_problem(m=80, n=9, seed=4)
    p = solve_linear(A, y)
    dense = pysolvegn.Term.from_rJ(lambda q: A @ q - y, lambda q: A)
    sparse = pysolvegn.Term.from_rJ(lambda q: A @ q - y, lambda q: scipy.sparse.csr_matrix(A))
    full = pysolvegn.compute_covariance(dense, p, noisy_terms=[0], noise_variances=[0.04]).covariance
    groups = [[0, 1, 2], [5], [8, 3]]
    for term in (dense, sparse):
        result = pysolvegn.compute_covariance(term, p, noisy_terms=[0], noise_variances=[0.04], blocks=groups,
                                              batch_size=2)
        assert result.covariance is None and len(result.blocks) == 3
        for group, block in zip(groups, result.blocks):
            numpy.testing.assert_allclose(block, full[numpy.ix_(group, group)], rtol=1e-10)
    full_sparse = pysolvegn.compute_covariance(sparse, p, noisy_terms=[0], noise_variances=[0.04], batch_size=4)
    numpy.testing.assert_allclose(full_sparse.covariance, full, rtol=1e-10)


def test_unconstrained_parameter_is_nan():
    A, y = linear_problem()
    A = numpy.column_stack((A, numpy.zeros(len(y))))  # the last parameter is not observed
    p = numpy.append(solve_linear(A[:, :4], y), 0.0)
    term = pysolvegn.Term.from_rJ(lambda q: A @ q - y, lambda q: A)
    result = pysolvegn.compute_covariance(term, p, noisy_terms=[0], noise_variances=[0.04])
    assert result.observable.tolist() == [True] * 4 + [False]
    assert numpy.all(numpy.isnan(result.covariance[4])) and numpy.all(numpy.isnan(result.covariance[:, 4]))
    numpy.testing.assert_allclose(result.covariance[:4, :4], 0.04 * numpy.linalg.inv(A[:, :4].T @ A[:, :4]))
    assert result.n_observable == 4


# ----------------------------------------------------------------------
# Errors
# ----------------------------------------------------------------------


def test_errors():
    A, y = linear_problem()
    p = solve_linear(A, y)
    data = pysolvegn.Term.from_rJ(lambda q: A @ q - y, lambda q: A)
    gh = pysolvegn.Term.from_gH(lambda q: numpy.zeros(4), lambda q: numpy.eye(4))
    with pytest.raises(TypeError):
        pysolvegn.compute_covariance(data, p, noisy_terms=0)
    with pytest.raises(ValueError):
        pysolvegn.compute_covariance(data, p, noisy_terms=[])
    with pytest.raises(ValueError):
        pysolvegn.compute_covariance(data, p, noisy_terms=[1])
    with pytest.raises(ValueError):
        pysolvegn.compute_covariance([data, gh], p, noisy_terms=[1])
    with pytest.raises(ValueError):
        pysolvegn.compute_covariance(data, p, noisy_terms=[0], noise_variances=[-1.0])
    with pytest.raises(ValueError):
        pysolvegn.compute_covariance(data, p, noisy_terms=[0], noise_variances=[numpy.ones(3)])
    with pytest.raises(ValueError):
        pysolvegn.compute_covariance(data, p, noisy_terms=[0], space="both")
    with pytest.raises(ValueError):
        pysolvegn.compute_covariance(data, p, noisy_terms=[0], blocks=[[0, 4]])
    few = pysolvegn.Term.from_rJ(lambda q: A[:4] @ q - y[:4], lambda q: A[:4])
    with pytest.raises(ValueError):  # no degree of freedom to estimate the variance
        pysolvegn.compute_covariance(few, p, noisy_terms=[0])
    collinear = numpy.column_stack((A[:, 0], A[:, 0], A[:, 1]))
    term = pysolvegn.Term.from_rJ(lambda q: collinear @ q - y, lambda q: collinear)
    with pytest.raises(ValueError):  # singular Hessian
        pysolvegn.compute_covariance(term, numpy.zeros(3), noisy_terms=[0], noise_variances=[0.04])