"""
.. _sphx_glr__gallery_covariance_at_the_solution.py:

Covariance of the solution (curve fitting)
==========================================

This example shows how to estimate the uncertainty of the fitted parameters with
:func:`pysolvegn.compute_covariance`, and checks it against a Monte-Carlo simulation:

- with a known or an estimated noise;
- with a regularization (a prior that is not a measure);
- with a noise that changes from one residual to the other.

"""

# %%
# The problem and its solution
# ----------------------------
#
# We fit the exponential model :math:`y = a e^{b x}` to 30 points with a Gaussian noise of
# standard deviation :math:`\sigma = 0.3`.

import numpy as np
import matplotlib.pyplot as plt
import pysolvegn

rng = np.random.default_rng(0)

x_data = np.linspace(0, 3, 30)
true_params = np.array([2.5, 0.5])
sigma = 0.3


def model(params):
    a, b = params
    return a * np.exp(b * x_data)


def jacobian(params):
    a, b = params
    e = np.exp(b * x_data)
    return np.column_stack((e, a * x_data * e))


def data_term(y, **kwargs):
    return pysolvegn.Term.from_rJ(lambda p: model(p) - y, jacobian, **kwargs)


def fit(terms):
    return pysolvegn.solve(terms, np.array([1.0, 0.1]), max_iteration=50, xtol=1e-12, damping="lm-diag").parameters


y_data = model(true_params) + sigma * rng.normal(size=x_data.size)
params = fit(data_term(y_data))
print("Fitted parameters:", params)

# %%
# Covariance with a known or an estimated noise
# ---------------------------------------------
#
# The data term is the measure: it is the **noisy term** (index 0). Its noise is either given
# (``noise_variances``), or estimated from the residuals at the solution,
# :math:`s^2 = \sum r^2 / (m - n)`.

known = pysolvegn.compute_covariance(data_term(y_data), params, noisy_terms=[0], noise_variances=[sigma**2])
estimated = pysolvegn.compute_covariance(data_term(y_data), params, noisy_terms=[0])

print(f"Estimated noise: s = {np.sqrt(estimated.noise_variances[0]):.3f} (true {sigma})")
print("Standard deviations, known noise    :", np.sqrt(np.diag(known.covariance)))
print("Standard deviations, estimated noise:", np.sqrt(np.diag(estimated.covariance)))

# %%
# With 30 residuals, the estimated noise is itself uncertain (about
# :math:`1 / \sqrt{2 (m - n)} \approx 13 \%`): prefer the known noise when it is available.
#
# Check with a Monte-Carlo simulation: the same fit on 1000 new noisy datasets. The
# covariance is a linearization at the solution: it is valid for a small noise.


def monte_carlo(make_terms, noise, n=1000):
    samples = [fit(make_terms(model(true_params) + noise * rng.normal(size=x_data.size))) for _ in range(n)]
    return np.array(samples)


samples = monte_carlo(lambda y: data_term(y), sigma)
print("Standard deviations, Monte-Carlo    :", samples.std(axis=0))


def ellipse(ax, center, covariance, **kwargs):
    # Ellipse at 2 standard deviations (about 86 % of the samples in 2D)
    values, vectors = np.linalg.eigh(covariance)
    t = np.linspace(0, 2 * np.pi, 200)
    points = center[:, None] + 2.0 * vectors @ (np.sqrt(values)[:, None] * np.vstack((np.cos(t), np.sin(t))))
    ax.plot(*points, **kwargs)


fig, ax = plt.subplots(figsize=(6, 5))
ax.scatter(*samples.T, s=4, color="gray", alpha=0.4, label="Monte-Carlo fits")
ellipse(ax, true_params, known.covariance, color="tab:blue", lw=2, label="compute_covariance (2 std)")
ellipse(ax, true_params, np.cov(samples.T), color="tab:orange", ls="--", label="Monte-Carlo (2 std)")
ax.set_xlabel("a")
ax.set_ylabel("b")
ax.legend()
plt.show()

# %%
# The parameters :math:`a` and :math:`b` are strongly correlated (thin, tilted ellipse): a
# larger :math:`a` is compensated by a smaller :math:`b`.
#
# With a regularization
# ---------------------
#
# A Gaussian prior on the parameters is a term of the problem, but it is not a measure: it
# enters the Hessian (it constrains the parameters) but not the noise. Only the data term is
# noisy. The covariance is reduced (and the solution is biased towards the prior).

prior = pysolvegn.build_squared_regularization(means=[2.5, 0.5], stds=[0.2, 0.05])
regularized_params = fit([data_term(y_data), prior])
regularized = pysolvegn.compute_covariance(
    [data_term(y_data), prior], regularized_params, noisy_terms=[0], noise_variances=[sigma**2]
)
print("Standard deviations, with the prior :", np.sqrt(np.diag(regularized.covariance)))

samples_prior = monte_carlo(lambda y: [data_term(y), prior], sigma)
print("Standard deviations, Monte-Carlo    :", samples_prior.std(axis=0))

fig, ax = plt.subplots(figsize=(6, 5))
ellipse(ax, true_params, known.covariance, color="tab:blue", lw=2, label="data only")
ellipse(ax, true_params, regularized.covariance, color="tab:green", lw=2, label="data + prior")
ellipse(ax, true_params, np.cov(samples_prior.T), color="tab:orange", ls="--", label="data + prior, Monte-Carlo")
ax.set_xlabel("a")
ax.set_ylabel("b")
ax.legend()
plt.show()

# %%
# .. important::
#
#     Declaring the prior as noisy (``noisy_terms=[0, 1]``) would be wrong here: its
#     "residuals" are not measures with a random error.
#
# With a noise that changes along the data
# ----------------------------------------
#
# The noise grows with :math:`x` (:math:`\sigma_j = 0.1 + 0.3 x_j`), but the fit keeps
# uniform weights. The noise of each residual is then given as an array of variances. The
# simple formula :math:`s^2 \mathbf{H}^{-1}` with an average variance would be wrong: the
# covariance is :math:`\mathbf{H}^{-1} \mathbf{J}^T \text{diag}(\sigma_j^2) \mathbf{J} \mathbf{H}^{-1}`.

sigmas = 0.1 + 0.3 * x_data
y_hetero = model(true_params) + sigmas * rng.normal(size=x_data.size)
hetero_params = fit(data_term(y_hetero))
hetero = pysolvegn.compute_covariance(data_term(y_hetero), hetero_params, noisy_terms=[0],
                                      noise_variances=[sigmas**2])
average = pysolvegn.compute_covariance(data_term(y_hetero), hetero_params, noisy_terms=[0],
                                       noise_variances=[np.mean(sigmas**2)])
samples_hetero = monte_carlo(lambda y: data_term(y), sigmas)
print("Standard deviations, per-residual variances:", np.sqrt(np.diag(hetero.covariance)))
print("Standard deviations, average variance     :", np.sqrt(np.diag(average.covariance)))
print("Standard deviations, Monte-Carlo          :", samples_hetero.std(axis=0))

# %%
# .. note::
#
#     On a large problem, compute only the useful blocks of the covariance, e.g. the
#     :math:`3 \times 3` covariance of each point: ``blocks=[[0, 1, 2], [3, 4, 5], ...]``.
#     Each column of the covariance costs two solves with the factorized Hessian.