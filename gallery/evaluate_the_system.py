r"""
.. _sphx_glr__gallery_evaluate_the_system.py:

Evaluate the system seen by the solver
======================================

This example shows how to evaluate, at any parameters, the quantities that
:func:`pysolvegn.solve` builds from a list of terms, with :func:`pysolvegn.evaluate`:

- the stacked residuals :math:`\mathbf{r}` and Jacobian :math:`\mathbf{J}` (``"r"``, ``"J"``),
- the gradient :math:`\mathbf{g}` and the Gauss-Newton Hessian :math:`\mathbf{H}` (``"g"``, ``"H"``),
- the total cost :math:`C` (``"c"``),

with the weights, the robust losses and the parametrization applied exactly as in the solver.
It is useful to check a Jacobian, to inspect a solution, to plot a cost landscape or to give
the system to another solver.

"""

# %%
# A problem with outliers and a prior
# -----------------------------------
#
# We fit the exponential model :math:`y = a e^{b x}` to 40 points, 5 of them being outliers.
# The data term uses the robust ``"cauchy"`` loss and a weight of 2, and a Gaussian prior
# (a squared regularization) is added on the parameters.

import numpy as np
import matplotlib.pyplot as plt
import pysolvegn

rng = np.random.default_rng(0)

x_data = np.linspace(0, 3, 40)
true_params = np.array([2.5, 0.5])
y_data = true_params[0] * np.exp(true_params[1] * x_data) + 0.2 * rng.normal(size=x_data.size)
y_data[[5, 12, 20, 28, 33]] += [4.0, -3.0, 5.0, -4.0, 6.0]  # outliers


def residuals(params):
    a, b = params
    return a * np.exp(b * x_data) - y_data


def jacobian(params):
    a, b = params
    e = np.exp(b * x_data)
    return np.column_stack((e, a * x_data * e))


data = pysolvegn.Term.from_rJ(residuals, jacobian, weight=2.0, loss="cauchy", loss_scale=0.5)
prior = pysolvegn.build_squared_regularization(means=[2.0, 0.4], stds=[1.0, 0.2])
terms = [data, prior]

# %%
# All the quantities at once
# --------------------------
#
# Each term is evaluated once, whatever the requested quantities. The quantities not requested
# are None.

p = np.array([1.5, 0.7])
system = pysolvegn.evaluate(terms, p)  # operators="rJgHc" by default

print("Residuals r :", system.residuals.shape)  # 40 data + 2 prior residuals
print("Jacobian J  :", system.jacobian.shape)
print("Gradient g  :", system.gradient)
print("Hessian H   :\n", system.hessian)
print("Cost C      :", system.cost)
print("Cost of each term (without weight):", system.term_costs)

# %%
# The stacked residuals and Jacobian are the robust ones, weighted by
# :math:`\sqrt{w_i}`: :math:`\mathbf{r} = [\sqrt{w_i} \tilde{\mathbf{r}}_i]_i`. They are
# consistent with the system of the solver:
#
# .. math::
#
#     \mathbf{J}^T \mathbf{r} = \mathbf{g}
#     \qquad
#     \mathbf{J}^T \mathbf{J} = \mathbf{H}

print("|J^T r - g|  =", np.abs(system.jacobian.T @ system.residuals - system.gradient).max())
print("|J^T J - H|  =", np.abs(system.jacobian.T @ system.jacobian - system.hessian).max())

# %%
# The raw residuals and Jacobians of each term (without weight, loss nor parametrization)
# are also given:

print("Raw residuals of the data term:", system.term_residuals[0][:5])

# %%
# Check the gradient with finite differences
# ------------------------------------------
#
# :math:`\mathbf{g}` is the exact gradient of the cost
# :math:`C = \sum_i w_i \frac{1}{2} \sum_j \rho(r_{ij}^2)`, robust loss included. With a
# robust loss, :math:`C \neq \frac{1}{2} \|\mathbf{r}\|^2`. Requesting only ``"c"`` evaluates
# the residuals only (no Jacobian).


def cost(params):
    return pysolvegn.evaluate(terms, params, "c").cost


eps = 1e-6
finite_differences = np.array([(cost(p + eps * e) - cost(p - eps * e)) / (2 * eps) for e in np.eye(2)])
print("Gradient            :", system.gradient)
print("Finite differences  :", finite_differences)
print("0.5 |r|^2 =", 0.5 * system.residuals @ system.residuals, " C =", system.cost)

# %%
# Inspect the solution
# --------------------
#
# After :func:`pysolvegn.solve`, the gradient at the solution must be (almost) zero, and the
# Hessian gives the conditioning of the problem.

result = pysolvegn.solve(terms, p, max_iteration=50, xtol=1e-12, damping="lm-diag")
at_solution = pysolvegn.evaluate(terms, result.parameters, "gHc")
print("Solution            :", result.parameters)
print("Cost (solver)       :", result.cost, " Cost (evaluate):", at_solution.cost)
print("Gradient            :", at_solution.gradient)
print("Condition number of H:", np.linalg.cond(at_solution.hessian))

# %%
# Cost landscape
# --------------
#
# The cost of the robust problem and of the same problem with the ``"linear"`` loss, on a grid
# of parameters. The outliers move the minimum of the linear problem away from the true
# parameters.

linear_terms = [pysolvegn.Term.from_rJ(residuals, jacobian, weight=2.0), prior]
a_grid, b_grid = np.meshgrid(np.linspace(1.0, 4.0, 80), np.linspace(0.2, 0.8, 80))
grid = np.column_stack((a_grid.ravel(), b_grid.ravel()))
robust_costs = np.array([pysolvegn.evaluate(terms, q, "c").cost for q in grid]).reshape(a_grid.shape)
linear_costs = np.array([pysolvegn.evaluate(linear_terms, q, "c").cost for q in grid]).reshape(a_grid.shape)
linear_solution = pysolvegn.solve(linear_terms, p, max_iteration=50, xtol=1e-12, damping="lm-diag").parameters

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, costs, solution, title in zip(
    axes, (robust_costs, linear_costs), (result.parameters, linear_solution), ("cauchy loss", "linear loss")
):
    contour = ax.contourf(a_grid, b_grid, np.log10(costs), levels=30, cmap="viridis")
    fig.colorbar(contour, ax=ax, label="log10(C)")
    ax.plot(*true_params, "w*", ms=14, label="true parameters")
    ax.plot(*solution, "rx", ms=10, mew=2, label="solution")
    ax.set_xlabel("a")
    ax.set_ylabel("b")
    ax.set_title(title)
    ax.legend(loc="upper right")
plt.tight_layout()
plt.show()

# %%
# With a parametrization
# ----------------------
#
# With a parametrization :math:`\mathbf{p}_{out} = P(\mathbf{p}_{in})`, the terms are evaluated
# at :math:`\mathbf{p}_{out}` and the quantities are given with respect to
# :math:`\mathbf{p}_{in}` (chain rule :math:`\tilde{\mathbf{J}}_i \mathbf{J}_P`), as in the
# solver. Here :math:`a` and :math:`b` are kept positive with :math:`\mathbf{p}_{out} = e^{\mathbf{p}_{in}}`.

positive = pysolvegn.build_positive_parametrization(2)
p_in = np.log(p)
system_in = pysolvegn.evaluate(terms, p_in, "rJg", parametrization=positive)
print("Parameters given to the terms:", system_in.term_parameters)  # == p
print("Gradient with respect to p_in:", system_in.gradient)
print("Chain rule  J_P^T g          :", p * system.gradient)  # J_P = diag(exp(p_in)) = diag(p)

# %%
# Terms defined by their gradient and Hessian
# -------------------------------------------
#
# A ``gH`` term has no residuals: only ``"g"``, ``"H"`` and ``"c"`` can be requested. Asking for
# ``"r"`` or ``"J"`` raises a ``ValueError``.

means, stds = np.array([2.0, 0.4]), np.array([1.0, 0.2])
gH_prior = pysolvegn.Term.from_gH(
    lambda q: (q - means) / stds**2,
    lambda q: np.diag(1.0 / stds**2),
    cost_func=lambda q: 0.5 * np.sum(((q - means) / stds) ** 2),
)
gH_system = pysolvegn.evaluate([data, gH_prior], p, "gHc")
print("Same gradient as the rJ prior:", np.allclose(gH_system.gradient, system.gradient))
print("Same cost as the rJ prior    :", np.isclose(gH_system.cost, system.cost))

try:
    pysolvegn.evaluate([data, gH_prior], p, "rJ")
except ValueError as error:
    print("ValueError:", error)

# %%
# .. note::
#
#     :func:`pysolvegn.evaluate` accepts :class:`pysolvegn.Term` objects only, not
#     :class:`pysolvegn.BatchTerm` objects.
