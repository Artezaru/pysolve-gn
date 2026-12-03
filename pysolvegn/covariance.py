"""
pysolve-gn - Robust Gauss-Newton Least Squares Solver.
Copyright (C) 2026 Artezaru, artezaru.github@proton.me

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Callable, List, Optional, Sequence, Tuple, Union

import numpy
import scipy.linalg
import scipy.sparse
import scipy.sparse.linalg
from numpy.typing import ArrayLike

from .evaluation import _compute_jacobian_P, _compute_rhos, _compute_term_parameters, _evaluate_system
from .parametrization import Parametrization
from .solver_common import _validate_terms
from .term import Term


@dataclass(frozen=True)
class CovarianceResult:
    r"""
    The covariance of the parameters at the solution of a least squares problem, returned by
    :func:`compute_covariance`.

    Attributes
    ----------
    covariance : Optional[numpy.ndarray]
        The full covariance matrix, shape ``(n, n)`` with ``n`` the number of parameters of
        ``space`` (None if ``blocks`` is given). NaN for the rows and columns of the parameters
        that are not observable.

    blocks : Optional[Tuple[numpy.ndarray, ...]]
        The requested blocks of the covariance, one array of shape ``(k_b, k_b)`` per group of
        indices of ``blocks`` (None if ``blocks`` is not given).

    noise_variances : Tuple[Union[float, numpy.ndarray], ...]
        The variances of the noise of the residuals used for each noisy term (in the order of
        ``noisy_terms``): the given values, or the estimated ones (float).

    observable : numpy.ndarray
        Boolean array of shape ``(n,)``: False for the parameters of ``space`` that depend on a
        parameter not constrained by any term (variance infinite, NaN in the covariance).

    n_residuals : int
        The number of residuals of the noisy terms.

    n_observable : int
        The number of input parameters constrained by the terms (non-zero diagonal of the
        Hessian).

    space : str
        The parameter space of the covariance: ``"in"`` or ``"out"``.

    """

    covariance: Optional[numpy.ndarray]
    blocks: Optional[Tuple[numpy.ndarray, ...]]
    noise_variances: Tuple[Union[float, numpy.ndarray], ...]
    observable: numpy.ndarray
    n_residuals: int
    n_observable: int
    space: str


def _factorize(hessian: Union[numpy.ndarray, scipy.sparse.spmatrix]) -> Callable[[numpy.ndarray], numpy.ndarray]:
    # Factorization of H, returns a function solving H X = B for B of shape (n, k)
    singular = ValueError(
        "The Hessian is singular at the given parameters: a combination of parameters is not "
        "observable by the terms. Fix these parameters (parametrization) or add a regularization."
    )
    if scipy.sparse.issparse(hessian):
        try:
            lu = scipy.sparse.linalg.splu(scipy.sparse.csc_matrix(hessian))
        except RuntimeError as error:
            raise singular from error
        return lambda B: lu.solve(numpy.asarray(B, dtype=numpy.float64))
    hessian = numpy.asarray(hessian, dtype=numpy.float64)
    with warnings.catch_warnings():  # The singularity is tested below
        warnings.simplefilter("ignore", scipy.linalg.LinAlgWarning)
        lu, piv = scipy.linalg.lu_factor(hessian, check_finite=True)
    diagonal = numpy.abs(numpy.diag(lu))
    if diagonal.size > 0 and diagonal.min() <= numpy.finfo(numpy.float64).eps * hessian.shape[0] * diagonal.max():
        raise singular
    return lambda B: scipy.linalg.lu_solve((lu, piv), B)


def compute_covariance(
    terms: Union[Term, Sequence[Term]],
    parameters: ArrayLike,
    *,
    noisy_terms: Sequence[Integral],
    noise_variances: Optional[Sequence[Optional[Union[Real, ArrayLike]]]] = None,
    parametrization: Optional[Parametrization] = None,
    space: str = "in",
    blocks: Optional[Sequence[ArrayLike]] = None,
    batch_size: Integral = 256,
) -> CovarianceResult:
    r"""
    Estimate the covariance of the parameters at the solution of a least squares problem, from
    the noise of the residuals of some terms (the measures).

    Near the solution, the update of the solver is linear in the residuals,
    :math:`\Delta\mathbf{p} = -\mathbf{H}^{-1}\mathbf{g}`. A noise :math:`\mathbf{e}_i` on the
    residuals of a term :math:`i` of weight :math:`w_i` changes the gradient by
    :math:`\delta\mathbf{g} = w_i \mathbf{J}_i^T \mathbf{W}_{J,i} \mathbf{e}_i`, with
    :math:`\mathbf{W}_{J,i} = \text{diag}(\rho' + 2 \rho'' r^2)` the derivative of the robust
    loss (identity for ``"linear"``). With :math:`\text{Cov}(\mathbf{e}_i) = \text{diag}(\mathbf{v}_i)`,
    independent between the terms:

    .. math::

        \text{Cov}(\mathbf{p}) \approx \mathbf{H}^{-1} \mathbf{M} \mathbf{H}^{-1},
        \qquad
        \mathbf{M} = \sum_{i \in \text{noisy}} w_i^2 \, \mathbf{J}_i^T \mathbf{W}_{J,i}
        \text{diag}(\mathbf{v}_i) \mathbf{W}_{J,i} \mathbf{J}_i

    where :math:`\mathbf{H}` is the Hessian of the solver (all the terms, weights, robust losses
    and chain rule of the parametrization, see :func:`solve`). For one linear term with
    a constant variance :math:`s^2`, it is the usual :math:`s^2 \mathbf{H}^{-1}` (up to the
    weight: :math:`s^2 w^{-1} (\mathbf{J}^T\mathbf{J})^{-1}`, the weight of a single term does not
    change the covariance).

    - The **noisy terms** are the measures: the noise of their residuals is propagated. The other
      terms (e.g. a regularization or a prior) only enter :math:`\mathbf{H}`: they constrain the
      parameters and reduce the covariance.
    - The **variance** :math:`\mathbf{v}_i` of the noise of each noisy term is given (a scalar,
      or one value per residual, e.g. for weighted residuals :math:`\sqrt{w_j} r_j` the variance
      of the noise is :math:`w_j s^2`), or estimated from the residuals as a constant
      :math:`s_i^2 = \sum_j r_{i,j}^2 / (m_i (m - n) / m)`, with :math:`m_i` the number of
      residuals of the term, :math:`m` the number of residuals of all the noisy terms and
      :math:`n` the number of observable parameters (:math:`\sum r^2 / (m - n)` for one term).

    .. note::

        The parameters not constrained by any term (zero diagonal of :math:`\mathbf{H}`, e.g.
        a vertex without data) have an infinite variance: they are removed from the system and
        their rows and columns are NaN (see ``observable``). Another combination of parameters
        not observable (singular Hessian) raises a ``ValueError``.

    .. note::

        Each column of the covariance needs two solves with the factorized Hessian. For a large
        problem, request only the useful ``blocks`` (e.g. the :math:`3 \times 3` covariance of
        each point): the columns are computed by batches of ``batch_size``.

    .. important::

        The estimate is a linearization at ``parameters``: it is valid near the solution, for a
        small noise. With a robust loss, :math:`\mathbf{H}` is the Gauss-Newton approximation of
        the solver, and the estimated variance includes the outliers.

    Parameters
    ----------
    terms : Union[Term, Sequence[Term]]
        The terms of the problem, as given to :func:`solve`.

    parameters : ArrayLike
        The input parameters at the solution (e.g. ``result.parameters``), shape ``(n_in,)``.

    noisy_terms : Sequence[Integral]
        The indices in ``terms`` of the noisy terms (``rJ`` terms, at least one).

    noise_variances : Optional[Sequence[Optional[Union[Real, ArrayLike]]]], optional
        For each noisy term (same order as ``noisy_terms``), the variance of the noise of its
        residuals: a positive scalar, an array of shape ``(n_residuals,)``, or None to estimate
        it. By default, all the variances are estimated.

    parametrization : Optional[Parametrization], optional
        The parametrization :math:`\mathbf{p}_{out} = P(\mathbf{p}_{in})`, as given to
        :func:`solve`.

    space : str, optional (default: ``"in"``)
        The parameters of the covariance: ``"in"`` (:math:`\mathbf{p}_{in}`) or ``"out"``
        (:math:`\mathbf{p}_{out}`, covariance :math:`\mathbf{J}_P \text{Cov}(\mathbf{p}_{in})
        \mathbf{J}_P^T`). Identical without parametrization.

    blocks : Optional[Sequence[ArrayLike]], optional
        Groups of indices of parameters of ``space``: only the covariance blocks of these groups
        are computed. By default, the full covariance.

    batch_size : Integral, optional (default: ``256``)
        The number of columns of the covariance computed at once (memory: ``n_in * batch_size``
        floats).

    Returns
    -------
    :class:`CovarianceResult`
        The covariance (full or blocks), the variances used and the observable parameters.

    Raises
    ------
    TypeError
        If an input has a wrong type.

    ValueError
        If an input has a wrong value, a noisy term is a ``gH`` term or has non finite
        residuals, there are not more residuals than observable parameters for an estimated
        variance, or the Hessian is singular.

    Examples
    --------
    .. code-block:: python

        result = pysolvegn.solve([data, regularization], p0, max_iteration=50)
        covariance = pysolvegn.compute_covariance(
            [data, regularization], result.parameters, noisy_terms=[0],
        )
        standard_deviations = numpy.sqrt(numpy.diag(covariance.covariance))

    """
    # Inputs
    terms = _validate_terms(terms, Term)
    parameters = numpy.asarray(parameters, dtype=numpy.float64)
    if parameters.ndim != 1:
        raise ValueError(f"parameters must be a 1D array, got {parameters.ndim} dimensions.")
    if not numpy.all(numpy.isfinite(parameters)):
        raise ValueError("parameters must contain only finite values.")
    if parametrization is not None and not isinstance(parametrization, Parametrization):
        raise TypeError("parametrization must be an instance of the Parametrization class.")
    if not isinstance(space, str):
        raise TypeError(f"space must be a string, got {type(space)}.")
    if space not in ("in", "out"):
        raise ValueError(f"space must be 'in' or 'out', got '{space}'.")
    if isinstance(batch_size, bool) or not isinstance(batch_size, Integral):
        raise TypeError("batch_size must be an integer.")
    if batch_size < 1:
        raise ValueError("batch_size must be a strictly positive integer.")

    if isinstance(noisy_terms, (str, bytes)) or not isinstance(noisy_terms, Sequence):
        raise TypeError("noisy_terms must be a sequence of indices of terms.")
    noisy_terms = list(noisy_terms)
    if len(noisy_terms) == 0:
        raise ValueError("noisy_terms must contain at least one index.")
    for index in noisy_terms:
        if isinstance(index, bool) or not isinstance(index, Integral):
            raise TypeError("noisy_terms must contain integers.")
        if not 0 <= index < len(terms):
            raise ValueError(f"noisy_terms must contain indices in [0, {len(terms)}), got {index}.")
        if terms[index].type != "rJ":
            raise ValueError(f"The noisy term {index} must be a 'rJ' term (residuals needed), got a 'gH' term.")
    if len(set(noisy_terms)) != len(noisy_terms):
        raise ValueError("noisy_terms must not contain duplicates.")
    if noise_variances is None:
        noise_variances = [None] * len(noisy_terms)
    if isinstance(noise_variances, (str, bytes)) or not isinstance(noise_variances, Sequence):
        raise TypeError("noise_variances must be None or a sequence (one item per noisy term).")
    if len(noise_variances) != len(noisy_terms):
        raise ValueError(
            f"noise_variances must have one item per noisy term ({len(noisy_terms)}), got {len(noise_variances)}."
        )

    # System at the solution: H with respect to p_in (all the terms), raw r and J of each term
    term_parameters = _compute_term_parameters(parametrization, parameters)
    if not numpy.all(numpy.isfinite(term_parameters)):
        raise ValueError("The parametrization gives non finite output parameters.")
    jacobian_P = _compute_jacobian_P(parametrization, parameters, term_parameters.shape[0])
    state = _evaluate_system(terms, term_parameters, jacobian_P, compute_cost=False)
    n_in = parameters.shape[0]
    hessian = state.hessian
    if not scipy.sparse.issparse(hessian):
        hessian = numpy.asarray(hessian, dtype=numpy.float64).reshape(n_in, n_in)

    # Observable parameters: non-zero diagonal of H
    diagonal = numpy.abs(numpy.asarray(hessian.diagonal(), dtype=numpy.float64))
    observed = diagonal > numpy.finfo(numpy.float64).eps * (diagonal.max() if diagonal.size > 0 else 0.0)
    n_observable = int(numpy.count_nonzero(observed))
    if n_observable == 0:
        raise ValueError("No parameter is constrained by the terms (zero Hessian).")

    # Noisy terms: rows A_i = sqrt(a_i) J_i J_P with a_i = w_i^2 W_J^2 v_i, so that M = sum A_i^T A_i
    residuals = []
    for index in noisy_terms:
        r = state.residuals[index]
        if not numpy.all(numpy.isfinite(r)):
            raise ValueError(f"The residuals of the noisy term {index} must be finite.")
        residuals.append(r)
    n_residuals = int(sum(r.size for r in residuals))
    variances: List[Union[float, numpy.ndarray]] = []
    for position, (index, r, variance) in enumerate(zip(noisy_terms, residuals, noise_variances)):
        if variance is None:
            dof = n_residuals - n_observable
            if dof <= 0:
                raise ValueError(
                    f"The noise variance cannot be estimated: {n_residuals} residuals for {n_observable} "
                    f"observable parameters. Give noise_variances."
                )
            variances.append(float(numpy.sum(r**2) / (r.size * dof / n_residuals)))
        elif isinstance(variance, Real) and not isinstance(variance, bool):
            if not numpy.isfinite(variance) or variance <= 0:
                raise ValueError(f"noise_variances[{position}] must be a finite strictly positive number.")
            variances.append(float(variance))
        else:
            variance = numpy.asarray(variance, dtype=numpy.float64)
            if variance.shape != r.shape:
                raise ValueError(
                    f"noise_variances[{position}] must be a scalar or an array of shape {r.shape}, got shape "
                    f"{variance.shape}."
                )
            if not numpy.all(numpy.isfinite(variance)) or numpy.any(variance < 0):
                raise ValueError(f"noise_variances[{position}] must contain finite non-negative values.")
            variances.append(variance)

    noise_rows = []
    for index, r, variance in zip(noisy_terms, residuals, variances):
        term = terms[index]
        _, rho_prime, rho_double_prime = _compute_rhos(term, r)
        w_J = numpy.broadcast_to(rho_prime + 2.0 * rho_double_prime * r**2, r.shape)
        scale = numpy.sqrt(term.weight**2 * w_J**2 * numpy.broadcast_to(variance, r.shape))
        A = state.jacobians[index]
        A = scipy.sparse.diags(scale) @ A if scipy.sparse.issparse(A) else scale[:, None] * A
        if jacobian_P is not None:
            A = A @ jacobian_P
        noise_rows.append(A)

    def apply_M(X: numpy.ndarray) -> numpy.ndarray:
        # M X for X of shape (n_in, k)
        result = numpy.zeros_like(X)
        for A in noise_rows:
            result += numpy.asarray(A.T @ numpy.asarray(A @ X))
        return result

    # Covariance of p_in restricted to the observable parameters: H_o^-1 M_oo H_o^-1
    H_observed = hessian[observed][:, observed] if not scipy.sparse.issparse(hessian) else (
        scipy.sparse.csr_matrix(hessian)[observed][:, observed]
    )
    solve_H = _factorize(H_observed)

    # Selection operator B (space): identity or J_P, and observable parameters of the space
    if space == "out" and jacobian_P is not None:
        B = jacobian_P
        B_unobserved = B[:, ~observed]
        depends = numpy.asarray(abs(B_unobserved).sum(axis=1)).ravel() > 0 if B_unobserved.shape[1] > 0 else (
            numpy.zeros(B.shape[0], dtype=bool)
        )
        observable = ~depends
    else:
        B = None
        observable = observed.copy()
    n_space = observable.size

    def covariance_columns(columns: numpy.ndarray) -> numpy.ndarray:
        # Columns of the covariance of the space, shape (n_space, k)
        if B is None:
            rhs = numpy.zeros((n_in, columns.size))
            rhs[columns, numpy.arange(columns.size)] = 1.0
        else:
            rhs = B[columns, :].T
            rhs = rhs.toarray() if scipy.sparse.issparse(rhs) else numpy.asarray(rhs, dtype=numpy.float64)
        X = numpy.zeros((n_in, columns.size))
        X[observed] = solve_H(rhs[observed])
        Z = numpy.zeros((n_in, columns.size))
        Z[observed] = solve_H(apply_M(X)[observed])
        C = Z if B is None else numpy.asarray(B @ Z)
        C[~observable, :] = numpy.nan
        C[:, ~observable[columns]] = numpy.nan
        return C

    if blocks is None:
        covariance = numpy.empty((n_space, n_space))
        for start in range(0, n_space, batch_size):
            columns = numpy.arange(start, min(start + batch_size, n_space))
            covariance[:, columns] = covariance_columns(columns)
        covariance = 0.5 * (covariance + covariance.T)
        return CovarianceResult(
            covariance=covariance,
            blocks=None,
            noise_variances=tuple(variances),
            observable=observable,
            n_residuals=n_residuals,
            n_observable=n_observable,
            space=space,
        )

    if isinstance(blocks, (str, bytes)) or not isinstance(blocks, Sequence):
        raise TypeError("blocks must be None or a sequence of arrays of indices.")
    groups = []
    for group in blocks:
        group = numpy.asarray(group)
        if group.ndim != 1 or group.size == 0 or not numpy.issubdtype(group.dtype, numpy.integer):
            raise ValueError("Each item of blocks must be a non-empty 1D array of integer indices.")
        if group.min() < 0 or group.max() >= n_space:
            raise ValueError(f"The indices of blocks must be in [0, {n_space}).")
        groups.append(group.astype(numpy.int64))

    results: List[Optional[numpy.ndarray]] = [None] * len(groups)
    batch: List[int] = []
    n_batch = 0
    for position in range(len(groups) + 1 if groups else 0):
        if position < len(groups) and (n_batch == 0 or n_batch + groups[position].size <= batch_size):
            batch.append(position)
            n_batch += groups[position].size
            continue
        columns = numpy.concatenate([groups[b] for b in batch])
        C = covariance_columns(columns)
        offset = 0
        for b in batch:
            group = groups[b]
            block = C[group, offset:offset + group.size]
            results[b] = 0.5 * (block + block.T)
            offset += group.size
        batch = [position]
        n_batch = groups[position].size if position < len(groups) else 0

    return CovarianceResult(
        covariance=None,
        blocks=tuple(results),
        noise_variances=tuple(variances),
        observable=observable,
        n_residuals=n_residuals,
        n_observable=n_observable,
        space=space,
    )