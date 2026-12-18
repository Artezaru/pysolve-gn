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
from dataclasses import dataclass
from typing import List, Optional, Sequence, Union

import numpy
import scipy.sparse

from .evaluation import (
    _compute_jacobian_P,
    _compute_rhos,
    _compute_term_cost,
    _compute_term_parameters,
)
from .loss_functions import _build_tilde_R_and_tilde_J
from .parametrization import Parametrization
from .solver_common import _check_shape, _validate_terms
from .term import Term


_VALID_OPERATORS = "rJgHc"


@dataclass
class SystemEvaluation:
    r"""
    Quantities of a weighted sum of terms evaluated by :func:`evaluate` at given input
    parameters :math:`\mathbf{p}_{in}`.

    Every quantity that was not requested in ``operators`` is None.

    Attributes
    ----------
    residuals: Optional[numpy.ndarray]
        The stacked weighted robust residuals
        :math:`\mathbf{r} = [\sqrt{w_1} \tilde{\mathbf{r}}_1, \dots, \sqrt{w_n} \tilde{\mathbf{r}}_n]`
        with shape ``(n_r,)``, where ``n_r`` is the total number of residuals of the terms.

    jacobian: Optional[Union[numpy.ndarray, scipy.sparse.csr_matrix]]
        The stacked weighted robust Jacobians
        :math:`\mathbf{J} = [\sqrt{w_1} \tilde{\mathbf{J}}_1 \mathbf{J}_P, \dots]` with
        respect to :math:`\mathbf{p}_{in}`, with shape ``(n_r, n_in)``. Sparse (CSR) if at
        least one term or the parametrization returns a sparse matrix, dense otherwise.

    gradient: Optional[numpy.ndarray]
        The second term :math:`\mathbf{g} = \sum_i w_i \mathbf{g}_i` with respect to
        :math:`\mathbf{p}_{in}`, with shape ``(n_in,)`` (the same vector as the solver).

    hessian: Optional[Union[numpy.ndarray, scipy.sparse.spmatrix]]
        The Gauss-Newton Hessian :math:`\mathbf{H} = \sum_i w_i \mathbf{H}_i` with
        respect to :math:`\mathbf{p}_{in}`, with shape ``(n_in, n_in)``.

    cost: Optional[float]
        The total cost :math:`C = \sum_i w_i c_i`.

    term_parameters: numpy.ndarray
        The output parameters :math:`\mathbf{p}_{out} = P(\mathbf{p}_{in})` given to the
        terms (always computed).

    term_residuals: Optional[List[Optional[numpy.ndarray]]]
        The raw residuals :math:`\mathbf{r}_i(\mathbf{p}_{out})` of each term, without
        weight nor loss (None for ``gH`` terms). Given if ``"r"`` or ``"J"`` is requested.

    term_jacobians: Optional[List[Optional[Union[numpy.ndarray, scipy.sparse.spmatrix]]]]
        The raw Jacobians :math:`\partial \mathbf{r}_i / \partial \mathbf{p}_{out}` of each
        term, without weight, loss nor parametrization (None for ``gH`` terms). Given if
        ``"J"`` is requested.

    term_costs: Optional[List[float]]
        The cost :math:`c_i` of each term, without weight. Given if ``"c"`` is requested.
    """

    residuals: Optional[numpy.ndarray]
    jacobian: Optional[Union[numpy.ndarray, scipy.sparse.csr_matrix]]
    gradient: Optional[numpy.ndarray]
    hessian: Optional[Union[numpy.ndarray, scipy.sparse.spmatrix]]
    cost: Optional[float]
    term_parameters: numpy.ndarray
    term_residuals: Optional[List[Optional[numpy.ndarray]]]
    term_jacobians: Optional[List[Optional[Union[numpy.ndarray, scipy.sparse.spmatrix]]]]
    term_costs: Optional[List[float]]


def _validate_operators(operators: str) -> str:
    r"""
    Check that ``operators`` is a non-empty string of distinct characters among
    ``"rJgHc"``.
    """
    if not isinstance(operators, str):
        raise TypeError(f"operators must be a string, got {type(operators)}.")
    if len(operators) == 0:
        raise ValueError(f"operators cannot be empty. Use characters among '{_VALID_OPERATORS}'.")
    unknown = sorted(set(operators) - set(_VALID_OPERATORS))
    if unknown:
        raise ValueError(
            f"Unknown operators {unknown}. Valid operators are the characters of '{_VALID_OPERATORS}'."
        )
    if len(set(operators)) != len(operators):
        raise ValueError(f"operators cannot contain duplicated characters, got '{operators}'.")
    return operators


def _stack(blocks: List[Union[numpy.ndarray, scipy.sparse.spmatrix]]):
    r"""
    Stack row blocks: CSR if at least one block is sparse, dense otherwise.
    """
    if any(scipy.sparse.issparse(block) for block in blocks):
        return scipy.sparse.vstack(
            [scipy.sparse.csr_matrix(block) for block in blocks], format="csr"
        )
    return numpy.vstack(blocks)


def evaluate(
    terms: Union[Term, Sequence[Term]],
    parameters: numpy.ndarray,
    operators: str = "rJgHc",
    *,
    parametrization: Optional[Parametrization] = None,
) -> SystemEvaluation:
    r"""
    Evaluate the quantities of the weighted sum of terms at given input parameters
    :math:`\mathbf{p}_{in}`, exactly as the solver sees them.

    The terms are evaluated at :math:`\mathbf{p}_{out} = P(\mathbf{p}_{in})` (identity if
    no parametrization is given), and the quantities are given with respect to
    :math:`\mathbf{p}_{in}` (chain rule of the parametrization). Each requested quantity
    is selected by one character of ``operators``:

    - ``"r"``: the stacked weighted robust residuals
      :math:`\mathbf{r} = [\sqrt{w_i} \tilde{\mathbf{r}}_i]_i`,
    - ``"J"``: the stacked weighted robust Jacobians
      :math:`\mathbf{J} = [\sqrt{w_i} \tilde{\mathbf{J}}_i \mathbf{J}_P]_i`,
    - ``"g"``: the second term :math:`\mathbf{g} = \sum_i w_i \mathbf{g}_i`,
    - ``"H"``: the Gauss-Newton Hessian :math:`\mathbf{H} = \sum_i w_i \mathbf{H}_i`,
    - ``"c"``: the total cost :math:`C = \sum_i w_i c_i`.

    where :math:`\tilde{\mathbf{r}}_i` and :math:`\tilde{\mathbf{J}}_i` are the robust
    residuals and Jacobian of the term :math:`i` (equal to the raw ones for the
    ``"linear"`` loss). The quantities are consistent with each other and with
    :func:`solve`:

    .. math::

        \mathbf{J}^T \mathbf{r} = \mathbf{g}
        \qquad
        \mathbf{J}^T \mathbf{J} = \mathbf{H}

    For ``rJ`` terms without ``cost_func`` and with the ``"linear"`` loss,
    :math:`C = \frac{1}{2} \|\mathbf{r}\|^2` and :math:`\mathbf{g}` is the gradient of
    :math:`C`. With a robust loss, :math:`\mathbf{g}` is still the exact gradient of
    :math:`C = \sum_i w_i \frac{1}{2} \sum_j \rho(r_{ij}^2)` but :math:`C \neq \frac{1}{2} \|\mathbf{r}\|^2`.

    Each term is evaluated once, whatever the requested operators: the residual and
    Jacobian functions of a ``rJ`` term are called only if one of ``"rJgH"`` is
    requested (the residual function alone if only ``"r"`` or ``"c"`` is requested).

    .. note::

        Only :class:`Term` objects are supported (not :class:`BatchTerm`).

    .. warning::

        ``"r"`` and ``"J"`` are only defined for ``rJ`` terms: a ``ValueError`` is raised
        if they are requested and one of the terms is a ``gH`` term. ``"g"``, ``"H"`` and
        ``"c"`` accept both types.

    Parameters
    ----------
    terms: Union[Term, Sequence[Term]]
        The term or the non-empty sequence of terms of the least squares problem.

    parameters: numpy.ndarray
        The input parameters :math:`\mathbf{p}_{in}` with shape ``(n_in,)``. Must be
        finite.

    operators: str, optional
        The requested quantities, as a non-empty string of distinct characters among
        ``"rJgHc"`` (any order). Default is ``"rJgHc"`` (all of them).

    parametrization: Optional[Parametrization], optional
        The parametrization :math:`\mathbf{p}_{out} = P(\mathbf{p}_{in})`, as given to
        :func:`solve`. Default is None (identity).

    Returns
    -------
    SystemEvaluation
        The requested quantities (None for the ones not requested), with the output
        parameters and the raw quantities of each term.

    Raises
    ------
    TypeError
        If ``terms``, ``operators`` or ``parametrization`` has a wrong type.
    ValueError
        If ``parameters`` is not a finite 1D array, if the parametrization gives non
        finite output parameters, if ``operators`` is invalid, if ``"r"`` or ``"J"`` is
        requested with a ``gH`` term, or if a term returns a quantity with a wrong
        shape.

    Examples
    --------
    .. code-block:: python

        from pysolvegn import Term, evaluate

        data = Term.from_rJ(r_func, J_func, loss="cauchy")
        regularization = Term.from_gH(g_func, H_func, weight=1e-2)

        system = evaluate([data, regularization], p, "gHc")
        system.gradient, system.hessian, system.cost

        stacked = evaluate(data, p, "rJ")
        stacked.jacobian.T @ stacked.residuals  # == evaluate(data, p, "g").gradient

    """
    # Inputs
    terms = _validate_terms(terms, Term)
    parameters = numpy.asarray(parameters, dtype=numpy.float64)
    if parameters.ndim != 1:
        raise ValueError(f"parameters must be a 1D array, got {parameters.ndim} dimensions.")
    if not numpy.all(numpy.isfinite(parameters)):
        raise ValueError("parameters must contain only finite values.")
    operators = _validate_operators(operators)
    if parametrization is not None and not isinstance(parametrization, Parametrization):
        raise TypeError("parametrization must be an instance of the Parametrization class.")

    want_r = "r" in operators
    want_J = "J" in operators
    want_g = "g" in operators
    want_H = "H" in operators
    want_c = "c" in operators
    if want_r or want_J:
        gH_indices = [index for index, term in enumerate(terms) if term.type == "gH"]
        if gH_indices:
            raise ValueError(
                f"The stacked residuals 'r' and Jacobian 'J' are only defined for 'rJ' terms, "
                f"but the terms {gH_indices} are 'gH' terms. Request only 'gHc' for them."
            )

    # Parameters given to the terms and chain rule
    term_parameters = _compute_term_parameters(parametrization, parameters)
    if not numpy.all(numpy.isfinite(term_parameters)):
        raise ValueError("The parametrization gives non finite output parameters.")
    n_out = term_parameters.shape[0]
    need_jacobians = want_J or want_g or want_H
    jacobian_P = (
        _compute_jacobian_P(parametrization, parameters, n_out) if need_jacobians else None
    )

    stacked_residuals: List[numpy.ndarray] = []
    stacked_jacobians: List[Union[numpy.ndarray, scipy.sparse.spmatrix]] = []
    term_residuals: List[Optional[numpy.ndarray]] = []
    term_jacobians: List[Optional[Union[numpy.ndarray, scipy.sparse.spmatrix]]] = []
    term_costs: List[float] = []
    hessian = 0.0
    gradient = 0.0

    for index, term in enumerate(terms):
        weight = term.weight
        r = None
        J = None
        rho = None

        if term.type == "rJ":
            # Residuals: needed by every operator except a 'c' given by a cost_func
            if want_r or need_jacobians or (want_c and term.c_func is None):
                r = numpy.asarray(term.r_func(term_parameters), dtype=numpy.float64)
                if r.ndim != 1:
                    raise ValueError(
                        f"The residual function of the term {index} must return a 1D array, got shape {r.shape}."
                    )
                rho, rho_prime, rho_double_prime = _compute_rhos(term, r)

            if need_jacobians:
                J = term.J_func(term_parameters)
                if not scipy.sparse.issparse(J):
                    J = numpy.asarray(J, dtype=numpy.float64)
                _check_shape(f"The Jacobian of the term {index}", J, (r.shape[0], n_out))

            if want_r or need_jacobians:
                # Robust loss: r~, J~ (the residuals alone if J is not needed)
                if term.loss == "linear":
                    r_tilde, J_tilde = r, J
                elif J is not None:
                    r_tilde, J_tilde = _build_tilde_R_and_tilde_J(r, J, rho_prime, rho_double_prime)
                else:
                    # r~ does not depend on J: use a zero column to reuse the same formula
                    r_tilde, _ = _build_tilde_R_and_tilde_J(
                        r, numpy.zeros((r.shape[0], 1)), rho_prime, rho_double_prime
                    )
                    J_tilde = None

                # Chain rule of the parametrization: J~ @ J_P
                if J_tilde is not None and jacobian_P is not None:
                    J_tilde = J_tilde @ jacobian_P

                if want_r:
                    stacked_residuals.append(numpy.sqrt(weight) * numpy.asarray(r_tilde).ravel())
                if want_J:
                    stacked_jacobians.append(numpy.sqrt(weight) * J_tilde)
                if want_H:
                    hessian = hessian + weight * (J_tilde.T @ J_tilde)
                if want_g:
                    gradient = gradient + weight * (J_tilde.T @ r_tilde)

        elif term.type == "gH":
            if want_g:
                g = numpy.asarray(term.g_func(term_parameters), dtype=numpy.float64)
                _check_shape(f"The gradient of the term {index}", g, (n_out,))
                if jacobian_P is not None:
                    g = jacobian_P.T @ g
                gradient = gradient + weight * g
            if want_H:
                H = term.H_func(term_parameters)
                if not scipy.sparse.issparse(H):
                    H = numpy.asarray(H, dtype=numpy.float64)
                _check_shape(f"The Hessian of the term {index}", H, (n_out, n_out))
                if jacobian_P is not None:
                    H = jacobian_P.T @ H @ jacobian_P
                hessian = hessian + weight * H

        else:
            raise ValueError(f"Unknown term type: {term.type}")

        term_residuals.append(r)
        term_jacobians.append(J)
        if want_c:
            term_costs.append(_compute_term_cost(term, term_parameters, rho))

    # terms is non-empty and every term contributes to g and H: no scalar 0.0 left
    if want_g:
        gradient = numpy.asarray(gradient, dtype=numpy.float64).ravel()

    return SystemEvaluation(
        residuals=numpy.concatenate(stacked_residuals) if want_r else None,
        jacobian=_stack(stacked_jacobians) if want_J else None,
        gradient=gradient if want_g else None,
        hessian=hessian if want_H else None,
        cost=float(sum(term.weight * c for term, c in zip(terms, term_costs))) if want_c else None,
        term_parameters=term_parameters,
        term_residuals=term_residuals if (want_r or want_J) else None,
        term_jacobians=term_jacobians if want_J else None,
        term_costs=term_costs if want_c else None,
    )
