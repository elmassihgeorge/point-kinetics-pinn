"""
Exact solution of the point kinetics equations for a step reactivity insertion.

With constant reactivity the equations are linear, dy/dt = A y, so
y(t) = V exp(D t) V^-1 y0 with A = V D V^-1.
"""

import numpy as np

from point_kinetics_scipy import BETA, LAMBDA, BETA_TOTAL, LAMBDA_GEN


def system_matrix(rho=0.003):
    """Matrix A of dy/dt = A y, with y = [n, C1, ..., C6]."""
    A = np.zeros((7, 7))
    A[0, 0] = (rho - BETA_TOTAL) / LAMBDA_GEN
    A[0, 1:] = LAMBDA
    A[1:, 0] = BETA / LAMBDA_GEN
    A[1:, 1:] = -np.diag(LAMBDA)
    return A


def exact_solution(t, rho=0.003):
    """Neutron density and precursors at times *t*, starting from steady state."""
    y0 = np.concatenate([[1.0], BETA / (LAMBDA * LAMBDA_GEN)])
    rates, V = np.linalg.eig(system_matrix(rho))
    y = (np.exp(np.outer(t, rates)) * np.linalg.solve(V, y0)) @ V.T
    return {"n": y.real[:, 0], "C": y.real[:, 1:]}


def evaluation_times(t_max=10.0, n_points=4000):
    """Times from 0 to *t_max*: half evenly spaced, half log-spaced from 1 us.

    An even grid alone has no points inside the prompt jump (~5 ms).
    """
    half = n_points // 2
    return np.unique(np.concatenate([
        np.linspace(0, t_max, half), np.geomspace(1e-6, t_max, half)]))
