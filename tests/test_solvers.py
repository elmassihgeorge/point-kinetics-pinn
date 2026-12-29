import os
import sys

import numpy as np
import pytest
import torch
from scipy.linalg import expm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import point_kinetics_pinn as pinn
from compare_methods import compute_errors
from evaluate import errors, run_radau, run_xtfc
from model_utils import load_model, save_model
from point_kinetics_exact import evaluation_times, exact_solution, system_matrix
from point_kinetics_scipy import BETA, LAMBDA, LAMBDA_GEN, point_kinetics_ode
from point_kinetics_xtfc import C0, XTFC

T = evaluation_times()
STEPS = [-0.003, 0.001, 0.003, 0.005]


def stack(pred):
    return np.column_stack([pred["n"], pred["C"]])


@pytest.mark.parametrize("rho", STEPS)
def test_exact_solution_matches_the_matrix_exponential(rho):
    times = np.array([0.0, 0.001, 0.01, 1.0, 10.0])
    y0 = np.concatenate([[1.0], C0])
    expected = [expm(system_matrix(rho) * t) @ y0 for t in times]
    assert np.allclose(stack(exact_solution(times, rho)), expected, rtol=1e-10)


def test_matrix_matches_the_ode():
    y = np.arange(1.0, 8.0)
    assert np.allclose(system_matrix(0.003) @ y, point_kinetics_ode(1.0, y, lambda t: 0.003))


def test_steady_state_without_reactivity():
    y0 = np.concatenate([[1.0], C0])
    # Terms of size beta / Lambda ~ 335 cancel, leaving rounding error
    assert np.allclose(system_matrix(0.0) @ y0, 0, atol=1e-10)


@pytest.mark.parametrize("rho", STEPS)
def test_radau_matches_the_exact_solution(rho):
    pred, _ = run_radau(T, rho)
    assert np.allclose(stack(pred), stack(exact_solution(T, rho)), rtol=1e-8)


@pytest.mark.parametrize("n_prompt", [0, 20])
def test_xtfc_satisfies_the_initial_conditions_exactly(n_prompt):
    model = XTFC(seed=0, n_prompt=n_prompt)
    model.train(500, verbose=False)
    pred = model.predict(np.array([0.0]))
    assert pred["n"][0] == 1.0
    assert np.array_equal(pred["C"][0], C0)


def test_xtfc_readme_numbers():
    """compare_methods.py settings: 0.26% on the precursors, 5.9% on n"""
    t = np.linspace(0, 10, 1000)
    pred, _ = run_xtfc(t, seed=42, n_collocation=500)
    result = compute_errors(pred, exact_solution(t))
    assert result["max_rel_pct"] == pytest.approx(0.26, abs=0.01)
    assert result["n_max_rel_pct"] == pytest.approx(5.9, abs=0.1)


@pytest.mark.parametrize("seed", range(5))
def test_prompt_neurons_resolve_the_prompt_jump(seed):
    before = errors(run_xtfc(T, seed)[0], T)
    after = errors(run_xtfc(T, seed, n_prompt=20, grid="mixed")[0], T)
    assert before["neutron_max"] > 2
    assert before["neutron_max_time_ms"] < 10
    assert after["neutron_max"] < 0.1
    assert after["precursor_max"] < 0.02


@pytest.mark.parametrize("rho", STEPS)
def test_prompt_neurons_help_for_other_steps(rho):
    before = errors(run_xtfc(T, 0, rho=rho)[0], T, rho)
    after = errors(run_xtfc(T, 0, n_prompt=20, grid="mixed", rho=rho)[0], T, rho)
    assert after["neutron_max"] < before["neutron_max"] / 5


def test_xtfc_is_reproducible_and_rejects_unknown_grids():
    a, b = (run_xtfc(T, seed=3)[0]["n"] for _ in range(2))
    assert np.array_equal(a, b)
    with pytest.raises(ValueError):
        XTFC(seed=0).train(grid="other")


def test_pinn_residual_is_zero_for_the_steady_state():
    class SteadyState(torch.nn.Module):
        def forward(self, t):
            y0 = torch.tensor(np.concatenate([[1.0], BETA / (LAMBDA * LAMBDA_GEN)]),
                              dtype=torch.float32, device=t.device)
            return y0 + 0 * t

    t = torch.linspace(0, 10, 20, device=pinn.device).reshape(-1, 1)
    res_n, res_C = pinn.compute_residuals(SteadyState(), t, lambda t: 0 * t)
    # Single precision, with cancelling terms of size ~335
    assert res_n.abs().max() < 1e-2
    assert res_C.abs().max() < 1e-2


def test_pinn_training_lowers_the_loss_and_survives_saving(tmp_path):
    torch.manual_seed(0)
    model = pinn.PINN(2, 16).to(pinn.device)
    history = pinn.train(model, epochs=101, n_collocation=50, verbose=False)
    assert history["loss"][-1] < history["loss"][0]
    path = tmp_path / "model.pt"
    save_model(model, history, path, {"hidden_layers": 2, "neurons_per_layer": 16})
    loaded, _, _ = load_model(path, pinn.PINN, pinn.device)
    t = np.linspace(0, 10, 5)
    assert np.array_equal(pinn.predict(model, t)["C"], pinn.predict(loaded, t)["C"])
