"""
Measure every method against the exact solution, over many random seeds.

Writes one row per run to results/errors.csv and a plot to
graphics/accuracy_by_seed.png, and prints the summary tables.

Usage:
    python evaluate.py                  # ~10 minutes, mostly PINN training
    python evaluate.py --pinn-seeds 0   # a few minutes
"""

import argparse
import csv
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from point_kinetics_exact import evaluation_times, exact_solution
from point_kinetics_scipy import solve_point_kinetics
from point_kinetics_xtfc import XTFC

ROOT = os.path.dirname(os.path.abspath(__file__))
FIELDS = ["method", "rho", "seed", "precursor_max", "precursor_mean",
          "neutron_max", "neutron_max_time_ms", "neutron_max_after_50ms", "seconds"]
UNIFORM_500 = "X-TFC, uniform grid, 500 points"
UNIFORM = "X-TFC, uniform grid, 1000 points"
PROMPT = "X-TFC, 20 prompt neurons, mixed grid"


def errors(pred, t, rho=0.003):
    """Relative errors in percent against the exact solution."""
    exact = exact_solution(t, rho)
    n = 100 * np.abs(pred["n"] / exact["n"] - 1)
    C = 100 * np.abs(pred["C"] / exact["C"] - 1)
    return {
        "precursor_max": C.max(),
        "precursor_mean": C.mean(),
        "neutron_max": n.max(),
        "neutron_max_time_ms": 1000 * t[n.argmax()],
        "neutron_max_after_50ms": n[t >= 0.05].max(),
    }


def run_radau(t, rho=0.003):
    start = time.perf_counter()
    solution = solve_point_kinetics(rho_func=lambda _: rho)
    seconds = time.perf_counter() - start
    y = solution.sol(t)
    return {"n": y[0], "C": y[1:].T}, seconds


def run_xtfc(t, seed, n_collocation=1000, n_prompt=0, grid="uniform", rho=0.003):
    start = time.perf_counter()
    model = XTFC(n_neurons=100, seed=seed, n_prompt=n_prompt, rho=rho)
    model.train(n_collocation, grid=grid, verbose=False)
    seconds = time.perf_counter() - start
    return model.predict(t), seconds


def run_pinn(t, seed, epochs=5000):
    import torch
    from point_kinetics_pinn import PINN, device, predict, train
    torch.manual_seed(seed)
    start = time.perf_counter()
    model = PINN().to(device)
    train(model, epochs=epochs, verbose=False)
    seconds = time.perf_counter() - start
    return predict(model, t), seconds


def print_table(rows, title):
    print(f"\n{title}\nMedian (worst) relative error over seeds, %\n")
    print("| Method | Seeds | Precursors, max | Neutron density, max | Neutron density after 50 ms, max | Time (s) |")
    print("|---|---|---|---|---|---|")
    for method in dict.fromkeys(r["method"] for r in rows):
        runs = [r for r in rows if r["method"] == method]
        cells = []
        for key in ("precursor_max", "neutron_max", "neutron_max_after_50ms"):
            values = [r[key] for r in runs]
            cells.append(f"{np.median(values):.2g} ({max(values):.2g})")
        seconds = np.median([r["seconds"] for r in runs])
        print(f"| {method} | {len(runs)} | {' | '.join(cells)} | {seconds:.2g} |")


def plot_by_seed(rows, save_path):
    methods = [m for m in dict.fromkeys(r["method"] for r in rows) if m != "SciPy Radau"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, key, title in zip(axes, ["precursor_max", "neutron_max"],
                              ["Precursors", "Neutron density"]):
        for i, method in enumerate(methods):
            values = [r[key] for r in rows if r["method"] == method]
            offsets = np.linspace(-0.2, 0.2, len(values)) if len(values) > 1 else [0]
            ax.plot(values, len(methods) - i + np.array(offsets), "o", ms=5, alpha=0.7)
        ax.set_xscale("log")
        ax.set_xlabel("Max relative error (%)", fontsize=11)
        ax.set_title(title, fontsize=13)
        ax.grid(True, alpha=0.3, axis="x")
    axes[0].set_yticks(range(len(methods), 0, -1), methods)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)
    print(f"\nSaved: {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Accuracy of every method over many seeds")
    parser.add_argument("--seeds", type=int, default=50, help="X-TFC seeds")
    parser.add_argument("--pinn-seeds", type=int, default=5)
    parser.add_argument("--output", default=os.path.join(ROOT, "results", "errors.csv"))
    parser.add_argument("--plot", default=os.path.join(ROOT, "graphics", "accuracy_by_seed.png"))
    args = parser.parse_args()

    t = evaluation_times()
    rows = []

    def record(method, seed, result, rho=0.003):
        pred, seconds = result
        rows.append({"method": method, "rho": rho, "seed": seed,
                     **errors(pred, t, rho), "seconds": seconds})

    record("SciPy Radau", "", run_radau(t))
    for seed in range(args.pinn_seeds):
        print(f"PINN seed {seed} ...", flush=True)
        record("Standard PINN, 5000 epochs", seed, run_pinn(t, seed))
    for seed in range(args.seeds):
        record(UNIFORM_500, seed, run_xtfc(t, seed, 500))
        record(UNIFORM, seed, run_xtfc(t, seed))
        record(PROMPT, seed, run_xtfc(t, seed, n_prompt=20, grid="mixed"))
    step = list(rows)

    # Other step sizes, from shutdown to near prompt critical (beta = 0.0067)
    for rho in (-0.003, 0.001, 0.005):
        for seed in range(args.seeds):
            record(UNIFORM, seed, run_xtfc(t, seed, rho=rho), rho)
            record(PROMPT, seed, run_xtfc(t, seed, n_prompt=20, grid="mixed", rho=rho), rho)

    print_table(step, "Step of rho = 0.003")
    for rho in (-0.003, 0.001, 0.005):
        print_table([r for r in rows if r["rho"] == rho], f"Step of rho = {rho}")

    for path in (args.output, args.plot):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(args.output, "w", newline="") as f:
        writer = csv.DictWriter(f, FIELDS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.4g}" if isinstance(v, float) else v for k, v in row.items()})
    print(f"\nSaved: {args.output}")
    plot_by_seed(step, args.plot)


if __name__ == "__main__":
    main()
