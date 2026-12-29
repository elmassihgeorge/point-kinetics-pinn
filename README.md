# Point Kinetics PINN

Physics-Informed Neural Networks for solving the point kinetics equations in nuclear reactor dynamics. Compares a standard PINN (soft IC constraints, gradient descent) against X-TFC (hard IC constraints, least-squares) with a SciPy Radau benchmark.

![SIAM Poster](poster.jpg)

\* Correction to the poster: the X-TFC absolute error in neutron density is not below 10⁻³ for the entire simulation. It peaks near 0.1 in the first 10 ms and stays below 10⁻³ after about 0.8 s.

## Equations

The six-group point kinetics equations model neutron density *n(t)* coupled with six delayed-neutron precursor groups *C_i(t)*:

```
dn/dt  = [(ρ − β) / Λ] · n  +  Σ λᵢCᵢ
dCᵢ/dt = (βᵢ / Λ) · n  −  λᵢCᵢ      (i = 1…6)
```

Parameters use the Keepin (1957) six-group data for U-235 thermal fission with Λ = 2×10⁻⁵ s.

## Methods

| Method | IC Handling | Training | Max relative error, precursors | Max relative error, neutron density |
|--------|-------------|----------|------|------|
| Standard PINN | Soft (penalty) | Gradient descent (Adam) | ~100% | ~90% |
| **X-TFC** | **Hard (exact via TFC)** | **Least-squares (single solve)** | **0.26%** | **5.9%** |
| SciPy Radau | Exact (numerical) | Implicit Runge-Kutta | Reference | Reference |

Errors are on 1,000 evenly spaced times from 0 to 10 s. The PINN is trained for 5,000 epochs; X-TFC uses the `compare_methods.py` settings (100 neurons, 500 collocation points, seed 42). The X-TFC neutron density error peaks in the first 10 ms and is below 1.5% after 50 ms.

## Accuracy over random seeds

`evaluate.py` measures each method against the exact solution. For a step insertion the equations are linear with constant coefficients, so the exact solution comes from the eigenvalues of the system matrix. Errors are taken at 4,000 times, half of them log-spaced so the prompt jump is covered. Every run is in `results/errors.csv`.

Max relative error for a step of ρ = 0.003, as median (worst) over seeds:

| Method | Seeds | Precursors | Neutron density |
|---|---|---|---|
| SciPy Radau | – | 3×10⁻⁹ % | 3×10⁻⁹ % |
| Standard PINN, 5,000 epochs | 5 | 100% (100%) | 90% (90%) |
| X-TFC, 500 even points | 50 | 0.14% (0.26%) | 6.8% (9.2%) |
| X-TFC, 1,000 even points | 50 | 0.19% (0.40%) | 7.8% (11%) |
| X-TFC, 20 prompt neurons, 1,000 mixed points | 50 | 0.0003% (0.011%) | 0.0036% (0.019%) |

![Max relative error of every run](graphics/accuracy_by_seed.png)

The X-TFC neutron density error comes from the prompt jump, which decays at |ρ − β|/Λ ≈ 185 s⁻¹ (about 5 ms). The random hidden weights give no neuron a slope that steep, and the even grid starts at 10 ms. In the last row, 20 of the 100 neurons have slopes on the prompt scale and 30% of the points are log-spaced from 0.1 ms. It is still one least-squares solve of the same size:

```bash
python point_kinetics_xtfc.py --prompt-neurons 20 --grid mixed
```

Other step sizes, X-TFC with 1,000 points, 50 seeds, median (worst):

| ρ | Precursors, even | Precursors, prompt neurons | Neutron density, even | Neutron density, prompt neurons |
|---|---|---|---|---|
| −0.003 | 0.093% (0.25%) | 0.0053% (0.056%) | 17% (20%) | 0.14% (0.56%) |
| 0.001 | 0.055% (0.12%) | 0.0004% (0.0015%) | 3.9% (5.0%) | 0.008% (0.030%) |
| 0.005 | 0.44% (310%) | 0.37% (190%) | 4.1% (150%) | 0.27% (100%) |

At ρ = 0.005, close to prompt critical (β = 0.0067), the neutron density grows about 6,900 times in 10 s and neither version is reliable: the precursor error is above 1% for 16 of 50 seeds with the even grid and 20 of 50 with prompt neurons.

## Project Structure

```
├── point_kinetics_pinn.py         # Standard PINN (PyTorch)
├── point_kinetics_xtfc.py         # X-TFC solver (NumPy)
├── point_kinetics_scipy.py        # SciPy Radau benchmark
├── point_kinetics_exact.py        # Exact solution for a step insertion
├── evaluate.py                    # Errors against the exact solution over many seeds
├── compare_methods.py             # Side-by-side comparison + error analysis
├── generate_poster_graphics.py    # Additional poster-quality figures
├── model_utils.py                 # Save/load PINN checkpoints
├── requirements.txt
├── tests/
├── results/                       # Errors of every run
└── graphics/                      # All generated figures (see below)
```

## Quick Start

```bash
pip install -r requirements.txt

# Run individual solvers
python point_kinetics_scipy.py
python point_kinetics_xtfc.py --neurons 100 --seed 42
python point_kinetics_pinn.py --epochs 5000

# Run full comparison (trains both methods, generates error plots)
python compare_methods.py

# Measure the errors over many seeds (about 10 minutes; --pinn-seeds 0 skips the PINN)
python evaluate.py

# Generate all poster graphics
python generate_poster_graphics.py

# Run the tests
python -m pytest tests
```

## Graphics

All figures are saved to `graphics/` at 300 DPI:

| File | Description |
|------|-------------|
| `neutron_comparison.png` | Overlay of all three methods |
| `precursor_comparison.png` | SciPy vs PINN precursor vertical stack |
| `xtfc_precursor_comparison.png` | SciPy vs X-TFC precursor vertical stack |
| `error_over_time.png` | Mean precursor error over the simulation |
| `neutron_error.png` | Absolute error in neutron density |
| `pinn_training.png` | PINN training loss convergence |
| `pinn_solution.png` | Standard PINN neutron density + precursors |
| `xtfc_solution.png` | X-TFC neutron density + precursors |
| `scipy_benchmark.png` | SciPy reference solution + residuals |
| `precursor_panels.png` | Individual precursor group dynamics |
| `ramp_vs_step.png` | Step vs ramp reactivity response |
| `method_summary_table.png` | Visual comparison table |
| `accuracy_by_seed.png` | Max error of every run in `evaluate.py` |

## References

- Keepin, G.R. *Physics of Nuclear Kinetics* (1965)
- Raissi, M., Perdikaris, P. and Karniadakis, G.E. "Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations." *Journal of Computational Physics* 378 (2019)
- Schiassi, E. et al. "Extreme theory of functional connections: A fast physics-informed neural network method for solving ordinary and partial differential equations." *Neurocomputing* 457 (2021)
- Schiassi, E. et al. "Physics-informed neural networks for the point kinetics equations for nuclear reactor dynamics." *Annals of Nuclear Energy* 167 (2022)

## License

MIT
