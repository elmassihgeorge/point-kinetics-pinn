# Point Kinetics PINN

Physics-Informed Neural Networks for solving the point kinetics equations in nuclear reactor dynamics. Compares a standard PINN (soft IC constraints, gradient descent) against X-TFC (hard IC constraints, least-squares) with a SciPy Radau benchmark.

![SIAM Poster](poster.jpg)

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

## Project Structure

```
├── point_kinetics_pinn.py         # Standard PINN (PyTorch)
├── point_kinetics_xtfc.py         # X-TFC solver (NumPy)
├── point_kinetics_scipy.py        # SciPy Radau benchmark
├── compare_methods.py             # Side-by-side comparison + error analysis
├── generate_poster_graphics.py    # Additional poster-quality figures
├── model_utils.py                 # Save/load PINN checkpoints
├── requirements.txt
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

# Generate all poster graphics
python generate_poster_graphics.py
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

## References

- Keepin, G.R. *Physics of Nuclear Kinetics* (1965)
- Raissi, M., Perdikaris, P. and Karniadakis, G.E. "Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations." *Journal of Computational Physics* 378 (2019)
- Schiassi, E. et al. "Extreme theory of functional connections: A fast physics-informed neural network method for solving ordinary and partial differential equations." *Neurocomputing* 457 (2021)
- Schiassi, E. et al. "Physics-informed neural networks for the point kinetics equations for nuclear reactor dynamics." *Annals of Nuclear Energy* 167 (2022)

## License

MIT
