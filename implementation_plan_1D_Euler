# QAPINN vs CPINN for 1D Compressible Euler Equations — Sod Shock Tube

## Objective

Build a comprehensive, executable Colab notebook (`QAPINN_Euler_ShockTube.ipynb`) comparing a Classical PINN (CPINN) against a Quantum-Assisted PINN (QAPINN) for solving the 1D Compressible Euler Equations on the Sod Shock Tube benchmark.

## Architecture & Design

This notebook follows the same proven conventions established in your existing [QAPINN_1D_Poisson_Colab.py](file:///c:/Users/venna/Documents/BQP%20-%20Challenge/QAPINN_1D_Poisson_Colab.py) and [BQP_WISER_QAPINN_CFD_Challenge.py](file:///c:/Users/venna/Documents/BQP%20-%20Challenge/BQP_WISER_QAPINN_CFD_Challenge.py) — same VQC design (Chebyshev encoding + angle embedding + CNOT ladder), same training infrastructure, same XAI methodology — but adapted for a **system of 3 coupled hyperbolic PDEs** with **shock discontinuities**.

### Key Physics Differences from Poisson

| Aspect | 1D Poisson (existing) | 1D Euler (this notebook) |
|--------|----------------------|--------------------------|
| PDE type | Elliptic (scalar) | Hyperbolic system (3 eqs) |
| Variables | 1 (u) | 3 (ρ, v, p) |
| Inputs | 1 (x) | 2 (x, t) |
| Solution character | Smooth sinusoid | Shock, contact, rarefaction |
| Spectral content | Single frequency | Broadband (Gibbs phenomenon) |
| Analytical solution | Trivial | Riemann solver required |

---

## Proposed Changes

### [NEW] `QAPINN_Euler_ShockTube.py` — Master notebook source

This single Python file will contain all 12 cells with `### [NEW COLAB CELL - ...]` markers, following the exact same format as your Poisson notebook. It will then be compiled into `.ipynb` by the final cell.

---

### Phase 1: Setup and Mathematics (Cells 1–3)

#### Cell 1 (Markdown): Mathematical Formulation
- 1D Euler equations in conservative form: conservation of mass, momentum, energy
- Ideal gas EOS: $p = (\gamma - 1)(E - \frac{1}{2}\rho v^2)$ with $\gamma = 1.4$
- Sod shock tube initial conditions (piecewise constant at $x = 0.5$)
- PINN loss = $\lambda_\text{PDE} \mathcal{L}_\text{PDE} + \lambda_\text{IC} \mathcal{L}_\text{IC} + \lambda_\text{BC} \mathcal{L}_\text{BC}$
- PDE residual loss for all 3 conservation laws
- Discussion of Rankine-Hugoniot jump conditions and why PINNs struggle

#### Cell 2 (Code): Library Imports
- PyTorch, PennyLane, Matplotlib, time, tracemalloc, numpy, scipy
- Same device config, seed, hyperparameters as Poisson notebook
- `lightning.qubit` / `default.qubit` fallback

#### Cell 3 (Code): Sod Shock Tube Data Generation
- **Exact Riemann solver**: Implement the exact solution for the Sod problem using the iterative pressure-finding algorithm from Toro (1999)
  - Left state: $(\rho_L, v_L, p_L) = (1.0, 0.0, 1.0)$
  - Right state: $(\rho_R, v_R, p_R) = (0.125, 0.0, 0.1)$
  - Domain: $x \in [0, 1]$, $t \in [0, 0.25]$
- Generate training collocation points (interior, IC, BC)
- Generate test grid at $t = 0.2$ and generalization grid at $t = 0.25$ (unseen)
- Sanity-check plots of IC and exact solution at $t = 0.2$

### Phase 2: Network Architectures (Cells 4–7)

#### Cell 4 (Markdown): CPINN Architecture
- Standard MLP: $[2] \to [64] \to [64] \to [64] \to [3]$ (inputs: x,t; outputs: ρ, v, p)
- Spectral bias discussion: why $\tanh$-based networks preferentially learn low-frequency modes
- Cite Rahaman et al. (2019) spectral bias paper
- Explain why shocks (step functions → infinite Fourier series) are pathological for classical nets

#### Cell 5 (Code): CPINN Implementation
- `ClassicalPINN` with `n_inputs=2`, `n_outputs=3`, `hidden_size=64`, `n_hidden=3`
- Xavier init, `tanh` activation, `get_layer_activations()` for XAI

#### Cell 6 (Markdown): QAPINN Architecture
- Same Chebyshev encoding strategy, adapted for 2D input (x, t)
  - Use 4 qubits: 2 from Chebyshev(x), 2 from Chebyshev(t) — multi-input encoding
- VQC ansatz: RX, RY, RZ rotations + CNOT ladder, 3 layers
- Measurement: $\langle Z_i \rangle$ expectation values
- Fourier expressivity argument: why VQC's trigonometric basis is naturally suited for discontinuities
- Discussion of how the quantum layer avoids spectral bias

#### Cell 7 (Code): VQC & QAPINN Implementation
- `chebyshev_feature_map_2d(x, t, n_qubits)` — Chebyshev encoding for 2 inputs
- `create_quantum_circuit()` with PennyLane QNode, `interface='torch'`
- `QuantumLayer` wrapping the VQC
- `QAPINN` class: `[2] → [QuantumLayer(4q)] → [64] → [64] → [3]`
- Parameter comparison printout

### Phase 3: Training and Metric Tracking (Cells 8–9)

#### Cell 8 (Markdown): Training Design
- PDE residual computation for all 3 Euler equations using `torch.autograd.grad`
- Metrics tracked: PDE residual, relative L2, training time, peak memory, generalization
- Discuss gradient flow challenges in hyperbolic systems

#### Cell 9 (Code): Training Loop
- `compute_euler_residuals(model, x, t)` — returns 3 residuals (mass, momentum, energy)
- `train_model()` with Adam optimizer, gradient clipping, LR scheduler
- Train both CPINN and QAPINN under identical conditions
- Post-training evaluation on test grid and generalization grid
- Comprehensive metrics table

### Phase 4: Comparative XAI & Visualizations (Cells 10–11)

#### Cell 10 (Markdown): XAI Methodology
- Feature map analysis adapted for shock problems
- Why activation analysis is the right XAI tool for PDE solvers
- How to interpret neuron responses near discontinuities

#### Cell 11 (Code): All Visualizations
1. **Loss & Error Curves**: Overlaid total loss, PDE residual, relative L2
2. **Prediction vs Ground Truth (Shock Profile)**: ρ, v, p at $t = 0.2$ — CPINN vs QAPINN vs Exact, with shock front highlighted
3. **Comparative Feature Analysis**: Layer activations showing quantum vs classical feature extraction near the shock
4. **Summary Dashboard**: Parameter count, memory, timing, metrics

### Phase 5: Automated Notebook Generation (Cell 12)

#### Cell 12 (Code): `.ipynb` Compilation
- Parse all cells from the source file
- Build notebook JSON using `json` module
- Write `QAPINN_Euler_ShockTube.ipynb`
- `google.colab.files.download()` trigger

---

## Key Design Decisions

> [!IMPORTANT]
> **Euler PDE residuals require careful autograd**: Unlike Poisson (only $u_{xx}$), the Euler system needs first-order derivatives $\partial_t$ and $\partial_x$ of all 3 conserved quantities. The energy equation involves products of variables, making the computational graph deep. We use `create_graph=True` and `retain_graph=True` throughout.

> [!IMPORTANT]
> **Sod Shock Tube exact solution**: We implement a proper iterative Riemann solver (Newton-Raphson on the pressure function) rather than relying on approximate or tabulated solutions. This is standard in CFD validation (Toro, "Riemann Solvers and Numerical Methods for Fluid Dynamics", 3rd Ed., 2009).

> [!WARNING]
> **VQC batch processing**: The per-sample quantum circuit evaluation loop is inherently sequential on classical simulators. For the 2D Euler problem with 2000+ collocation points, this will be **significantly slower** than the CPINN. We mitigate by using a moderate number of collocation points (1000 interior) and moderate epochs (1500). The notebook includes timing comparisons to honestly report this overhead.

> [!NOTE]  
> **Conservative vs. Primitive Variables**: We train the PINN to directly output **primitive variables** $(\rho, v, p)$ rather than conserved variables $(\rho, \rho v, E)$. This is standard for PINNs on Euler equations because (1) the loss involves physical quantities directly, (2) it avoids numerical issues from recovering pressure via the EOS during training, and (3) the exact solution is expressed in primitive variables.

---

## Open Questions

> [!IMPORTANT]
> **Epoch count**: Given that the QAPINN is ~50-100× slower per epoch than the CPINN on a CPU simulator, I plan to use **1500 epochs** as default. This balances meaningful convergence against reasonable runtime on Colab (~30 min for QAPINN). Should I adjust this, or add a `USE_FULL_TRAINING` toggle like in your existing notebooks?

> [!IMPORTANT]
> **Qubit allocation for 2D input**: With 4 qubits total and 2 inputs (x, t), I propose splitting as 2 qubits for Chebyshev(x) + 2 qubits for Chebyshev(t). An alternative is to use all 4 qubits with a combined encoding $[\cos(k \cdot \arccos(2x-1)), \cos(k \cdot \arccos(2t/t_{max}-1))]$ interleaved. Do you have a preference?

---

## Verification Plan

### Automated Tests
- The Riemann solver output will be verified against known values from Toro (1999): at $t = 0.2$ the shock is at $x \approx 0.85$, contact at $x \approx 0.69$, rarefaction tail at $x \approx 0.26$
- Parameter counts will be printed and compared

### Manual Verification
- Run the complete notebook in Google Colab to verify end-to-end execution
- Visually confirm the shock, contact discontinuity, and rarefaction fan are resolved in the plots
- Confirm all 5+ visualization figures generate correctly
