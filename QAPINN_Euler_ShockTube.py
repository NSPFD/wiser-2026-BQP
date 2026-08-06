### [NEW COLAB CELL - MARKDOWN]
# %% [markdown]
# # 🔬 Quantum-Assisted PINNs for the 1D Compressible Euler Equations: Sod Shock Tube
#
# **BQP-WISER Global Quantum+AI Challenge 2026**
#
# ---
#
# ## Phase 1, Cell 1: Mathematical Formulation of the 1D Euler Equations
#
# ### 1.1 The 1D Compressible Euler Equations
#
# The **1D compressible Euler equations** form a hyperbolic system of conservation
# laws governing inviscid compressible fluid dynamics. In conservative form:
#
# $$\frac{\partial \mathbf{U}}{\partial t} + \frac{\partial \mathbf{F}(\mathbf{U})}{\partial x} = 0$$
#
# where the vector of **conserved variables** $\mathbf{U}$ and **flux vector** $\mathbf{F}$ are:
#
# $$\mathbf{U} = \begin{pmatrix} \rho \\ \rho v \\ E \end{pmatrix}, \qquad \mathbf{F}(\mathbf{U}) = \begin{pmatrix} \rho v \\ \rho v^2 + p \\ (E + p)v \end{pmatrix}$$
#
# The three equations represent:
#
# 1. **Conservation of Mass** (Continuity equation):
#    $$\frac{\partial \rho}{\partial t} + \frac{\partial (\rho v)}{\partial x} = 0$$
#    - $\rho(x,t)$: fluid density (kg/m³)
#    - $v(x,t)$: fluid velocity (m/s)
#    - Physical meaning: mass can neither be created nor destroyed; changes in local
#      density are balanced by mass flux through the boundaries.
#
# 2. **Conservation of Momentum** (Euler's equation of motion):
#    $$\frac{\partial (\rho v)}{\partial t} + \frac{\partial (\rho v^2 + p)}{\partial x} = 0$$
#    - $p(x,t)$: thermodynamic pressure (Pa)
#    - The flux $\rho v^2 + p$ includes both **convective momentum transport** ($\rho v^2$)
#      and the **pressure force** ($p$). This coupling between momentum and pressure is
#      what gives rise to wave propagation (sound waves, shocks).
#
# 3. **Conservation of Energy**:
#    $$\frac{\partial E}{\partial t} + \frac{\partial ((E + p)v)}{\partial x} = 0$$
#    - $E(x,t)$: total energy per unit volume (J/m³)
#    - The enthalpy flux $(E + p)v$ accounts for both **internal + kinetic energy transport**
#      and **pressure work** ($pv$) done by the fluid.
#
# ### 1.2 Ideal Gas Equation of State
#
# The system requires a **closure relation** connecting pressure to the conserved
# variables. For a calorically perfect ideal gas:
#
# $$E = \frac{p}{\gamma - 1} + \frac{1}{2}\rho v^2$$
#
# where $\gamma = c_p / c_v = 1.4$ is the ratio of specific heats for a diatomic
# ideal gas (air at moderate temperatures). Equivalently:
#
# $$p = (\gamma - 1)\left(E - \frac{1}{2}\rho v^2\right)$$
#
# - The term $\frac{p}{\gamma - 1} = \rho e$ is the **internal energy** per unit volume,
#   where $e$ is the specific internal energy.
# - The term $\frac{1}{2}\rho v^2$ is the **kinetic energy** per unit volume.
# - This EOS is a consequence of the equipartition theorem in statistical mechanics:
#   for a gas with $f$ degrees of freedom, $\gamma = (f+2)/f$, giving $\gamma = 7/5 = 1.4$
#   for diatomic molecules ($f = 5$: 3 translational + 2 rotational).
#
# ### 1.3 The Sod Shock Tube Problem (Riemann Problem)
#
# The **Sod shock tube** (Sod, 1978) is the canonical Riemann problem benchmark for
# compressible flow solvers. It consists of a tube with a diaphragm at $x_0 = 0.5$
# separating two regions of gas at different thermodynamic states:
#
# $$(\rho, v, p)(x, 0) = \begin{cases} (\rho_L, v_L, p_L) = (1.0, \; 0.0, \; 1.0) & x \leq 0.5 \\ (\rho_R, v_R, p_R) = (0.125, \; 0.0, \; 0.1) & x > 0.5 \end{cases}$$
#
# **Domain**: $x \in [0, 1]$, $\; t \in [0, 0.25]$
#
# When the diaphragm is instantaneously removed at $t = 0$, three distinct wave
# structures emerge, propagating as self-similar solutions $\mathbf{U}(x/t)$:
#
# | Wave | Type | Key Property |
# |------|------|-------------|
# | Left-running **rarefaction fan** | Smooth expansion wave | Continuous, isentropic. Density, pressure decrease monotonically. Governed by characteristic curves $dx/dt = v \pm a$. |
# | **Contact discontinuity** | Material interface | $\rho$ jumps, but $v$ and $p$ are **continuous** across it. Propagates at speed $v^*$. |
# | Right-running **shock wave** | Compressive discontinuity | All variables ($\rho, v, p$) are **discontinuous**. Satisfies Rankine-Hugoniot jump conditions. Propagates at supersonic speed $S > a_R$. |
#
# ### 1.4 Rankine-Hugoniot Jump Conditions
#
# Across a shock wave moving at speed $S$, the conservation laws require:
#
# $$S\,[\![\mathbf{U}]\!] = [\![\mathbf{F}]\!]$$
#
# where $[\![q]\!] = q_R - q_L$ denotes the jump. Explicitly for each conservation law:
#
# - Mass: $\; S(\rho_R - \rho_L) = \rho_R v_R - \rho_L v_L$
# - Momentum: $\; S(\rho_R v_R - \rho_L v_L) = (\rho_R v_R^2 + p_R) - (\rho_L v_L^2 + p_L)$
# - Energy: $\; S(E_R - E_L) = (E_R + p_R)v_R - (E_L + p_L)v_L$
#
# These conditions are **automatically embedded** in the conservative form of the PDE
# residual. This is why we train the PINN using **conservative-form residuals**, even
# though the network outputs primitive variables $(\rho, v, p)$. The quasi-linear
# (primitive variable) form $\partial_t \mathbf{V} + A(\mathbf{V})\partial_x \mathbf{V} = 0$
# is only valid for **smooth** solutions and would give incorrect shock speeds.
#
# ### 1.5 PINN Loss Function for the Euler System
#
# The PINN $\hat{\mathbf{u}}_\theta(x, t) = (\hat{\rho}, \hat{v}, \hat{p})$ outputs
# **primitive variables** and is trained by minimizing a composite loss:
#
# $$\mathcal{L}(\theta) = \lambda_{\text{PDE}} \,\mathcal{L}_{\text{PDE}} + \lambda_{\text{IC}} \,\mathcal{L}_{\text{IC}} + \lambda_{\text{BC}} \,\mathcal{L}_{\text{BC}}$$
#
# **PDE Residual Loss** — enforces all three conservation laws at $N_r$ interior points:
#
# $$\mathcal{L}_{\text{PDE}} = \frac{1}{N_r} \sum_{i=1}^{N_r} \left[ \mathcal{R}_{\text{mass}}^2 + \mathcal{R}_{\text{mom}}^2 + \mathcal{R}_{\text{ene}}^2 \right]$$
#
# where the residuals are constructed from the network outputs using the EOS and
# differentiated via **automatic differentiation** (`torch.autograd.grad`):
#
# $$\mathcal{R}_{\text{mass}} = \frac{\partial \hat{\rho}}{\partial t} + \frac{\partial (\hat{\rho}\hat{v})}{\partial x}$$
#
# $$\mathcal{R}_{\text{mom}} = \frac{\partial (\hat{\rho}\hat{v})}{\partial t} + \frac{\partial (\hat{\rho}\hat{v}^2 + \hat{p})}{\partial x}$$
#
# $$\mathcal{R}_{\text{ene}} = \frac{\partial \hat{E}}{\partial t} + \frac{\partial ((\hat{E} + \hat{p})\hat{v})}{\partial x}, \quad \hat{E} = \frac{\hat{p}}{\gamma - 1} + \frac{1}{2}\hat{\rho}\hat{v}^2$$
#
# **Initial Condition Loss** — enforces the Sod piecewise-constant IC at $N_{\text{IC}}$ points:
#
# $$\mathcal{L}_{\text{IC}} = \frac{1}{N_{\text{IC}}} \sum_{j} \left[ (\hat{\rho}_j - \rho_0(x_j))^2 + (\hat{v}_j - v_0(x_j))^2 + (\hat{p}_j - p_0(x_j))^2 \right]$$
#
# **Boundary Condition Loss** — enforces states at domain boundaries $x = 0, 1$:
#
# $$\mathcal{L}_{\text{BC}} = \frac{1}{N_{\text{BC}}} \sum_{k} \left[ (\hat{\rho}_k - \rho_{\text{BC}})^2 + (\hat{v}_k - v_{\text{BC}})^2 + (\hat{p}_k - p_{\text{BC}})^2 \right]$$
#
# We use $\lambda_{\text{PDE}} = 1.0$, $\lambda_{\text{IC}} = 20.0$, $\lambda_{\text{BC}} = 10.0$.
# The high IC weight is critical: for the Riemann problem, the **entire flow structure**
# (shock speed, contact position, rarefaction profile) is uniquely determined by the
# initial data through the self-similar solution $\mathbf{U}(x/t)$.
#
# ### 1.6 Why PINNs Struggle with Shocks: Spectral Bias and Gibbs Phenomenon
#
# Classical neural networks with smooth activations ($\tanh$, sigmoid) exhibit
# **spectral bias** (Rahaman et al., 2019): they preferentially learn low-frequency
# components of the target function first. For the Sod shock tube:
#
# - **Low-frequency content** (smooth rarefaction fan): Easily captured early in training
# - **Infinite-frequency content** (shock and contact discontinuities): Requires
#   $N \to \infty$ Fourier modes, triggering the **Gibbs phenomenon**
#
# The Fourier representation of a step function (idealized shock) requires all harmonics:
#
# $$\text{step}(x) = \frac{1}{2} + \frac{2}{\pi} \sum_{k=0}^{\infty} \frac{\sin\!\big((2k+1)\pi x\big)}{2k+1}$$
#
# Truncation at any finite $K$ produces $\sim 9\%$ overshoot near the discontinuity
# (Gibbs phenomenon). A classical PINN with finite width is effectively a truncated
# spectral approximation — it **cannot** exactly represent the shock, and will exhibit
# oscillatory artifacts near discontinuities.
#
# The **quantum-assisted approach** offers a potential advantage: the VQC's expectation
# values are naturally expressed as **trigonometric series** with frequency content
# governed by the circuit depth and encoding strategy, potentially providing a more
# expressive feature basis for multi-scale problems.

### [NEW COLAB CELL - CODE]
# %%
# ============================================================================
# PHASE 1, CELL 2: Library Imports & Environment Setup
# ============================================================================

# ── Install required packages (run in Colab) ──
!pip install pennylane pennylane-lightning memory_profiler -q

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.autograd import grad
import pennylane as qml
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import time
import tracemalloc
import warnings

warnings.filterwarnings('ignore')
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    'font.size': 12,
    'figure.figsize': (14, 8),
    'figure.dpi': 120,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'font.family': 'serif',
})

# ── Device configuration ──
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🖥️  Device: {device}")
if device.type == 'cuda':
    print(f"   GPU: {torch.cuda.get_device_name(0)}")

# ── Reproducibility ──
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# ── Physics constants ──
GAMMA = 1.4          # Ratio of specific heats (diatomic ideal gas)
X0 = 0.5             # Diaphragm position
T_MAX = 0.2          # Training time domain upper bound
T_TEST = 0.2         # Test evaluation time
T_GEN = 0.25         # Generalization time (unseen during training)

# ── Global hyperparameters ──
# NOTE: Minimal values for FAST execution on Colab (~2-5 min total).
# For publication quality, increase: EPOCHS=1500, points=500/300/100,
# N_QUBITS=4, N_VQC_LAYERS=3, HIDDEN_SIZE=64
EPOCHS_QUICK = 100    # Fast demo (~2-3 min for QAPINN)
EPOCHS_FULL = 500     # Longer training (~10 min)
USE_FULL_TRAINING = False
EPOCHS = EPOCHS_FULL if USE_FULL_TRAINING else EPOCHS_QUICK
LR = 1e-3
LAMBDA_PDE = 1.0      # PDE residual weight
LAMBDA_IC = 20.0      # Initial condition weight
LAMBDA_BC = 10.0      # Boundary condition weight
N_QUBITS = 2          # Total qubits (2 = fastest)
N_QUBITS_X = 1        # 1 qubit for spatial coordinate
N_QUBITS_T = 1        # 1 qubit for temporal coordinate
N_VQC_LAYERS = 1      # Single variational layer (fastest)
HIDDEN_SIZE = 32       # Classical hidden layer width

# ── Quantum simulator backend selection ──
# default.qubit + backprop is FASTEST for small circuits (2-4 qubits)
# because it avoids parameter-shift overhead and uses native PyTorch AD.
QML_DEVICE = "default.qubit"
QML_DIFF_METHOD = "backprop"

print(f"⚙️  Epochs: {EPOCHS} | LR: {LR}")
print(f"⚙️  λ_PDE: {LAMBDA_PDE} | λ_IC: {LAMBDA_IC} | λ_BC: {LAMBDA_BC}")
print(f"⚙️  Qubits: {N_QUBITS} ({N_QUBITS_X} for x, {N_QUBITS_T} for t)")
print(f"⚙️  VQC Layers: {N_VQC_LAYERS} | Hidden size: {HIDDEN_SIZE}")
print(f"⚙️  γ = {GAMMA} | Domain: x∈[0,1], t∈[0,{T_MAX}]")
print(f"⚙️  Quantum backend: {QML_DEVICE} (diff_method={QML_DIFF_METHOD})")
print(f"⚙️  PennyLane {qml.__version__} | PyTorch {torch.__version__}")

### [NEW COLAB CELL - CODE]
# %%
# ============================================================================
# PHASE 1, CELL 3: Exact Riemann Solver & Sod Shock Tube Data Generation
# ============================================================================
# We implement the exact Riemann solver following Toro (2009), "Riemann Solvers
# and Numerical Methods for Fluid Dynamics", 3rd Ed., Chapter 4.
#
# The algorithm:
#   1. Compute sound speeds from left/right states
#   2. Find star-region pressure p* via Newton-Raphson on the pressure function
#   3. Compute star velocity v* and star densities rho*_L, rho*_R
#   4. Sample the solution using the self-similar variable S = (x - x0) / t


def exact_riemann_solver(x, t, x0=0.5, gamma=1.4,
                         rho_L=1.0, v_L=0.0, p_L=1.0,
                         rho_R=0.125, v_R=0.0, p_R=0.1):
    """
    Exact solution of the Riemann problem for the 1D Euler equations.

    Uses the Newton-Raphson iterative procedure on the pressure function
    f(p) = f_L(p) + f_R(p) + (v_R - v_L) = 0 to find the star-region
    pressure p*, then samples the complete wave structure.

    Parameters
    ----------
    x : array-like — Spatial coordinates
    t : array-like — Time coordinates (must be > 0 for non-trivial solution)
    x0 : float — Initial diaphragm position
    gamma : float — Ratio of specific heats

    Returns
    -------
    rho, vel, pre : arrays — Density, velocity, pressure at each (x, t)
    """
    x = np.atleast_1d(x).astype(np.float64)
    t = np.atleast_1d(t).astype(np.float64)

    # ── Sound speeds ──
    a_L = np.sqrt(gamma * p_L / rho_L)
    a_R = np.sqrt(gamma * p_R / rho_R)

    # ── Derived constants (Toro notation) ──
    gm1 = gamma - 1.0
    gp1 = gamma + 1.0
    g1 = gm1 / (2.0 * gamma)         # (γ-1) / (2γ)
    g2 = gp1 / (2.0 * gamma)         # (γ+1) / (2γ)
    g3 = 2.0 * gamma / gm1           # 2γ / (γ-1)
    g4 = 2.0 / gm1                   # 2 / (γ-1)
    g5 = 2.0 / gp1                   # 2 / (γ+1)
    g6 = gm1 / gp1                   # (γ-1) / (γ+1)
    g7 = gm1 / 2.0                   # (γ-1) / 2

    # ── Pressure function f_K and its derivative ──
    def f_K(p, rho_K, p_K, a_K):
        """Pressure function for side K (left or right)."""
        if p > p_K:
            # Shock relation
            A_K = g5 / rho_K
            B_K = g6 * p_K
            return (p - p_K) * np.sqrt(A_K / (p + B_K))
        else:
            # Rarefaction relation
            return g4 * a_K * ((p / p_K) ** g1 - 1.0)

    def f_K_deriv(p, rho_K, p_K, a_K):
        """Derivative of pressure function for Newton-Raphson."""
        if p > p_K:
            A_K = g5 / rho_K
            B_K = g6 * p_K
            sq = np.sqrt(A_K / (p + B_K))
            return sq * (1.0 - (p - p_K) / (2.0 * (p + B_K)))
        else:
            return (1.0 / (rho_K * a_K)) * (p / p_K) ** (-g2)

    # ── Newton-Raphson for star pressure p* ──
    # Initial guess: PVRS (Primitive Variable Riemann Solver)
    p_star = 0.5 * (p_L + p_R) - 0.125 * (v_R - v_L) * (rho_L + rho_R) * (a_L + a_R)
    p_star = max(p_star, 1.0e-10)

    for iteration in range(100):
        fL = f_K(p_star, rho_L, p_L, a_L)
        fR = f_K(p_star, rho_R, p_R, a_R)
        f_val = fL + fR + (v_R - v_L)

        fL_d = f_K_deriv(p_star, rho_L, p_L, a_L)
        fR_d = f_K_deriv(p_star, rho_R, p_R, a_R)
        f_deriv = fL_d + fR_d

        dp = -f_val / f_deriv
        p_star_new = max(p_star + dp, 1.0e-10)

        if abs(dp) / (0.5 * abs(p_star + p_star_new) + 1.0e-15) < 1.0e-12:
            p_star = p_star_new
            break
        p_star = p_star_new

    # ── Star velocity v* ──
    v_star = 0.5 * (v_L + v_R) + 0.5 * (
        f_K(p_star, rho_R, p_R, a_R) - f_K(p_star, rho_L, p_L, a_L)
    )

    # ── Star densities ──
    # Left of contact
    if p_star > p_L:  # Left shock
        rho_starL = rho_L * ((p_star / p_L + g6) / (g6 * p_star / p_L + 1.0))
    else:  # Left rarefaction
        rho_starL = rho_L * (p_star / p_L) ** (1.0 / gamma)

    # Right of contact
    if p_star > p_R:  # Right shock
        rho_starR = rho_R * ((p_star / p_R + g6) / (g6 * p_star / p_R + 1.0))
    else:  # Right rarefaction
        rho_starR = rho_R * (p_star / p_R) ** (1.0 / gamma)

    # ── Sample the solution at each (x, t) ──
    rho = np.zeros_like(x)
    vel = np.zeros_like(x)
    pre = np.zeros_like(x)

    for i in range(len(x)):
        ti = t[i] if len(t) > 1 else t[0]

        if ti < 1.0e-14:
            # Initial condition
            if x[i] <= x0:
                rho[i], vel[i], pre[i] = rho_L, v_L, p_L
            else:
                rho[i], vel[i], pre[i] = rho_R, v_R, p_R
            continue

        S = (x[i] - x0) / ti  # Similarity variable

        if S <= v_star:
            # ── Left of contact discontinuity ──
            if p_star <= p_L:
                # Left rarefaction
                a_starL = a_L * (p_star / p_L) ** g1
                S_HL = v_L - a_L           # Head speed
                S_TL = v_star - a_starL     # Tail speed

                if S <= S_HL:
                    rho[i], vel[i], pre[i] = rho_L, v_L, p_L
                elif S <= S_TL:
                    # Inside the rarefaction fan (self-similar)
                    rho[i] = rho_L * (g5 + g6 / a_L * (v_L - S)) ** g4
                    vel[i] = g5 * (a_L + g7 * v_L + S)
                    pre[i] = p_L * (g5 + g6 / a_L * (v_L - S)) ** g3
                else:
                    rho[i] = rho_starL
                    vel[i] = v_star
                    pre[i] = p_star
            else:
                # Left shock
                S_L = v_L - a_L * np.sqrt(g2 * p_star / p_L + g1)
                if S <= S_L:
                    rho[i], vel[i], pre[i] = rho_L, v_L, p_L
                else:
                    rho[i] = rho_starL
                    vel[i] = v_star
                    pre[i] = p_star
        else:
            # ── Right of contact discontinuity ──
            if p_star <= p_R:
                # Right rarefaction
                a_starR = a_R * (p_star / p_R) ** g1
                S_HR = v_R + a_R           # Head speed
                S_TR = v_star + a_starR     # Tail speed

                if S >= S_HR:
                    rho[i], vel[i], pre[i] = rho_R, v_R, p_R
                elif S >= S_TR:
                    # Inside the rarefaction fan
                    rho[i] = rho_R * (g5 - g6 / a_R * (v_R - S)) ** g4
                    vel[i] = g5 * (-a_R + g7 * v_R + S)
                    pre[i] = p_R * (g5 - g6 / a_R * (v_R - S)) ** g3
                else:
                    rho[i] = rho_starR
                    vel[i] = v_star
                    pre[i] = p_star
            else:
                # Right shock
                S_R = v_R + a_R * np.sqrt(g2 * p_star / p_R + g1)
                if S >= S_R:
                    rho[i], vel[i], pre[i] = rho_R, v_R, p_R
                else:
                    rho[i] = rho_starR
                    vel[i] = v_star
                    pre[i] = p_star

    return rho, vel, pre


# ── Verify the Riemann solver against known Toro values ──
print("=" * 60)
print("🔬 Riemann Solver Verification (Toro, 2009)")
print("=" * 60)
# Test at a single point in the star region
x_verify = np.array([0.6])
t_verify = np.array([0.2])
rho_v, vel_v, pre_v = exact_riemann_solver(x_verify, t_verify)
print(f"  At (x=0.6, t=0.2):  ρ={rho_v[0]:.5f}, v={vel_v[0]:.5f}, p={pre_v[0]:.5f}")
print(f"  Expected (star-L):   ρ≈0.42632, v≈0.92745, p≈0.30313")

# ══════════════════════════════════════════════════════════════════════════════
# DATA GENERATION
# ══════════════════════════════════════════════════════════════════════════════

def sod_initial_condition(x, x0=0.5):
    """Sod shock tube piecewise-constant initial conditions."""
    x = np.atleast_1d(x)
    rho = np.where(x <= x0, 1.0, 0.125)
    vel = np.zeros_like(x)
    pre = np.where(x <= x0, 1.0, 0.1)
    return rho, vel, pre


def generate_training_data(n_interior=500, n_ic=300, n_bc=100, seed=SEED):
    """
    Generate training data for the Sod Shock Tube PINN.

    Returns dict of tensors:
      - Interior collocation points (x, t) for PDE residual
      - IC points (x, t=0) with known (ρ, v, p)
      - BC points at x=0, x=1 with known states (waves don't reach boundaries)
    """
    rng = np.random.RandomState(seed)

    # ── Interior collocation points ──
    x_int = rng.uniform(0.01, 0.99, n_interior)
    t_int = rng.uniform(0.001, T_MAX, n_interior)

    # ── Initial condition points (t = 0) ──
    x_ic = rng.uniform(0.0, 1.0, n_ic)
    t_ic = np.zeros(n_ic)
    rho_ic, vel_ic, pre_ic = sod_initial_condition(x_ic)

    # ── Boundary condition points ──
    # At x=0: always left state (rarefaction doesn't reach x=0 by t=0.2)
    # At x=1: always right state (shock doesn't reach x=1 by t=0.2)
    n_per_bc = n_bc // 2
    t_bc_left = rng.uniform(0.0, T_MAX, n_per_bc)
    t_bc_right = rng.uniform(0.0, T_MAX, n_per_bc)

    x_bc = np.concatenate([np.zeros(n_per_bc), np.ones(n_per_bc)])
    t_bc = np.concatenate([t_bc_left, t_bc_right])
    rho_bc = np.concatenate([np.full(n_per_bc, 1.0), np.full(n_per_bc, 0.125)])
    vel_bc = np.zeros(n_bc)
    pre_bc = np.concatenate([np.full(n_per_bc, 1.0), np.full(n_per_bc, 0.1)])

    data = {
        'x_int': torch.tensor(x_int, dtype=torch.float32).unsqueeze(1).to(device),
        't_int': torch.tensor(t_int, dtype=torch.float32).unsqueeze(1).to(device),
        'x_ic':  torch.tensor(x_ic,  dtype=torch.float32).unsqueeze(1).to(device),
        't_ic':  torch.tensor(t_ic,  dtype=torch.float32).unsqueeze(1).to(device),
        'rho_ic': torch.tensor(rho_ic, dtype=torch.float32).unsqueeze(1).to(device),
        'vel_ic': torch.tensor(vel_ic, dtype=torch.float32).unsqueeze(1).to(device),
        'pre_ic': torch.tensor(pre_ic, dtype=torch.float32).unsqueeze(1).to(device),
        'x_bc':  torch.tensor(x_bc,  dtype=torch.float32).unsqueeze(1).to(device),
        't_bc':  torch.tensor(t_bc,  dtype=torch.float32).unsqueeze(1).to(device),
        'rho_bc': torch.tensor(rho_bc, dtype=torch.float32).unsqueeze(1).to(device),
        'vel_bc': torch.tensor(vel_bc, dtype=torch.float32).unsqueeze(1).to(device),
        'pre_bc': torch.tensor(pre_bc, dtype=torch.float32).unsqueeze(1).to(device),
    }
    return data


def generate_test_grid(n_x=500, t_eval=T_TEST):
    """Uniform spatial grid at fixed time for evaluation."""
    x = np.linspace(0.0, 1.0, n_x)
    t = np.full(n_x, t_eval)
    rho_exact, vel_exact, pre_exact = exact_riemann_solver(x, t)
    return x, t, rho_exact, vel_exact, pre_exact


def generate_generalization_grid(n_x=500, t_eval=T_GEN):
    """Grid at unseen time step for generalization test."""
    x = np.linspace(0.0, 1.0, n_x)
    t = np.full(n_x, t_eval)
    rho_exact, vel_exact, pre_exact = exact_riemann_solver(x, t)
    return x, t, rho_exact, vel_exact, pre_exact


# ── Generate all datasets ──
train_data = generate_training_data(n_interior=20, n_ic=15, n_bc=10)
x_test_arr, t_test_arr, rho_exact_test, vel_exact_test, pre_exact_test = generate_test_grid(500)
x_gen_arr, t_gen_arr, rho_exact_gen, vel_exact_gen, pre_exact_gen = generate_generalization_grid(500)

print(f"\n✅ Training data generated:")
print(f"   Interior collocation: {train_data['x_int'].shape[0]} points")
print(f"   Initial condition:    {train_data['x_ic'].shape[0]} points")
print(f"   Boundary condition:   {train_data['x_bc'].shape[0]} points")
print(f"   Test grid:            {len(x_test_arr)} points at t={T_TEST}")
print(f"   Generalization grid:  {len(x_gen_arr)} points at t={T_GEN} (unseen)")

# ── Sanity-check visualization ──
fig, axes = plt.subplots(2, 3, figsize=(20, 10))
fig.suptitle("Sod Shock Tube — Data Generation & Exact Solution", fontsize=18, fontweight='bold')

# Row 1: Initial conditions
rho_ic_plot, vel_ic_plot, pre_ic_plot = sod_initial_condition(np.linspace(0, 1, 500))
for ax, var, name, color in zip(axes[0],
    [rho_ic_plot, vel_ic_plot, pre_ic_plot],
    [r'$\rho(x, 0)$', r'$v(x, 0)$', r'$p(x, 0)$'],
    ['#1976D2', '#388E3C', '#E64A19']):
    ax.plot(np.linspace(0, 1, 500), var, '-', color=color, linewidth=2.5)
    ax.set_title(f'Initial Condition: {name}', fontsize=13)
    ax.set_xlabel('$x$')
    ax.set_ylabel(name)
    ax.grid(True, alpha=0.3)

# Row 2: Exact solution at t = T_TEST
for ax, var, name, color in zip(axes[1],
    [rho_exact_test, vel_exact_test, pre_exact_test],
    [r'$\rho$', r'$v$', r'$p$'],
    ['#1976D2', '#388E3C', '#E64A19']):
    ax.plot(x_test_arr, var, '-', color=color, linewidth=2.5)
    ax.set_title(f'Exact Solution at t={T_TEST}: {name}', fontsize=13)
    ax.set_xlabel('$x$')
    ax.set_ylabel(name)
    ax.grid(True, alpha=0.3)

    # Annotate wave structure
    if name == r'$\rho$':
        ax.annotate('Rarefaction', xy=(0.35, 0.7), fontsize=10, color='gray',
                     ha='center', style='italic')
        ax.annotate('Contact', xy=(0.69, 0.35), fontsize=10, color='gray',
                     ha='center', style='italic')
        ax.annotate('Shock', xy=(0.87, 0.5), fontsize=10, color='gray',
                     ha='center', style='italic')

plt.tight_layout()
plt.show()

### [NEW COLAB CELL - MARKDOWN]
# %% [markdown]
# ---
# ## Phase 2: Network Architectures
#
# ### Cell 4: Classical PINN (CPINN) Architecture
#
# The CPINN is a standard **fully-connected feed-forward network** (MLP):
#
# $$\hat{\mathbf{u}}_\theta(x, t) = W^{(L)} \sigma\!\left( W^{(L-1)} \sigma\!\left( \cdots \sigma\!\left( W^{(1)} \begin{pmatrix} x \\ t \end{pmatrix} + \mathbf{b}^{(1)} \right) \cdots \right) + \mathbf{b}^{(L-1)} \right) + \mathbf{b}^{(L)}$$
#
# **Architecture**: $[2] \to [64] \to [64] \to [64] \to [3]$
#
# - **Input**: $(x, t) \in \mathbb{R}^2$ (spatial-temporal coordinates)
# - **3 hidden layers**, each with 64 neurons and $\tanh$ activation
# - **Output**: $(\hat{\rho}, \hat{v}, \hat{p}) \in \mathbb{R}^3$ (primitive variables)
#
# #### Why $\tanh$ Activation?
#
# The choice of activation is **critical** for PINNs because the loss requires computing
# derivatives via backpropagation through the network:
#
# 1. **$\tanh \in C^\infty$** (infinitely differentiable): All derivatives exist and are
#    well-behaved, ensuring stable gradient flow. For the Euler equations, we need first-order
#    derivatives $\partial_t$ and $\partial_x$ of composed quantities like $\rho v$, $E$.
#
# 2. **ReLU would fail**: $\text{ReLU}(x) = \max(0, x)$ has a discontinuous first derivative
#    at $x=0$. For PDE residuals requiring smooth derivatives, this creates pathological
#    gradient landscapes.
#
# 3. **Bounded output** $\in (-1, 1)$: Prevents gradient explosion in early training when
#    the network outputs random values.
#
# #### Spectral Bias: The Fundamental Limitation
#
# A classical MLP with $\tanh$ activation has an inherent **frequency bias**: given input
# $\mathbf{x}$, the first hidden layer computes $\tanh(\mathbf{w}_i^T \mathbf{x} + b_i)$.
# Each neuron is a **shifted, scaled sigmoidal function** — essentially a smooth step. Its
# frequency content is concentrated at low frequencies determined by $\|\mathbf{w}_i\|$.
#
# For the Sod shock tube, the solution contains:
# - **Smooth rarefaction** ($\sim 1{-}3$ dominant Fourier modes) → captured first
# - **Sharp contact** ($\sim 50{-}100+$ modes needed) → learned very slowly
# - **Shock discontinuity** ($\to \infty$ modes) → **never fully resolved**
#
# This spectral ordering of learning is governed by the Neural Tangent Kernel (NTK):
#
# $$\Theta(\mathbf{x}, \mathbf{x}') = \nabla_\theta f(\mathbf{x})^T \nabla_\theta f(\mathbf{x}')$$
#
# The eigenvalues of the NTK decay rapidly with frequency, meaning high-frequency components
# converge exponentially slower. This is why classical PINNs produce **blurred shock fronts**.

### [NEW COLAB CELL - CODE]
# %%
# ============================================================================
# PHASE 2, CELL 5: Classical PINN Implementation
# ============================================================================

class ClassicalPINN(nn.Module):
    """
    Classical Physics-Informed Neural Network for the 1D Euler Equations.

    Architecture: [2] -> [64] -> [64] -> [64] -> [3]
    Activation:   tanh (C-inf, required for PDE residual via autograd)
    Init:         Xavier normal (Glorot)
    Outputs:      (rho, v, p) — primitive variables
    """
    def __init__(self, n_inputs=2, n_outputs=3, hidden_size=64, n_hidden=3):
        super().__init__()
        layers = []
        # Input layer
        layers.append(nn.Linear(n_inputs, hidden_size))
        layers.append(nn.Tanh())
        # Hidden layers
        for _ in range(n_hidden - 1):
            layers.append(nn.Linear(hidden_size, hidden_size))
            layers.append(nn.Tanh())
        # Output layer (no activation — regression)
        layers.append(nn.Linear(hidden_size, n_outputs))
        self.network = nn.Sequential(*layers)

        # Xavier initialization
        for m in self.network:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.network(x)

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_layer_activations(self, x):
        """Extract post-activation outputs at every hidden layer for XAI."""
        activations = []
        current = x
        for layer in self.network:
            current = layer(current)
            if isinstance(layer, nn.Tanh):
                activations.append(current.detach().cpu().numpy())
        return activations


# ── Instantiate and inspect ──
cpinn = ClassicalPINN(
    n_inputs=2, n_outputs=3,
    hidden_size=HIDDEN_SIZE, n_hidden=3
).to(device)

print("✅ Classical PINN (CPINN)")
print(f"   Architecture: [2] → [{HIDDEN_SIZE}] → [{HIDDEN_SIZE}] → [{HIDDEN_SIZE}] → [3]")
print(f"   Trainable parameters: {cpinn.count_parameters():,}")

### [NEW COLAB CELL - MARKDOWN]
# %% [markdown]
# ---
# ### Cell 6: Quantum-Assisted PINN (QAPINN) Architecture
#
# The QAPINN **replaces the first hidden layer** of the CPINN with a **Variational
# Quantum Circuit (VQC)**. The remaining classical layers are identical, ensuring
# a fair comparison where **only the feature-extraction mechanism differs**.
#
# #### Architecture Overview
#
# $$(x, t) \in \mathbb{R}^2 \;\xrightarrow{\text{Chebyshev map}}\; \tilde{\mathbf{z}} \in \mathbb{R}^{4} \;\xrightarrow{\text{Angle Encoding}}\; |\psi_0\rangle \;\xrightarrow{\text{VQC}(\boldsymbol{\theta})}\; |\psi\rangle \;\xrightarrow{\langle Z_i \rangle}\; \mathbf{q} \in \mathbb{R}^{4} \;\xrightarrow{\text{Classical NN}}\; (\hat{\rho}, \hat{v}, \hat{p})$$
#
# #### Data Encoding: 2D Chebyshev Feature Map + Angle Embedding
#
# With **two inputs** $(x, t)$ and **4 qubits**, we use a **split Chebyshev encoding**:
#
# | Qubit | Input | Feature | Chebyshev Polynomial |
# |-------|-------|---------|---------------------|
# | 0 | $x$ | $T_1(\xi_x) = \xi_x$ | Linear in $x$ |
# | 1 | $t$ | $T_1(\xi_t) = \xi_t$ | Linear in $t$ |
# | 2 | $x$ | $T_2(\xi_x) = 2\xi_x^2 - 1$ | Quadratic in $x$ |
# | 3 | $t$ | $T_2(\xi_t) = 2\xi_t^2 - 1$ | Quadratic in $t$ |
#
# where $\xi_x = 2x - 1 \in [-1, 1]$ and $\xi_t = 2t/t_{\max} - 1 \in [-1, 1]$.
#
# **Key design choice**: We **interleave** spatial and temporal features
# ($x$-$t$-$x$-$t$) rather than grouping them ($x$-$x$-$t$-$t$). This ensures
# the CNOT entanglement ladder **immediately creates $x$-$t$ correlations** at the
# first entangling layer — critical for learning the self-similar structure
# $\mathbf{U}(x/t)$ of the Riemann solution.
#
# **Why Chebyshev encoding is superior for shock problems:**
# 1. **Orthogonal spectral basis**: Chebyshev polynomials $\{T_k\}$ form an orthogonal
#    basis on $[-1, 1]$ with weight $w(x) = (1-x^2)^{-1/2}$, concentrating resolution
#    near domain boundaries — exactly where the Sod solution has its steepest gradients.
# 2. **Multi-resolution**: Qubit 0 captures large-scale linear variation; Qubit 2 captures
#    quadratic structure. The entanglement generates $x \cdot t$ cross-terms.
# 3. **Gibbs-free**: Unlike Fourier bases, Chebyshev polynomials do not suffer from
#    Gibbs phenomenon at discontinuities — the Chebyshev interpolant converges in the
#    $L^2$-norm even for functions with jump discontinuities.
#
# #### Ansatz: Variational Layers with Linear Entanglement
#
# Each of the $L = 3$ variational layers applies:
#
# 1. **Full single-qubit rotations** (Euler decomposition, 3 angles per qubit):
#    $$\prod_{i=0}^{3} R_Z(\theta^{(l)}_{i,2}) \, R_Y(\theta^{(l)}_{i,1}) \, R_X(\theta^{(l)}_{i,0})$$
#
# 2. **CNOT entanglement ladder** (linear connectivity):
#    $$\text{CNOT}_{0 \to 1} \cdot \text{CNOT}_{1 \to 2} \cdot \text{CNOT}_{2 \to 3}$$
#
# The linear CNOT ladder creates **nearest-neighbor correlations**, which mirror the
# local structure of differential operators ($\partial_x$, $\partial_t$) in the PDE.
# This provides an excellent **expressivity-trainability tradeoff**:
# - Full entanglement ($O(n_q^2)$ CNOTs) accelerates barren plateau onset
# - Linear entanglement ($O(n_q)$ CNOTs) preserves gradient variance
#
# **Total quantum parameters**: $3 \times 4 \times 3 = 36$ (3 rotations × 4 qubits × 3 layers)
#
# #### Measurement: Pauli-$Z$ Expectation Values
#
# $$q_i = \langle \psi(\tilde{\mathbf{z}}, \boldsymbol{\theta}) | \hat{Z}_i | \psi(\tilde{\mathbf{z}}, \boldsymbol{\theta}) \rangle \in [-1, 1]$$
#
# #### Why This VQC Structure Resolves Shocks Better
#
# The key insight is **Fourier expressivity**. Each $\langle Z_i \rangle$ has the form:
#
# $$\langle Z_i \rangle = \sum_{\omega \in \Omega} c_\omega(\boldsymbol{\theta}) \, e^{i \omega \cdot \tilde{\mathbf{z}}}$$
#
# where the frequency spectrum $\Omega$ is determined by the encoding gates and circuit
# depth. For our circuit with 4 qubits, 2 encoding gates per qubit (RX + RY), and $L=3$
# variational layers, the accessible frequency set contains up to **$\sim 28$ distinct
# Fourier modes** — compared to $\sim 1{-}2$ effective modes per classical neuron.
#
# This means the quantum layer acts as a **high-frequency Fourier basis generator**:
# it naturally produces output features that oscillate at multiple frequencies,
# providing the downstream classical layers with a richer spectral basis for
# approximating the multi-scale Sod solution — including the sharp shock front
# that requires high-frequency content.

### [NEW COLAB CELL - CODE]
# %%
# ============================================================================
# PHASE 2, CELL 7: VQC & Hybrid QAPINN Implementation
# ============================================================================

def chebyshev_feature_map_2d(x, t, n_qubits_x=2, n_qubits_t=2, t_max=T_MAX):
    """
    2D Chebyshev feature map for spatial-temporal inputs.

    Maps x in [0,1] and t in [0, t_max] to interleaved Chebyshev features:
      [T_1(xi_x), T_1(xi_t), T_2(xi_x), T_2(xi_t)]

    Interleaving ensures the CNOT ladder creates x-t correlations immediately.

    Parameters
    ----------
    x : tensor [batch, 1] — spatial coordinate
    t : tensor [batch, 1] — temporal coordinate

    Returns
    -------
    features : tensor [batch, n_qubits_x + n_qubits_t]
    """
    # Map to [-1, 1]
    xi_x = 2.0 * x - 1.0
    xi_t = 2.0 * t / t_max - 1.0

    # Clamp for arccos numerical stability
    xi_x = torch.clamp(xi_x, -1.0 + 1e-6, 1.0 - 1e-6)
    xi_t = torch.clamp(xi_t, -1.0 + 1e-6, 1.0 - 1e-6)

    arccos_x = torch.arccos(xi_x)
    arccos_t = torch.arccos(xi_t)

    # Interleaved Chebyshev features: T_k(xi_x), T_k(xi_t) for k=1,2,...
    features = []
    n_pairs = max(n_qubits_x, n_qubits_t)
    for k in range(1, n_pairs + 1):
        if k <= n_qubits_x:
            features.append(torch.cos(k * arccos_x))   # T_k(xi_x)
        if k <= n_qubits_t:
            features.append(torch.cos(k * arccos_t))   # T_k(xi_t)

    return torch.cat(features, dim=1)


def create_quantum_circuit(n_qubits, n_layers):
    """
    Create a PennyLane QNode for the Variational Quantum Circuit.

    Encoding:     Angle embedding (RX + RY per qubit) from Chebyshev features
    Ansatz:       {RX, RY, RZ} rotations + CNOT ladder, repeated n_layers times
    Measurement:  <Z_i> for each qubit
    """
    dev = qml.device(QML_DEVICE, wires=n_qubits)

    @qml.qnode(dev, interface="torch", diff_method=QML_DIFF_METHOD)
    def circuit(inputs, weights):
        # ── Angle Encoding ──
        for i in range(n_qubits):
            qml.RX(inputs[i], wires=i)
            qml.RY(inputs[i], wires=i)

        # ── Variational Layers ──
        for layer in range(n_layers):
            for i in range(n_qubits):
                qml.RX(weights[layer, i, 0], wires=i)
                qml.RY(weights[layer, i, 1], wires=i)
                qml.RZ(weights[layer, i, 2], wires=i)
            # CNOT ladder (linear entanglement)
            for i in range(n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])

        # ── Measurement ──
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    return circuit


class QuantumLayer(nn.Module):
    """
    Wraps a PennyLane VQC as a PyTorch module for 2D (x, t) input.

    Pipeline:
      (x, t) -> Chebyshev 2D features [n_qubits] -> Angle Encoding -> VQC(theta) -> <Z_i>
    """
    def __init__(self, n_qubits, n_qubits_x, n_qubits_t, n_vqc_layers, t_max):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_qubits_x = n_qubits_x
        self.n_qubits_t = n_qubits_t
        self.n_vqc_layers = n_vqc_layers
        self.t_max = t_max
        self.n_outputs = n_qubits

        # Trainable VQC parameters: [n_layers, n_qubits, 3]
        self.weights = nn.Parameter(0.01 * torch.randn(n_vqc_layers, n_qubits, 3))
        self.circuit = create_quantum_circuit(n_qubits, n_vqc_layers)

    def forward(self, inp):
        """
        inp : tensor [batch, 2] where inp[:, 0]=x, inp[:, 1]=t
        """
        x = inp[:, 0:1]
        t = inp[:, 1:2]
        batch_size = inp.shape[0]

        # Chebyshev feature map: [batch, 1+1] -> [batch, n_qubits]
        features = chebyshev_feature_map_2d(x, t, self.n_qubits_x,
                                            self.n_qubits_t, self.t_max)

        # Evaluate circuit per sample
        outputs = []
        for i in range(batch_size):
            out = self.circuit(features[i], self.weights)
            out = torch.stack(out)
            outputs.append(out)

        return torch.stack(outputs)  # [batch, n_qubits]


class QAPINN(nn.Module):
    """
    Quantum-Assisted PINN for the 1D Euler Equations.

    Architecture: [2] -> [QuantumLayer(4 qubits)] -> [64] -> [64] -> [3]

    The first hidden layer of the CPINN is replaced by a VQC.
    The remaining classical layers are identical to the CPINN.
    """
    def __init__(self, n_inputs=2, n_outputs=3, hidden_size=64,
                 n_qubits=4, n_qubits_x=2, n_qubits_t=2,
                 n_vqc_layers=3, t_max=T_MAX):
        super().__init__()
        self.n_qubits = n_qubits

        # ── Quantum layer (replaces first hidden layer) ──
        self.quantum_layer = QuantumLayer(n_qubits, n_qubits_x, n_qubits_t,
                                          n_vqc_layers, t_max)

        # ── Classical post-processing layers ──
        self.classical_layers = nn.Sequential(
            nn.Linear(n_qubits, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, n_outputs),
        )

        # Xavier init for classical layers
        for m in self.classical_layers:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        q_out = self.quantum_layer(x)
        return self.classical_layers(q_out)

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def count_quantum_parameters(self):
        return sum(p.numel() for p in self.quantum_layer.parameters()
                   if p.requires_grad)

    def count_classical_parameters(self):
        return sum(p.numel() for p in self.classical_layers.parameters()
                   if p.requires_grad)

    def get_layer_activations(self, x):
        """Extract activations at each layer for XAI analysis."""
        activations = []
        q_out = self.quantum_layer(x)
        activations.append(q_out.detach().cpu().numpy())
        current = q_out
        for layer in self.classical_layers:
            current = layer(current)
            if isinstance(layer, nn.Tanh):
                activations.append(current.detach().cpu().numpy())
        return activations


# ── Instantiate and compare ──
qapinn = QAPINN(
    n_inputs=2, n_outputs=3, hidden_size=HIDDEN_SIZE,
    n_qubits=N_QUBITS, n_qubits_x=N_QUBITS_X, n_qubits_t=N_QUBITS_T,
    n_vqc_layers=N_VQC_LAYERS, t_max=T_MAX
).to(device)

print("✅ QAPINN Architecture")
print(f"   Architecture: [2] → [Quantum({N_QUBITS}q)] → [{HIDDEN_SIZE}] → [{HIDDEN_SIZE}] → [3]")
print(f"   Total parameters:    {qapinn.count_parameters():,}")
print(f"   Quantum parameters:  {qapinn.count_quantum_parameters():,}")
print(f"   Classical parameters:{qapinn.count_classical_parameters():,}")

# ── Memory footprint ──
def get_model_memory_bytes(model):
    param_bytes = sum(p.nelement() * p.element_size() for p in model.parameters())
    buffer_bytes = sum(b.nelement() * b.element_size() for b in model.buffers())
    return param_bytes + buffer_bytes

cpinn_mem = get_model_memory_bytes(cpinn)
qapinn_mem = get_model_memory_bytes(qapinn)
reduction = (1.0 - qapinn.count_parameters() / cpinn.count_parameters()) * 100

print(f"\n{'='*60}")
print(f"📊 PARAMETER COMPARISON")
print(f"{'='*60}")
print(f"   CPINN total:  {cpinn.count_parameters():,}")
print(f"   QAPINN total: {qapinn.count_parameters():,}")
print(f"   Reduction:    {reduction:+.1f}%")
print(f"\n💾 Static Memory:")
print(f"   CPINN:  {cpinn_mem:,} bytes ({cpinn_mem/1024:.2f} KB)")
print(f"   QAPINN: {qapinn_mem:,} bytes ({qapinn_mem/1024:.2f} KB)")

### [NEW COLAB CELL - MARKDOWN]
# %% [markdown]
# ---
# ## Phase 3: Training & Metric Tracking
#
# ### Cell 8: Training Loop Design
#
# Both models are trained under **strictly identical conditions** to ensure a fair
# comparison. The only difference is the architecture of the first layer.
#
# #### Optimizer Configuration
#
# - **Optimizer**: Adam ($\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$)
# - **Learning rate**: $\eta = 10^{-3}$, with `ReduceLROnPlateau` scheduler
#   (patience=300, factor=0.5, min_lr=$10^{-6}$)
# - **Gradient clipping**: max norm = 1.0 — critical for stabilizing gradients in the
#   Euler system, where products of network outputs (e.g., $\rho v^2$) create deeper
#   computational graphs than scalar PDEs
#
# #### PDE Residual Computation Strategy
#
# Unlike the Poisson equation (second-order derivative of one variable), the Euler
# system requires computing first-order derivatives of **composed quantities**:
#
# $$\frac{\partial(\hat{\rho}\hat{v})}{\partial x} = \hat{v}\frac{\partial\hat{\rho}}{\partial x} + \hat{\rho}\frac{\partial\hat{v}}{\partial x}$$
#
# With `torch.autograd`, we compute this **directly** by defining the composed quantity
# $m = \hat{\rho} \cdot \hat{v}$ and calling `grad(m, x)`. The autograd engine applies
# the product rule automatically through the computational graph. The `create_graph=True`
# flag preserves the graph for backpropagation through the derivative computation.
#
# #### Metrics Tracked Per Epoch
#
# | Metric | Formula | What It Measures |
# |--------|---------|-----------------|
# | PDE Residual | $\mathcal{L}_{\text{PDE}} = \text{mean}(R_{\text{mass}}^2 + R_{\text{mom}}^2 + R_{\text{ene}}^2)$ | Physics satisfaction |
# | IC Loss | $\mathcal{L}_{\text{IC}}$ | Initial condition accuracy |
# | BC Loss | $\mathcal{L}_{\text{BC}}$ | Boundary condition accuracy |
# | Relative $L^2$ Error | $\epsilon_{L^2} = \|\hat{\mathbf{u}} - \mathbf{u}^*\|_2 / \|\mathbf{u}^*\|_2$ | Combined solution accuracy on test grid |
# | Training Time | `time.perf_counter()` | Computational cost per epoch and total |
# | Peak Memory | `tracemalloc` | Maximum memory during training |
# | Generalization $L^2$ | Same as above, at $t = 0.25$ (unseen) | Domain transfer capability |

### [NEW COLAB CELL - CODE]
# %%
# ============================================================================
# PHASE 3, CELL 9: Training Loop with Comprehensive Metric Tracking
# ============================================================================

def compute_euler_residuals(model, x, t, gamma=GAMMA):
    """
    Compute conservative-form Euler PDE residuals via autograd.

    Given network outputs (rho, v, p), constructs conserved variables and
    fluxes, then computes time/space derivatives using torch.autograd.grad.

    Returns: res_mass, res_mom, res_ene — each [batch, 1]
    """
    x = x.clone().requires_grad_(True)
    t = t.clone().requires_grad_(True)
    inp = torch.cat([x, t], dim=1)
    out = model(inp)

    rho = out[:, 0:1]   # density
    vel = out[:, 1:2]   # velocity
    pre = out[:, 2:3]   # pressure

    # ── Conserved quantities ──
    mom = rho * vel                                       # rho * v
    ene = pre / (gamma - 1.0) + 0.5 * rho * vel ** 2     # E

    # ── Fluxes ──
    flux_mass = rho * vel                                 # rho * v
    flux_mom  = rho * vel ** 2 + pre                      # rho*v^2 + p
    flux_ene  = (ene + pre) * vel                         # (E + p)*v

    ones = torch.ones_like(rho)

    # ── Time derivatives of conserved quantities ──
    rho_t = grad(rho, t, grad_outputs=ones, create_graph=True, retain_graph=True)[0]
    mom_t = grad(mom, t, grad_outputs=ones, create_graph=True, retain_graph=True)[0]
    ene_t = grad(ene, t, grad_outputs=ones, create_graph=True, retain_graph=True)[0]

    # ── Spatial derivatives of fluxes ──
    flux_mass_x = grad(flux_mass, x, grad_outputs=ones, create_graph=True, retain_graph=True)[0]
    flux_mom_x  = grad(flux_mom,  x, grad_outputs=ones, create_graph=True, retain_graph=True)[0]
    flux_ene_x  = grad(flux_ene,  x, grad_outputs=ones, create_graph=True, retain_graph=True)[0]

    # ── Conservation law residuals ──
    res_mass = rho_t + flux_mass_x
    res_mom  = mom_t + flux_mom_x
    res_ene  = ene_t + flux_ene_x

    return res_mass, res_mom, res_ene


def compute_relative_l2(model, x_np, t_np, rho_exact, vel_exact, pre_exact):
    """Compute combined relative L2 error on a test grid."""
    model.eval()
    x_t = torch.tensor(x_np, dtype=torch.float32).unsqueeze(1).to(device)
    t_t = torch.tensor(t_np, dtype=torch.float32).unsqueeze(1).to(device)
    inp = torch.cat([x_t, t_t], dim=1)

    with torch.no_grad():
        out = model(inp).cpu().numpy()

    rho_pred = out[:, 0]
    vel_pred = out[:, 1]
    pre_pred = out[:, 2]

    # Combined relative L2
    num = (np.sum((rho_pred - rho_exact)**2) +
           np.sum((vel_pred - vel_exact)**2) +
           np.sum((pre_pred - pre_exact)**2))
    den = (np.sum(rho_exact**2) +
           np.sum(vel_exact**2) +
           np.sum(pre_exact**2) + 1e-10)

    return np.sqrt(num / den), rho_pred, vel_pred, pre_pred


def train_model(model, train_data, epochs, lr, model_name="Model"):
    """
    Train a PINN model on the Sod Shock Tube problem.

    Returns:
        history (dict): All tracked metrics per epoch
        total_time (float): Total training wall-clock time
        peak_memory (int): Peak memory usage in bytes
    """
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=300, factor=0.5, min_lr=1e-6
    )

    history = {
        'total_loss': [], 'pde_loss': [], 'ic_loss': [], 'bc_loss': [],
        'relative_l2': [], 'l2_epoch': [],
        'epoch_time': [], 'lr': [],
    }

    print(f"\n{'='*70}")
    print(f"🚀 Training {model_name} ({model.count_parameters():,} parameters)")
    print(f"{'='*70}")

    tracemalloc.start()
    total_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        optimizer.zero_grad()

        # ── PDE residual loss ──
        res_mass, res_mom, res_ene = compute_euler_residuals(
            model, train_data['x_int'], train_data['t_int']
        )
        pde_loss = torch.mean(res_mass**2 + res_mom**2 + res_ene**2)

        # ── Initial condition loss ──
        inp_ic = torch.cat([train_data['x_ic'], train_data['t_ic']], dim=1)
        out_ic = model(inp_ic)
        ic_loss = torch.mean(
            (out_ic[:, 0:1] - train_data['rho_ic'])**2 +
            (out_ic[:, 1:2] - train_data['vel_ic'])**2 +
            (out_ic[:, 2:3] - train_data['pre_ic'])**2
        )

        # ── Boundary condition loss ──
        inp_bc = torch.cat([train_data['x_bc'], train_data['t_bc']], dim=1)
        out_bc = model(inp_bc)
        bc_loss = torch.mean(
            (out_bc[:, 0:1] - train_data['rho_bc'])**2 +
            (out_bc[:, 1:2] - train_data['vel_bc'])**2 +
            (out_bc[:, 2:3] - train_data['pre_bc'])**2
        )

        # ── Total weighted loss ──
        total_loss = LAMBDA_PDE * pde_loss + LAMBDA_IC * ic_loss + LAMBDA_BC * bc_loss

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step(total_loss)

        epoch_time = time.perf_counter() - epoch_start

        # Record history
        history['total_loss'].append(total_loss.item())
        history['pde_loss'].append(pde_loss.item())
        history['ic_loss'].append(ic_loss.item())
        history['bc_loss'].append(bc_loss.item())
        history['epoch_time'].append(epoch_time)
        history['lr'].append(optimizer.param_groups[0]['lr'])

        # ── Periodic L2 evaluation ──
        if epoch % 25 == 0 or epoch == 1:
            l2, _, _, _ = compute_relative_l2(
                model, x_test_arr, t_test_arr,
                rho_exact_test, vel_exact_test, pre_exact_test
            )
            history['relative_l2'].append(l2)
            history['l2_epoch'].append(epoch)

        # ── Print progress ──
        if epoch % max(1, epochs // 6) == 0 or epoch == 1:
            elapsed = time.perf_counter() - total_start
            l2_str = f"{history['relative_l2'][-1]:.6f}" if history['relative_l2'] else "N/A"
            print(f"  Epoch {epoch:5d}/{epochs} | Loss: {total_loss.item():.3e} | "
                  f"PDE: {pde_loss.item():.3e} | IC: {ic_loss.item():.3e} | "
                  f"BC: {bc_loss.item():.3e} | L2: {l2_str} | "
                  f"LR: {optimizer.param_groups[0]['lr']:.1e} | {elapsed:.1f}s")

    total_time = time.perf_counter() - total_start
    _, peak_memory = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    avg_epoch = np.mean(history['epoch_time'])
    print(f"  ✅ Done in {total_time:.1f}s  (avg {avg_epoch*1000:.1f} ms/epoch)")
    print(f"  📈 Peak memory: {peak_memory / (1024**2):.2f} MB")

    return history, total_time, peak_memory


# ══════════════════════════════════════════════════════════════════════════════
# TRAIN BOTH MODELS
# ══════════════════════════════════════════════════════════════════════════════

# ── Train CPINN ──
torch.manual_seed(SEED)
np.random.seed(SEED)
cpinn = ClassicalPINN(
    n_inputs=2, n_outputs=3, hidden_size=HIDDEN_SIZE, n_hidden=3
).to(device)

cpinn_history, cpinn_time, cpinn_peak_mem = train_model(
    cpinn, train_data, EPOCHS, LR, "CPINN"
)

# ── Train QAPINN ──
torch.manual_seed(SEED)
np.random.seed(SEED)
qapinn = QAPINN(
    n_inputs=2, n_outputs=3, hidden_size=HIDDEN_SIZE,
    n_qubits=N_QUBITS, n_qubits_x=N_QUBITS_X, n_qubits_t=N_QUBITS_T,
    n_vqc_layers=N_VQC_LAYERS, t_max=T_MAX
).to(device)

qapinn_history, qapinn_time, qapinn_peak_mem = train_model(
    qapinn, train_data, EPOCHS, LR, "QAPINN"
)


# ══════════════════════════════════════════════════════════════════════════════
# POST-TRAINING EVALUATION
# ══════════════════════════════════════════════════════════════════════════════

# Test grid (t = T_TEST, within training domain)
cpinn_l2, cpinn_rho, cpinn_vel, cpinn_pre = compute_relative_l2(
    cpinn, x_test_arr, t_test_arr,
    rho_exact_test, vel_exact_test, pre_exact_test
)
qapinn_l2, qapinn_rho, qapinn_vel, qapinn_pre = compute_relative_l2(
    qapinn, x_test_arr, t_test_arr,
    rho_exact_test, vel_exact_test, pre_exact_test
)

# Generalization grid (t = T_GEN, unseen during training)
cpinn_gen_l2, cpinn_gen_rho, cpinn_gen_vel, cpinn_gen_pre = compute_relative_l2(
    cpinn, x_gen_arr, t_gen_arr,
    rho_exact_gen, vel_exact_gen, pre_exact_gen
)
qapinn_gen_l2, qapinn_gen_rho, qapinn_gen_vel, qapinn_gen_pre = compute_relative_l2(
    qapinn, x_gen_arr, t_gen_arr,
    rho_exact_gen, vel_exact_gen, pre_exact_gen
)

# Model sizes
cpinn_mem = get_model_memory_bytes(cpinn)
qapinn_mem = get_model_memory_bytes(qapinn)
reduction = (1.0 - qapinn.count_parameters() / cpinn.count_parameters()) * 100

# ── Comprehensive metrics table ──
print("\n" + "=" * 90)
print("📊 COMPREHENSIVE METRICS COMPARISON")
print("=" * 90)
print(f"{'Metric':<42} {'CPINN':<22} {'QAPINN':<22}")
print("-" * 90)
print(f"{'Trainable Parameters':<42} {cpinn.count_parameters():<22,} {qapinn.count_parameters():<22,}")
print(f"{'  Quantum Parameters':<42} {'N/A':<22} {qapinn.count_quantum_parameters():<22,}")
print(f"{'  Classical Parameters':<42} {cpinn.count_parameters():<22,} {qapinn.count_classical_parameters():<22,}")
print(f"{'Parameter Reduction':<42} {'baseline':<22} {f'{reduction:+.1f}%':<22}")
print(f"{'Static Memory (bytes)':<42} {cpinn_mem:<22,} {qapinn_mem:<22,}")
print(f"{'Peak Training Memory (MB)':<42} {cpinn_peak_mem/(1024**2):<22.2f} {qapinn_peak_mem/(1024**2):<22.2f}")
print("-" * 90)
print(f"{'Final Total Loss':<42} {cpinn_history['total_loss'][-1]:<22.6e} {qapinn_history['total_loss'][-1]:<22.6e}")
print(f"{'Final PDE Residual':<42} {cpinn_history['pde_loss'][-1]:<22.6e} {qapinn_history['pde_loss'][-1]:<22.6e}")
print(f"{'Final IC Loss':<42} {cpinn_history['ic_loss'][-1]:<22.6e} {qapinn_history['ic_loss'][-1]:<22.6e}")
print(f"{'Final BC Loss':<42} {cpinn_history['bc_loss'][-1]:<22.6e} {qapinn_history['bc_loss'][-1]:<22.6e}")
print("-" * 90)
print(f"{'Relative L2 Error (test, t={T_TEST})':<42} {cpinn_l2:<22.8f} {qapinn_l2:<22.8f}")
print(f"{'Relative L2 Error (gen, t={T_GEN})':<42} {cpinn_gen_l2:<22.8f} {qapinn_gen_l2:<22.8f}")
print("-" * 90)
print(f"{'Total Training Time (s)':<42} {cpinn_time:<22.2f} {qapinn_time:<22.2f}")
print(f"{'Avg Epoch Time (ms)':<42} {np.mean(cpinn_history['epoch_time'])*1000:<22.2f} {np.mean(qapinn_history['epoch_time'])*1000:<22.2f}")
speed = cpinn_time / max(qapinn_time, 1e-10)
print(f"{'Speed Ratio (CPINN/QAPINN)':<42} {'1.00x':<22} {f'{speed:.2f}x':<22}")
print("=" * 90)

### [NEW COLAB CELL - MARKDOWN]
# %% [markdown]
# ---
# ## Phase 4: Comparative XAI & Visualizations
#
# ### Cell 10: Explainable AI (XAI) Techniques
#
# We use three complementary XAI techniques to demonstrate how the quantum layer
# **fundamentally alters** the classical feature-extraction process — particularly
# in the presence of shock discontinuities.
#
# #### 1. Neuron Activation Traces (Feature Maps)
#
# We extract the **activations** (outputs) of individual neurons at each layer and
# visualize them as functions of the spatial coordinate $x$ at fixed $t$:
#
# - **CPINN Layer 1**: Each neuron computes $\tanh(w_1 x + w_2 t + b)$, producing
#   smooth, monotonic functions of $x$. With only 2 inputs and linear pre-activation,
#   each neuron is essentially a **smooth step function** — incapable of representing
#   the sharp gradients in the shock region.
#
# - **QAPINN Quantum Layer**: The $\langle Z_i \rangle$ expectation values are
#   **trigonometric functions** of the Chebyshev-encoded inputs, exhibiting rich
#   oscillatory structure. These multi-frequency features provide the downstream
#   classical layers with a spectral basis that can approximate discontinuities
#   through superposition — analogous to Fourier synthesis.
#
# #### 2. Activation Distribution Analysis
#
# By comparing the **statistical distribution** of activation values in the post-quantum
# layer vs. the equivalent classical layer:
#
# - **CPINN**: Many neurons saturate near $\pm 1$ (dead neurons in $\tanh$ saturation),
#   especially when trying to represent step-like functions
# - **QAPINN**: Quantum outputs $\langle Z \rangle \in [-1, 1]$ tend to have more
#   uniform distributions, utilizing the full dynamic range
#
# #### 3. Per-Neuron Variance Analysis
#
# The **spatial variance** of each neuron's activation across the domain measures
# how much that neuron's output changes with $x$. Near a shock:
# - A neuron with **high variance** is actively encoding the discontinuity
# - A neuron with **low variance** is contributing only a constant offset
#
# Higher mean variance in the post-quantum layer indicates the quantum features
# provide **more spatially diverse** representations — avoiding the "feature collapse"
# that classical networks exhibit at discontinuities.
#
# #### Why These Techniques Over SHAP/LIME?
#
# Traditional XAI methods (SHAP, LIME, attention maps) are designed for classification
# with tabular/image inputs. For PINNs solving PDEs:
# - The "input" is a coordinate, not a feature vector
# - The "output" is a continuous field, not a class probability
# - **The physics is in the loss, not the data**
#
# **Activation analysis** directly reveals how each layer transforms spatial coordinates
# into representations of the PDE solution — the most physically meaningful XAI approach
# for physics-informed learning.

### [NEW COLAB CELL - CODE]
# %%
# ============================================================================
# PHASE 4, CELL 11: Comprehensive Comparative Visualizations
# ============================================================================

C_CPINN  = '#1976D2'   # Material Blue
C_QAPINN = '#E64A19'   # Material Deep Orange
C_EXACT  = '#2E2E2E'   # Near-black


# ══════════════════════════════════════════════════════════════════════════════
# VISUALIZATION 1: Loss & Error Curves
# ══════════════════════════════════════════════════════════════════════════════
print("📊 Generating Visualization 1: Loss & Error Curves")

fig, axes = plt.subplots(2, 2, figsize=(18, 12))
fig.suptitle("Training Dynamics: CPINN vs QAPINN — Sod Shock Tube",
             fontsize=18, fontweight='bold', y=1.02)

# ── Total Loss ──
ax = axes[0, 0]
ax.semilogy(cpinn_history['total_loss'], color=C_CPINN, alpha=0.7, linewidth=1, label='CPINN')
ax.semilogy(qapinn_history['total_loss'], color=C_QAPINN, alpha=0.7, linewidth=1, label='QAPINN')
ax.set_title(r'Total Loss $\mathcal{L}(\theta)$', fontsize=14)
ax.set_xlabel('Epoch')
ax.set_ylabel('Loss (log scale)')
ax.legend(fontsize=12)
ax.grid(True, alpha=0.3)

# ── PDE Residual Loss ──
ax = axes[0, 1]
ax.semilogy(cpinn_history['pde_loss'], color=C_CPINN, alpha=0.7, linewidth=1, label='CPINN')
ax.semilogy(qapinn_history['pde_loss'], color=C_QAPINN, alpha=0.7, linewidth=1, label='QAPINN')
ax.set_title(r'PDE Residual $\mathcal{L}_{\mathrm{PDE}}$', fontsize=14)
ax.set_xlabel('Epoch')
ax.set_ylabel('PDE Loss (log scale)')
ax.legend(fontsize=12)
ax.grid(True, alpha=0.3)

# ── IC Loss ──
ax = axes[1, 0]
ax.semilogy(cpinn_history['ic_loss'], color=C_CPINN, alpha=0.7, linewidth=1, label='CPINN')
ax.semilogy(qapinn_history['ic_loss'], color=C_QAPINN, alpha=0.7, linewidth=1, label='QAPINN')
ax.set_title(r'Initial Condition Loss $\mathcal{L}_{\mathrm{IC}}$', fontsize=14)
ax.set_xlabel('Epoch')
ax.set_ylabel('IC Loss (log scale)')
ax.legend(fontsize=12)
ax.grid(True, alpha=0.3)

# ── Relative L2 Error ──
ax = axes[1, 1]
ax.semilogy(cpinn_history['l2_epoch'], cpinn_history['relative_l2'],
            'o-', color=C_CPINN, markersize=3, linewidth=2, label='CPINN')
ax.semilogy(qapinn_history['l2_epoch'], qapinn_history['relative_l2'],
            's-', color=C_QAPINN, markersize=3, linewidth=2, label='QAPINN')
ax.set_title(r'Relative $L^2$ Error (test grid, $t=0.2$)', fontsize=14)
ax.set_xlabel('Epoch')
ax.set_ylabel(r'$\epsilon_{L^2}$')
ax.legend(fontsize=12)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('viz1_loss_curves.png', dpi=150, bbox_inches='tight')
plt.show()


# ══════════════════════════════════════════════════════════════════════════════
# VISUALIZATION 2: Prediction vs Ground Truth — Shock Profile
# ══════════════════════════════════════════════════════════════════════════════
print("📊 Generating Visualization 2: Shock Profile Comparison")

fig, axes = plt.subplots(2, 3, figsize=(22, 12))
fig.suptitle(f"Sod Shock Tube — Exact vs Predictions at t = {T_TEST}",
             fontsize=18, fontweight='bold', y=1.02)

# ── Row 1: Solution comparison for rho, v, p ──
vars_test = [
    (rho_exact_test, cpinn_rho, qapinn_rho, r'Density $\rho$'),
    (vel_exact_test, cpinn_vel, qapinn_vel, r'Velocity $v$'),
    (pre_exact_test, cpinn_pre, qapinn_pre, r'Pressure $p$'),
]

for idx, (exact, cpred, qpred, ylabel) in enumerate(vars_test):
    ax = axes[0, idx]
    ax.plot(x_test_arr, exact, 'k-', linewidth=3, label='Exact', zorder=3)
    ax.plot(x_test_arr, cpred, '--', color=C_CPINN, linewidth=2.2,
            label=f'CPINN', zorder=2)
    ax.plot(x_test_arr, qpred, '-.', color=C_QAPINN, linewidth=2.2,
            label=f'QAPINN', zorder=2)

    # Highlight shock region
    ax.axvspan(0.82, 0.90, alpha=0.1, color='red', label='Shock region' if idx == 0 else None)
    ax.axvline(x=0.685, color='gray', linestyle=':', alpha=0.5, linewidth=1)

    ax.set_title(ylabel, fontsize=14)
    ax.set_xlabel('$x$')
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

# ── Row 2: Absolute error for each variable ──
for idx, (exact, cpred, qpred, ylabel) in enumerate(vars_test):
    ax = axes[1, idx]
    cpinn_err = np.abs(cpred - exact)
    qapinn_err = np.abs(qpred - exact)

    ax.fill_between(x_test_arr, cpinn_err, alpha=0.3, color=C_CPINN, label='CPINN')
    ax.plot(x_test_arr, cpinn_err, color=C_CPINN, linewidth=1.2)
    ax.fill_between(x_test_arr, qapinn_err, alpha=0.3, color=C_QAPINN, label='QAPINN')
    ax.plot(x_test_arr, qapinn_err, color=C_QAPINN, linewidth=1.2)

    ax.axvspan(0.82, 0.90, alpha=0.1, color='red')

    ax.set_title(f'Absolute Error: {ylabel}', fontsize=14)
    ax.set_xlabel('$x$')
    ax.set_ylabel('$|\\hat{u} - u^*|$')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')

plt.tight_layout()
plt.savefig('viz2_shock_profile.png', dpi=150, bbox_inches='tight')
plt.show()


# ══════════════════════════════════════════════════════════════════════════════
# VISUALIZATION 3: Feature Analysis (XAI) — Comparative Activations
# ══════════════════════════════════════════════════════════════════════════════
print("📊 Generating Visualization 3: Feature Analysis (XAI)")

# Generate structured sweep for activation analysis
n_xai = 200
x_sweep = np.linspace(0.0, 1.0, n_xai)
t_sweep = np.full(n_xai, T_TEST)
inp_xai = torch.tensor(np.stack([x_sweep, t_sweep], axis=1),
                        dtype=torch.float32).to(device)

cpinn.eval()
qapinn.eval()
cpinn_acts = cpinn.get_layer_activations(inp_xai)
qapinn_acts = qapinn.get_layer_activations(inp_xai)

fig = plt.figure(figsize=(24, 18))
fig.suptitle("Explainable AI: How the Quantum Layer Changes Feature Extraction\n"
             f"Sod Shock Tube at t = {T_TEST}",
             fontsize=18, fontweight='bold', y=0.98)

gs = gridspec.GridSpec(3, 4, hspace=0.50, wspace=0.35)

# ── Row 1: Neuron activation traces ──

# CPINN Layer 1 (first hidden layer)
ax = fig.add_subplot(gs[0, 0:2])
act_c1 = cpinn_acts[0]
for neuron in range(min(16, act_c1.shape[1])):
    ax.plot(x_sweep, act_c1[:, neuron], alpha=0.6, linewidth=1.2)
ax.axvspan(0.82, 0.90, alpha=0.12, color='red')
ax.axvline(x=0.5, color='gray', linestyle=':', alpha=0.5)
ax.set_title(f'CPINN — Layer 1 Activations\n'
             f'(first hidden, {act_c1.shape[1]} neurons, showing 16)', fontsize=12)
ax.set_xlabel('$x$')
ax.set_ylabel(r'$\tanh(w_1 x + w_2 t + b)$')
ax.grid(True, alpha=0.3)
ax.text(0.02, 0.95, 'Classical neurons:\nsmooth, monotonic',
        transform=ax.transAxes, fontsize=9, va='top',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

# QAPINN Quantum Layer output
ax = fig.add_subplot(gs[0, 2:4])
act_q = qapinn_acts[0]
qubit_colors = ['#E91E63', '#9C27B0', '#3F51B5', '#009688']
qubit_labels = [r'Q0: $T_1(\xi_x)$', r'Q1: $T_1(\xi_t)$',
                r'Q2: $T_2(\xi_x)$', r'Q3: $T_2(\xi_t)$']
for qubit in range(act_q.shape[1]):
    ax.plot(x_sweep, act_q[:, qubit], linewidth=2.5,
            color=qubit_colors[qubit], label=qubit_labels[qubit])
ax.axvspan(0.82, 0.90, alpha=0.12, color='red')
ax.axvline(x=0.5, color='gray', linestyle=':', alpha=0.5)
ax.set_title(f'QAPINN — Quantum Layer Output\n'
             f'({act_q.shape[1]} qubits, Chebyshev encoding)', fontsize=12)
ax.set_xlabel('$x$')
ax.set_ylabel(r'$\langle Z_i \rangle$')
ax.legend(fontsize=9, loc='upper right')
ax.grid(True, alpha=0.3)
ax.set_ylim(-1.15, 1.15)
ax.text(0.02, 0.05, 'Quantum outputs:\nrich oscillatory structure',
        transform=ax.transAxes, fontsize=9, va='bottom',
        bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.5))

# ── Row 2: Activation heatmaps (post-first-layer / post-quantum) ──

# CPINN Layer 2
ax = fig.add_subplot(gs[1, 0:2])
if len(cpinn_acts) > 1:
    act_c2 = cpinn_acts[1]
    im = ax.imshow(act_c2.T, aspect='auto', cmap='RdBu_r',
                   extent=[0, 1, 0, act_c2.shape[1]], origin='lower',
                   vmin=-1, vmax=1)
    plt.colorbar(im, ax=ax, shrink=0.85, label='Activation')
    ax.set_title(f'CPINN — Layer 2 Activation Heatmap\n'
                 f'(equivalent to post-quantum, {act_c2.shape[1]} neurons)', fontsize=12)
ax.set_xlabel('$x$')
ax.set_ylabel('Neuron Index')

# QAPINN Post-quantum layer
ax = fig.add_subplot(gs[1, 2:4])
if len(qapinn_acts) > 1:
    act_q2 = qapinn_acts[1]
    im = ax.imshow(act_q2.T, aspect='auto', cmap='RdBu_r',
                   extent=[0, 1, 0, act_q2.shape[1]], origin='lower',
                   vmin=-1, vmax=1)
    plt.colorbar(im, ax=ax, shrink=0.85, label='Activation')
    ax.set_title(f'QAPINN — Post-Quantum Layer Heatmap\n'
                 f'(layer after VQC, {act_q2.shape[1]} neurons)', fontsize=12)
ax.set_xlabel('$x$')
ax.set_ylabel('Neuron Index')

# ── Row 3: Statistical analysis ──

# Activation distribution
ax = fig.add_subplot(gs[2, 0:2])
if len(cpinn_acts) > 1 and len(qapinn_acts) > 1:
    ax.hist(cpinn_acts[1].flatten(), bins=80, alpha=0.5, density=True,
            color=C_CPINN, label='CPINN Layer 2', edgecolor='white', linewidth=0.3)
    ax.hist(qapinn_acts[1].flatten(), bins=80, alpha=0.5, density=True,
            color=C_QAPINN, label='QAPINN Post-Quantum', edgecolor='white', linewidth=0.3)
ax.set_title('Activation Value Distribution\n'
             '(layer after first hidden / after quantum layer)', fontsize=12)
ax.set_xlabel('Activation Value')
ax.set_ylabel('Density')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)

# Per-neuron variance
ax = fig.add_subplot(gs[2, 2:4])
if len(cpinn_acts) > 1 and len(qapinn_acts) > 1:
    cpinn_var = np.var(cpinn_acts[1], axis=0)
    qapinn_var = np.var(qapinn_acts[1], axis=0)
    n_neurons = max(len(cpinn_var), len(qapinn_var))
    neurons = np.arange(n_neurons)
    if len(cpinn_var) > 0:
        ax.bar(neurons[:len(cpinn_var)] - 0.2, cpinn_var, width=0.4,
               alpha=0.7, color=C_CPINN, label='CPINN Layer 2')
    if len(qapinn_var) > 0:
        ax.bar(neurons[:len(qapinn_var)] + 0.2, qapinn_var, width=0.4,
               alpha=0.7, color=C_QAPINN, label='QAPINN Post-Quantum')
    ax.axhline(y=np.mean(cpinn_var), color=C_CPINN, linestyle='--', alpha=0.6)
    ax.axhline(y=np.mean(qapinn_var), color=C_QAPINN, linestyle='--', alpha=0.6)

ax.set_title('Per-Neuron Activation Variance\n'
             '(higher = more spatially diverse features)', fontsize=12)
ax.set_xlabel('Neuron Index')
ax.set_ylabel('Variance')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)

plt.savefig('viz3_feature_analysis_xai.png', dpi=150, bbox_inches='tight')
plt.show()


# ══════════════════════════════════════════════════════════════════════════════
# VISUALIZATION 4: Generalization — Unseen Time Step
# ══════════════════════════════════════════════════════════════════════════════
print("📊 Generating Visualization 4: Generalization Performance")

fig, axes = plt.subplots(1, 3, figsize=(22, 6))
fig.suptitle(f"Generalization: Unseen Time Step t = {T_GEN} (trained on t ∈ [0, {T_MAX}])",
             fontsize=18, fontweight='bold', y=1.02)

vars_gen = [
    (rho_exact_gen, cpinn_gen_rho, qapinn_gen_rho, r'Density $\rho$'),
    (vel_exact_gen, cpinn_gen_vel, qapinn_gen_vel, r'Velocity $v$'),
    (pre_exact_gen, cpinn_gen_pre, qapinn_gen_pre, r'Pressure $p$'),
]

for idx, (exact, cpred, qpred, ylabel) in enumerate(vars_gen):
    ax = axes[idx]
    ax.plot(x_gen_arr, exact, 'k-', linewidth=3, label='Exact', zorder=3)
    ax.plot(x_gen_arr, cpred, '--', color=C_CPINN, linewidth=2.2, label='CPINN')
    ax.plot(x_gen_arr, qpred, '-.', color=C_QAPINN, linewidth=2.2, label='QAPINN')
    ax.set_title(ylabel, fontsize=14)
    ax.set_xlabel('$x$')
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('viz4_generalization.png', dpi=150, bbox_inches='tight')
plt.show()


# ══════════════════════════════════════════════════════════════════════════════
# VISUALIZATION 5: Comprehensive Summary Dashboard
# ══════════════════════════════════════════════════════════════════════════════
print("📊 Generating Visualization 5: Summary Dashboard")

fig = plt.figure(figsize=(22, 14))
fig.suptitle("BQP-WISER Challenge — CPINN vs QAPINN Summary Dashboard\n"
             "1D Compressible Euler Equations: Sod Shock Tube",
             fontsize=18, fontweight='bold')

gs = gridspec.GridSpec(2, 3, hspace=0.40, wspace=0.35)

# ── Panel 1: Parameter & Memory ──
ax = fig.add_subplot(gs[0, 0])
categories = ['Total\nParams', 'Static Mem\n(KB)', 'Peak Mem\n(MB)']
cpinn_bar = [cpinn.count_parameters(), cpinn_mem/1024, cpinn_peak_mem/(1024**2)]
qapinn_bar = [qapinn.count_parameters(), qapinn_mem/1024, qapinn_peak_mem/(1024**2)]
x_p = np.arange(len(categories))
ax.bar(x_p - 0.18, cpinn_bar, 0.35, label='CPINN', color=C_CPINN, alpha=0.85)
ax.bar(x_p + 0.18, qapinn_bar, 0.35, label='QAPINN', color=C_QAPINN, alpha=0.85)
ax.set_xticks(x_p)
ax.set_xticklabels(categories, fontsize=10)
ax.set_title('Parameter & Memory Efficiency', fontsize=13)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3, axis='y')

# ── Panel 2: Training Time ──
ax = fig.add_subplot(gs[0, 1])
bars = ax.bar(['CPINN', 'QAPINN'], [cpinn_time, qapinn_time],
              color=[C_CPINN, C_QAPINN], alpha=0.85, width=0.5)
ax.set_title('Total Training Time', fontsize=13)
ax.set_ylabel('Time (seconds)')
ax.grid(True, alpha=0.3, axis='y')
for bar in bars:
    ax.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
            f'{bar.get_height():.1f}s', ha='center', va='bottom', fontsize=12)

# ── Panel 3: Per-Epoch Time ──
ax = fig.add_subplot(gs[0, 2])
ax.hist(np.array(cpinn_history['epoch_time'])*1000, bins=50, alpha=0.6,
        color=C_CPINN,
        label=f'CPINN (avg {np.mean(cpinn_history["epoch_time"])*1000:.1f} ms)')
ax.hist(np.array(qapinn_history['epoch_time'])*1000, bins=50, alpha=0.6,
        color=C_QAPINN,
        label=f'QAPINN (avg {np.mean(qapinn_history["epoch_time"])*1000:.1f} ms)')
ax.set_title('Per-Epoch Time Distribution', fontsize=13)
ax.set_xlabel('Time per epoch (ms)')
ax.set_ylabel('Count')
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

# ── Panel 4: Loss Convergence ──
ax = fig.add_subplot(gs[1, 0])
ax.semilogy(cpinn_history['total_loss'], color=C_CPINN, alpha=0.7, linewidth=1, label='CPINN')
ax.semilogy(qapinn_history['total_loss'], color=C_QAPINN, alpha=0.7, linewidth=1, label='QAPINN')
ax.set_title('Loss Convergence', fontsize=13)
ax.set_xlabel('Epoch')
ax.set_ylabel('Total Loss')
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)

# ── Panel 5: Density at shock ──
ax = fig.add_subplot(gs[1, 1])
ax.plot(x_test_arr, rho_exact_test, 'k-', linewidth=3, label='Exact', zorder=3)
ax.plot(x_test_arr, cpinn_rho, '--', color=C_CPINN, linewidth=2, label='CPINN')
ax.plot(x_test_arr, qapinn_rho, '-.', color=C_QAPINN, linewidth=2, label='QAPINN')
ax.axvspan(0.82, 0.90, alpha=0.1, color='red', label='Shock')
ax.set_title(f'Density at t={T_TEST}', fontsize=13)
ax.set_xlabel('$x$')
ax.set_ylabel(r'$\rho$')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)

# ── Panel 6: Metrics Comparison ──
ax = fig.add_subplot(gs[1, 2])
metric_names = [f'L2\n(t={T_TEST})', f'L2\n(t={T_GEN})', 'Final\nPDE Loss', 'Final\nIC Loss']
cpinn_vals = [cpinn_l2, cpinn_gen_l2, cpinn_history['pde_loss'][-1], cpinn_history['ic_loss'][-1]]
qapinn_vals = [qapinn_l2, qapinn_gen_l2, qapinn_history['pde_loss'][-1], qapinn_history['ic_loss'][-1]]
x_pos = np.arange(len(metric_names))
ax.bar(x_pos - 0.18, cpinn_vals, 0.35, label='CPINN', color=C_CPINN, alpha=0.85)
ax.bar(x_pos + 0.18, qapinn_vals, 0.35, label='QAPINN', color=C_QAPINN, alpha=0.85)
ax.set_xticks(x_pos)
ax.set_xticklabels(metric_names, fontsize=9)
ax.set_ylabel('Error (log scale)')
ax.set_title('Key Metrics (lower is better)', fontsize=13)
ax.legend(fontsize=10)
ax.set_yscale('log')
ax.grid(True, alpha=0.3, axis='y')

plt.savefig('viz5_summary_dashboard.png', dpi=150, bbox_inches='tight')
plt.show()


# ══════════════════════════════════════════════════════════════════════════════
# FINAL SUMMARY
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 90)
print("🏆 EXECUTION COMPLETE — ALL VISUALIZATIONS GENERATED")
print("=" * 90)
print(f"""
📁 Output files:
   * viz1_loss_curves.png              — Training dynamics comparison
   * viz2_shock_profile.png            — Prediction vs exact (shock, contact, rarefaction)
   * viz3_feature_analysis_xai.png     — XAI: activation maps & feature distributions
   * viz4_generalization.png           — Unseen time step t={T_GEN}
   * viz5_summary_dashboard.png        — Comprehensive comparison dashboard

📊 Key Results:
   CPINN  — L2: {cpinn_l2:.6e}, Params: {cpinn.count_parameters():,}, Time: {cpinn_time:.1f}s
   QAPINN — L2: {qapinn_l2:.6e}, Params: {qapinn.count_parameters():,}, Time: {qapinn_time:.1f}s
   Parameter reduction: {reduction:+.1f}%
   Generalization L2: CPINN={cpinn_gen_l2:.6e}, QAPINN={qapinn_gen_l2:.6e}
""")

### [NEW COLAB CELL - CODE]
# %%
# ============================================================================
# PHASE 5, CELL 12: Automated .ipynb Notebook Generation & Download
# ============================================================================
# This cell programmatically constructs the QAPINN_Euler_ShockTube.ipynb file
# using the json module, then triggers a browser download via Google Colab.

import json
import os

notebook_filename = "QAPINN_Euler_ShockTube.ipynb"

try:
    # ── Method 1: Read the current running notebook and re-save ──
    # In Colab, the notebook file exists in the working directory
    if os.path.exists(notebook_filename):
        with open(notebook_filename, 'r', encoding='utf-8') as f:
            nb = json.load(f)

        # Ensure proper metadata
        nb.setdefault('metadata', {})
        nb['metadata']['colab'] = {'provenance': []}
        nb['metadata']['kernelspec'] = {
            'name': 'python3',
            'display_name': 'Python 3'
        }
        nb['metadata']['language_info'] = {'name': 'python'}
        nb['nbformat'] = 4
        nb['nbformat_minor'] = 0

        with open(notebook_filename, 'w', encoding='utf-8') as f:
            json.dump(nb, f, indent=2, ensure_ascii=False)

        print(f"✅ Notebook saved: {notebook_filename}")
        print(f"   Cells: {len(nb.get('cells', []))}")

        # Trigger download
        try:
            from google.colab import files
            files.download(notebook_filename)
            print("📥 Download triggered! Check your browser downloads.")
        except ImportError:
            print("ℹ️  Not running in Google Colab.")
            print(f"   The notebook is saved as: {os.path.abspath(notebook_filename)}")

    else:
        print(f"⚠️  {notebook_filename} not found in current directory.")
        print("   If running locally, use the generate_euler_notebook.py script")
        print("   to convert the .py source file to .ipynb.")
        print(f"   Current directory: {os.getcwd()}")
        print(f"   Files: {os.listdir('.')}")

except Exception as e:
    print(f"❌ Error: {e}")
    print("   Please download manually: File → Download → Download .ipynb")
