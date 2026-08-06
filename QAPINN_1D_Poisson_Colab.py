### [NEW COLAB CELL - MARKDOWN]
# %% [markdown]
# # 🔬 Quantum-Assisted PINNs for the 1D Poisson Equation: A Rigorous Comparative Study
#
# **BQP-WISER Global Quantum+AI Challenge 2026**
#
# ---
#
# ## Phase 1, Cell 1: Mathematical Formulation of the 1D Poisson Equation
#
# ### 1.1 The Governing PDE
#
# The **Poisson equation** is the prototypical elliptic PDE. In one spatial dimension:
#
# $$\frac{d^2 u}{dx^2} = f(x), \quad x \in \Omega = (0, 1)$$
#
# with **homogeneous Dirichlet boundary conditions**:
#
# $$u(0) = 0, \qquad u(1) = 0$$
#
# This equation governs steady-state diffusion, electrostatics (where $u$ is the potential
# and $f$ is the charge density), and — critically — it arises as the **pressure-correction
# step** in incompressible Navier-Stokes solvers (Chorin's projection method), where it
# consumes 70–80% of CFD wall-clock time.
#
# ### 1.2 Benchmark Problem
#
# We choose the source term:
#
# $$f(x) = -\pi^2 \sin(\pi x)$$
#
# The **exact analytical solution** is:
#
# $$u^*(x) = \sin(\pi x)$$
#
# **Verification by substitution:**
#
# $$\frac{d^2}{dx^2}\sin(\pi x) = \frac{d}{dx}\left[\pi \cos(\pi x)\right] = -\pi^2 \sin(\pi x) = f(x) \quad \checkmark$$
#
# Boundary conditions: $u^*(0) = \sin(0) = 0$, $\; u^*(1) = \sin(\pi) = 0$ $\checkmark$
#
# **Why this test case?** The sinusoidal solution has a single dominant spatial frequency
# $\omega = \pi$. This provides a clean benchmark for testing whether the quantum layer's
# Fourier expressivity (detailed in Cell 6) can capture this frequency more efficiently
# than classical neurons.
#
# ### 1.3 PINN Loss Function Formulation
#
# A Physics-Informed Neural Network $\hat{u}_\theta(x)$ parameterized by weights $\theta$
# is trained by minimizing a composite loss that encodes **both** the governing physics
# and the boundary data:
#
# $$\mathcal{L}(\theta) = \underbrace{\lambda_{\text{PDE}} \cdot \mathcal{L}_{\text{PDE}}(\theta)}_{\text{Physics residual}} + \underbrace{\lambda_{\text{BC}} \cdot \mathcal{L}_{\text{BC}}(\theta)}_{\text{Boundary data}}$$
#
# **PDE Residual Loss** — enforces the governing equation at $N_r$ interior collocation points:
#
# $$\mathcal{L}_{\text{PDE}}(\theta) = \frac{1}{N_r} \sum_{i=1}^{N_r} \left| \frac{d^2 \hat{u}_\theta}{dx^2}\bigg|_{x_i} - f(x_i) \right|^2$$
#
# The second-order derivative $\frac{d^2\hat{u}}{dx^2}$ is computed **exactly** via
# automatic differentiation (`torch.autograd.grad`), not finite differences. This is a
# fundamental advantage of PINNs: the derivative computation is mesh-free, exact to
# machine precision, and differentiable — enabling end-to-end gradient-based optimization.
#
# **Boundary Condition Loss** — enforces Dirichlet BCs at the domain endpoints:
#
# $$\mathcal{L}_{\text{BC}}(\theta) = \frac{1}{N_b} \sum_{j=1}^{N_b} \left| \hat{u}_\theta(x_j) - g(x_j) \right|^2$$
#
# where $g(x_j) = 0$ for our homogeneous BCs and $N_b = 2$ (the endpoints $x = 0, 1$).
#
# ### 1.4 Learning Dynamics: The Role of Loss Weights
#
# The interplay between $\lambda_{\text{PDE}}$ and $\lambda_{\text{BC}}$ governs the
# **training dynamics**:
#
# - **$\lambda_{\text{BC}} \gg \lambda_{\text{PDE}}$**: The network satisfies boundaries
#   early but may ignore interior physics, leading to slow PDE residual convergence.
# - **$\lambda_{\text{PDE}} \gg \lambda_{\text{BC}}$**: The network finds a PDE-consistent
#   solution that may violate boundary conditions, causing large boundary errors.
#
# We use $\lambda_{\text{PDE}} = 1.0$ and $\lambda_{\text{BC}} = 10.0$ to enforce hard
# boundary satisfaction early in training, then let PDE residual minimization refine
# the interior — a strategy validated in [Raissi et al., 2019].
#
# ### 1.5 Why Compare Classical vs Quantum PINNs?
#
# The **spectral bias** of classical neural networks (tendency to learn low-frequency
# components first [Rahaman et al., 2019]) is well-documented. We hypothesize that a
# Variational Quantum Circuit (VQC) — whose expectation values are naturally expressed
# as truncated Fourier series — can provide a more efficient frequency-aware feature
# extraction, potentially achieving:
# - Comparable accuracy with **fewer trainable parameters**
# - Different convergence characteristics (potentially faster for specific frequency content)
# - Richer feature representations at the first layer

### [NEW COLAB CELL - CODE]
# %%
# ============================================================================
# PHASE 1, CELL 2: Library Imports & Environment Setup
# ============================================================================

# ── Install required packages (run in Colab) ──
# !pip install pennylane pennylane-lightning memory_profiler -q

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

# ── Global hyperparameters ──
EPOCHS       = 3000     # ≤500 for quick test; ≥3000 for publication quality
LR           = 1e-3
LAMBDA_PDE   = 1.0      # Weight for PDE residual loss
LAMBDA_BC    = 10.0     # Weight for boundary condition loss
N_QUBITS     = 4        # Number of qubits in the VQC
N_VQC_LAYERS = 3        # Number of variational layers
HIDDEN_SIZE  = 32       # Classical hidden layer width

# ── Quantum simulator backend selection ──
# lightning.qubit (C++ backend) is ~5-10x faster; fallback to default.qubit
USE_LIGHTNING = True
try:
    if USE_LIGHTNING:
        _test_dev = qml.device("lightning.qubit", wires=1)
        QML_DEVICE = "lightning.qubit"
        QML_DIFF_METHOD = "adjoint"
        del _test_dev
    else:
        raise ImportError
except (ImportError, Exception):
    QML_DEVICE = "default.qubit"
    QML_DIFF_METHOD = "backprop"
    print("⚠️  lightning.qubit unavailable — falling back to default.qubit")

print(f"⚙️  Epochs: {EPOCHS} | LR: {LR}")
print(f"⚙️  λ_PDE: {LAMBDA_PDE} | λ_BC: {LAMBDA_BC}")
print(f"⚙️  Qubits: {N_QUBITS} | VQC Layers: {N_VQC_LAYERS}")
print(f"⚙️  Hidden size: {HIDDEN_SIZE}")
print(f"⚙️  Quantum backend: {QML_DEVICE} (diff_method={QML_DIFF_METHOD})")
print(f"⚙️  PennyLane {qml.__version__} | PyTorch {torch.__version__}")

### [NEW COLAB CELL - CODE]
# %%
# ============================================================================
# PHASE 1, CELL 3: Synthetic Data — 1D Poisson Equation
# ============================================================================
# We generate:
#   1. Interior collocation points — where PDE residual is enforced
#   2. Boundary points — where Dirichlet BCs u(0)=u(1)=0 are enforced
#   3. A dense test grid — for accuracy evaluation
#   4. A generalization grid — UNSEEN extended domain [-0.2, 1.2]

def poisson_source_1d(x):
    """Source term f(x) = -π² sin(πx)."""
    return -(np.pi ** 2) * np.sin(np.pi * x)

def poisson_exact_1d(x):
    """Exact analytical solution u*(x) = sin(πx)."""
    return np.sin(np.pi * x)

def generate_training_data_1d(n_interior=500, seed=SEED):
    """
    Generate training data for the 1D Poisson problem.

    Interior points: uniform random in (0, 1), excluding boundaries.
    Boundary points: x = 0 and x = 1 (Dirichlet u = 0).
    """
    rng = np.random.RandomState(seed)

    # ── Interior collocation points ──
    x_int = rng.uniform(0.01, 0.99, n_interior)
    f_int = poisson_source_1d(x_int)

    # ── Boundary points ──
    x_bc = np.array([0.0, 1.0])
    u_bc = np.array([0.0, 0.0])  # Homogeneous Dirichlet

    data = {
        'x_int': torch.tensor(x_int, dtype=torch.float32).unsqueeze(1).to(device),
        'f_int': torch.tensor(f_int, dtype=torch.float32).unsqueeze(1).to(device),
        'x_bc':  torch.tensor(x_bc,  dtype=torch.float32).unsqueeze(1).to(device),
        'u_bc':  torch.tensor(u_bc,  dtype=torch.float32).unsqueeze(1).to(device),
    }
    return data

def generate_test_grid_1d(n_points=500):
    """Dense uniform grid in [0, 1] for evaluation."""
    x = np.linspace(0.0, 1.0, n_points)
    u_exact = poisson_exact_1d(x)
    return x, u_exact

def generate_generalization_grid_1d(n_points=600):
    """
    Extended domain [-0.2, 1.2] at higher resolution.
    Tests extrapolation beyond the training domain.
    """
    x = np.linspace(-0.2, 1.2, n_points)
    u_exact = poisson_exact_1d(x)
    return x, u_exact

# ── Generate all datasets ──
train_data = generate_training_data_1d(n_interior=500)
x_test, u_exact_test = generate_test_grid_1d(500)
x_gen, u_exact_gen = generate_generalization_grid_1d(600)

print(f"✅ Training data generated:")
print(f"   Interior collocation points: {train_data['x_int'].shape[0]}")
print(f"   Boundary points:             {train_data['x_bc'].shape[0]}")
print(f"   Test grid points:            {len(x_test)}")
print(f"   Generalization grid points:  {len(x_gen)} (domain [{x_gen[0]:.1f}, {x_gen[-1]:.1f}])")

# ── Sanity-check visualization ──
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("1D Poisson — Data Generation Sanity Check", fontsize=16, fontweight='bold')

# Collocation points
ax = axes[0]
ax.scatter(train_data['x_int'].cpu().numpy(),
           np.zeros_like(train_data['x_int'].cpu().numpy()),
           s=8, alpha=0.4, c='dodgerblue', label='Interior', zorder=3)
ax.scatter(train_data['x_bc'].cpu().numpy(),
           np.zeros_like(train_data['x_bc'].cpu().numpy()),
           s=80, marker='X', c='crimson', label='Boundary', zorder=4)
ax.set_title('Training Point Distribution')
ax.set_xlabel('$x$')
ax.set_yticks([])
ax.legend()
ax.set_xlim(-0.05, 1.05)
ax.grid(True, alpha=0.3)

# Exact solution
ax = axes[1]
ax.plot(x_test, u_exact_test, 'k-', linewidth=2.5, label='$u^*(x) = \\sin(\\pi x)$')
ax.fill_between(x_test, u_exact_test, alpha=0.15, color='green')
ax.set_title('Exact Solution')
ax.set_xlabel('$x$')
ax.set_ylabel('$u(x)$')
ax.legend(fontsize=12)
ax.grid(True, alpha=0.3)

# Source term
ax = axes[2]
f_test = poisson_source_1d(x_test)
ax.plot(x_test, f_test, 'r-', linewidth=2.5, label='$f(x) = -\\pi^2 \\sin(\\pi x)$')
ax.fill_between(x_test, f_test, alpha=0.15, color='red')
ax.set_title('Source Term')
ax.set_xlabel('$x$')
ax.set_ylabel('$f(x)$')
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

### [NEW COLAB CELL - MARKDOWN]
# %% [markdown]
# ---
# ## Phase 2: Network Architectures
#
# ### Cell 4: Classical PINN (CPINN) Architecture
#
# The CPINN is a standard **fully-connected feed-forward network** (multi-layer perceptron):
#
# $$\hat{u}_\theta(x) = W^{(L)} \sigma\!\left( W^{(L-1)} \sigma\!\left( \cdots \sigma\!\left( W^{(1)} x + b^{(1)} \right) \cdots \right) + b^{(L-1)} \right) + b^{(L)}$$
#
# **Architecture**: $[1] \to [32] \to [32] \to [32] \to [1]$
#
# - **Input**: $x \in \mathbb{R}$ (single spatial coordinate)
# - **3 hidden layers**, each with 32 neurons and $\tanh$ activation
# - **Output**: $\hat{u} \in \mathbb{R}$ (predicted solution)
#
# #### Why $\tanh$ Activation?
#
# The choice of activation function is **critical** for PINNs because the loss function
# requires computing second-order derivatives $\frac{d^2\hat{u}}{dx^2}$ via backpropagation:
#
# 1. **$\tanh \in C^\infty$** (infinitely differentiable): All derivatives exist and are
#    well-behaved, ensuring stable gradient flow through second-order autograd.
#
# 2. **ReLU would fail**: $\text{ReLU}(x) = \max(0, x)$ is only $C^0$ — its second
#    derivative is zero almost everywhere, making $\mathcal{L}_{\text{PDE}}$ trivially
#    zero and the PDE physics unlearnable.
#
# 3. **Bounded output** $\in (-1, 1)$: Prevents gradient explosion in early training.
#
# 4. **Odd symmetry** $\tanh(-x) = -\tanh(x)$: Naturally aligns with the odd/even
#    decomposition of Fourier modes in the solution.
#
# #### Xavier Initialization
#
# We use Glorot normal initialization:
#
# $$W^{(l)}_{ij} \sim \mathcal{N}\!\left(0, \frac{2}{n_{\text{in}}^{(l)} + n_{\text{out}}^{(l)}}\right)$$
#
# This maintains roughly constant activation and gradient variance across layers,
# preventing vanishing/exploding gradients at initialization — particularly important
# for networks with $\tanh$ saturation regions.

### [NEW COLAB CELL - CODE]
# %%
# ============================================================================
# PHASE 2, CELL 5: Classical PINN Implementation
# ============================================================================

class ClassicalPINN(nn.Module):
    """
    Classical Physics-Informed Neural Network for 1D problems.

    Architecture: [1] → [32] → [32] → [32] → [1]
    Activation:   tanh (C∞, required for second-order PDE residual via autograd)
    Init:         Xavier normal (Glorot)
    """
    def __init__(self, n_inputs=1, n_outputs=1, hidden_size=32, n_hidden=3):
        super().__init__()
        layers = []
        # Input layer
        layers.append(nn.Linear(n_inputs, hidden_size))
        layers.append(nn.Tanh())
        # Hidden layers
        for _ in range(n_hidden - 1):
            layers.append(nn.Linear(hidden_size, hidden_size))
            layers.append(nn.Tanh())
        # Output layer (no activation — regression output)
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
        """Total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_layer_activations(self, x):
        """
        Extract post-activation outputs at every hidden layer.
        Used for Explainable AI (XAI) feature analysis.

        Returns: list of numpy arrays, one per tanh layer.
        """
        activations = []
        current = x
        for layer in self.network:
            current = layer(current)
            if isinstance(layer, nn.Tanh):
                activations.append(current.detach().cpu().numpy())
        return activations


# ── Instantiate and inspect ──
cpinn = ClassicalPINN(
    n_inputs=1, n_outputs=1,
    hidden_size=HIDDEN_SIZE, n_hidden=3
).to(device)

print("✅ Classical PINN (CPINN)")
print(f"   Architecture: {cpinn.network}")
print(f"   Trainable parameters: {cpinn.count_parameters():,}")

### [NEW COLAB CELL - MARKDOWN]
# %% [markdown]
# ---
# ### Cell 6: Quantum-Assisted PINN (QAPINN) Architecture
#
# The QAPINN **replaces the first hidden layer** of the CPINN with a **Variational
# Quantum Circuit (VQC)**. The remaining classical layers are identical, ensuring
# a fair comparison where only the feature-extraction mechanism differs.
#
# #### Architecture Overview
#
# $$x \in \mathbb{R} \;\xrightarrow{\text{Chebyshev map}}\; \tilde{\mathbf{x}} \in \mathbb{R}^{n_q} \;\xrightarrow{\text{Angle Encoding}}\; |\psi_0\rangle \;\xrightarrow{\text{VQC}(\boldsymbol{\theta})}\; |\psi\rangle \;\xrightarrow{\langle Z_i \rangle}\; \mathbf{z} \in \mathbb{R}^{n_q} \;\xrightarrow{\text{Classical NN}}\; \hat{u}$$
#
# #### Data Encoding: Chebyshev Feature Map + Angle Embedding
#
# **The key challenge**: We have a **single input** $x \in [0, 1]$ but need to distribute
# information across $n_q = 4$ qubits. Simple replication ($x \to$ all qubits) wastes
# the Hilbert space. Instead, we use a **Chebyshev feature map**:
#
# $$\tilde{x}_k = \cos\!\left(k \cdot \arccos(2x - 1)\right), \quad k = 0, 1, \ldots, n_q - 1$$
#
# This maps the scalar input $x$ into the first $n_q$ **Chebyshev polynomials of the
# first kind** $T_k$, evaluated at $\tilde{x} = 2x - 1 \in [-1, 1]$:
#
# | Qubit | Encoding | Chebyshev Polynomial |
# |-------|----------|---------------------|
# | 0 | $T_0(\tilde{x}) = 1$ | Constant (bias) |
# | 1 | $T_1(\tilde{x}) = \tilde{x}$ | Linear |
# | 2 | $T_2(\tilde{x}) = 2\tilde{x}^2 - 1$ | Quadratic |
# | 3 | $T_3(\tilde{x}) = 4\tilde{x}^3 - 3\tilde{x}$ | Cubic |
#
# **Why Chebyshev encoding?**
# 1. **Orthogonal basis**: Chebyshev polynomials form an orthogonal basis on $[-1, 1]$
#    with weight function $w(x) = (1 - x^2)^{-1/2}$. This ensures each qubit encodes
#    **independent spectral information**, minimizing redundancy.
# 2. **Multi-resolution**: Different qubits capture different spatial frequencies —
#    from DC (qubit 0) to cubic oscillation (qubit 3). This is a natural basis for PDE
#    solutions, which are often expanded in spectral bases.
# 3. **Minimax optimality**: Chebyshev nodes minimize the maximum interpolation error
#    (Runge phenomenon), providing superior approximation properties compared to
#    uniform or random encodings.
#
# Each encoded feature is then mapped to qubit rotations:
#
# $$|0\rangle \;\xrightarrow{R_X(\tilde{x}_k)}\; \xrightarrow{R_Y(\tilde{x}_k)}\; |\psi_k\rangle$$
#
# #### Ansatz: Variational Layers with Linear Entanglement
#
# Each of the $L = 3$ variational layers consists of:
#
# 1. **Universal single-qubit rotations** (3 Euler angles per qubit per layer):
#    $$\prod_{i=0}^{n_q-1} R_Z(\theta^{(l)}_{i,2}) \, R_Y(\theta^{(l)}_{i,1}) \, R_X(\theta^{(l)}_{i,0})$$
#
# 2. **Entangling CNOT ladder** (linear connectivity):
#    $$\text{CNOT}_{0 \to 1} \cdot \text{CNOT}_{1 \to 2} \cdot \text{CNOT}_{2 \to 3}$$
#
# **Why linear entanglement?**
# - Creates **nearest-neighbor correlations** — analogous to the local structure of
#   differential operators in the PDE.
# - $O(n_q)$ CNOT gates vs $O(n_q^2)$ for full connectivity — better
#   **expressivity-trainability tradeoff**.
# - Full or ring entanglement can accelerate **barren plateau** onset, where gradient
#   variance $\text{Var}[\partial_\theta \mathcal{L}] \propto 2^{-n_q}$ vanishes
#   exponentially with circuit depth.
#
# **Total quantum parameters**: $3 \times n_q \times L = 3 \times 4 \times 3 = 36$
#
# #### Measurement: Pauli-Z Expectation Values
#
# $$z_i = \langle \psi(\tilde{\mathbf{x}}, \boldsymbol{\theta}) | \hat{Z}_i | \psi(\tilde{\mathbf{x}}, \boldsymbol{\theta}) \rangle \in [-1, 1]$$
#
# **Why expectation values?**
# - Output dimension = $n_q$ (linear), vs $2^{n_q}$ for probability vectors
# - **Smooth, differentiable** functions of circuit parameters — essential for
#   gradient-based PDE optimization
# - Bounded output $\in [-1, 1]$ naturally matches downstream $\tanh$ activations
# - The expectation value has a **Fourier decomposition**:
#   $\langle Z_i \rangle = \sum_{\omega \in \Omega} c_\omega \, e^{i\omega\tilde{x}}$
#   where $|\Omega| \leq 2L + 1$ frequencies per encoding gate — meaning 4 qubits
#   with 3 layers can represent up to $\mathbf{28}$ distinct Fourier modes.

### [NEW COLAB CELL - CODE]
# %%
# ============================================================================
# PHASE 2, CELL 7: VQC & Hybrid QAPINN Implementation
# ============================================================================

def chebyshev_feature_map(x, n_features):
    """
    Chebyshev feature map: maps scalar x ∈ [0,1] to n_features Chebyshev
    polynomials T_k(2x - 1) for k = 0, ..., n_features-1.

    T_k(z) = cos(k · arccos(z))  for z ∈ [-1, 1]

    Returns: tensor of shape [batch, n_features]
    """
    # Map [0, 1] → [-1, 1]
    z = 2.0 * x - 1.0
    # Clamp to avoid NaN from arccos at boundaries
    z = torch.clamp(z, -1.0 + 1e-6, 1.0 - 1e-6)
    arccos_z = torch.arccos(z)
    features = []
    for k in range(n_features):
        features.append(torch.cos(k * arccos_z))
    return torch.cat(features, dim=1)  # [batch, n_features]


def create_quantum_circuit(n_qubits, n_layers):
    """
    Create a PennyLane QNode for the VQC:
      Encoding:     Angle embedding (RX + RY per qubit) from Chebyshev features
      Ansatz:       {RX, RY, RZ} rotations + CNOT ladder, repeated n_layers times
      Measurement:  ⟨Z_i⟩ for each qubit
    """
    dev = qml.device(QML_DEVICE, wires=n_qubits)

    @qml.qnode(dev, interface="torch", diff_method=QML_DIFF_METHOD)
    def circuit(inputs, weights):
        # ── Angle Encoding from Chebyshev features ──
        for i in range(n_qubits):
            qml.RX(inputs[i], wires=i)
            qml.RY(inputs[i], wires=i)

        # ── Variational Layers ──
        for layer in range(n_layers):
            # Single-qubit rotations (3 Euler angles each)
            for i in range(n_qubits):
                qml.RX(weights[layer, i, 0], wires=i)
                qml.RY(weights[layer, i, 1], wires=i)
                qml.RZ(weights[layer, i, 2], wires=i)

            # Entangling CNOT ladder (linear connectivity)
            for i in range(n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])

        # ── Measurement: ⟨Z_i⟩ ──
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    return circuit


class QuantumLayer(nn.Module):
    """
    Wraps a PennyLane VQC as a PyTorch module.

    Pipeline:
      x ∈ [0,1] → Chebyshev features [n_qubits] → Angle Encoding → VQC(θ) → ⟨Z_i⟩

    The Chebyshev map replaces a learned pre-processing layer — it is
    deterministic and provides an orthogonal polynomial basis for encoding.
    """
    def __init__(self, n_qubits, n_vqc_layers):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_vqc_layers = n_vqc_layers
        self.n_outputs = n_qubits

        # Trainable VQC parameters: [n_layers, n_qubits, 3]
        # Small initialization to avoid barren plateau at start
        self.weights = nn.Parameter(
            0.01 * torch.randn(n_vqc_layers, n_qubits, 3)
        )

        # Build the circuit
        self.circuit = create_quantum_circuit(n_qubits, n_vqc_layers)

    def forward(self, x):
        batch_size = x.shape[0]

        # Chebyshev feature map: [batch, 1] → [batch, n_qubits]
        features = chebyshev_feature_map(x, self.n_qubits)

        # Evaluate circuit per sample
        outputs = []
        for i in range(batch_size):
            out = self.circuit(features[i], self.weights)
            out = torch.stack(out)   # list of scalars → tensor [n_qubits]
            outputs.append(out)

        return torch.stack(outputs)  # [batch, n_qubits]


class QAPINN(nn.Module):
    """
    Quantum-Assisted Physics-Informed Neural Network for 1D problems.

    Architecture: [1] → [QuantumLayer(4 qubits)] → [32] → [32] → [1]

    The first hidden layer of the CPINN is replaced by a VQC.
    The remaining classical layers are identical to the CPINN.
    """
    def __init__(self, n_inputs=1, n_outputs=1, hidden_size=32,
                 n_qubits=4, n_vqc_layers=3):
        super().__init__()
        self.n_qubits = n_qubits

        # ── Quantum layer (replaces first hidden layer) ──
        self.quantum_layer = QuantumLayer(n_qubits, n_vqc_layers)
        q_out_dim = self.quantum_layer.n_outputs  # = n_qubits

        # ── Classical post-processing layers ──
        # Matches the remaining layers of the CPINN exactly
        self.classical_layers = nn.Sequential(
            nn.Linear(q_out_dim, hidden_size),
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
        """Total trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def count_quantum_parameters(self):
        """Trainable parameters in the quantum layer only."""
        return sum(p.numel() for p in self.quantum_layer.parameters()
                   if p.requires_grad)

    def count_classical_parameters(self):
        """Trainable parameters in the classical post-processing layers."""
        return sum(p.numel() for p in self.classical_layers.parameters()
                   if p.requires_grad)

    def get_layer_activations(self, x):
        """
        Extract activations at each layer for XAI analysis.

        Returns: list of numpy arrays
          [0] = quantum layer output (⟨Z_i⟩ values)
          [1], [2], ... = post-quantum classical tanh activations
        """
        activations = []
        # Quantum layer output
        q_out = self.quantum_layer(x)
        activations.append(q_out.detach().cpu().numpy())
        # Classical layers
        current = q_out
        for layer in self.classical_layers:
            current = layer(current)
            if isinstance(layer, nn.Tanh):
                activations.append(current.detach().cpu().numpy())
        return activations


# ── Instantiate and compare ──
qapinn = QAPINN(
    n_inputs=1, n_outputs=1,
    hidden_size=HIDDEN_SIZE,
    n_qubits=N_QUBITS,
    n_vqc_layers=N_VQC_LAYERS
).to(device)

print("✅ QAPINN Architecture")
print(f"   Qubits: {N_QUBITS} | VQC Layers: {N_VQC_LAYERS}")
print(f"   Total parameters:    {qapinn.count_parameters():,}")
print(f"   Quantum parameters:  {qapinn.count_quantum_parameters():,}")
print(f"   Classical parameters:{qapinn.count_classical_parameters():,}")

print(f"\n{'='*60}")
print(f"📊 PARAMETER COMPARISON")
print(f"{'='*60}")
print(f"   CPINN total:  {cpinn.count_parameters():,}")
print(f"   QAPINN total: {qapinn.count_parameters():,}")
reduction = (1.0 - qapinn.count_parameters() / cpinn.count_parameters()) * 100
print(f"   Reduction:    {reduction:+.1f}%")

# ── Memory footprint comparison ──
def get_model_memory_bytes(model):
    """Calculate model parameter memory in bytes."""
    param_bytes = sum(p.nelement() * p.element_size() for p in model.parameters())
    buffer_bytes = sum(b.nelement() * b.element_size() for b in model.buffers())
    return param_bytes + buffer_bytes

cpinn_mem = get_model_memory_bytes(cpinn)
qapinn_mem = get_model_memory_bytes(qapinn)
print(f"\n💾 Static Memory (model weights):")
print(f"   CPINN:  {cpinn_mem:,} bytes ({cpinn_mem / 1024:.2f} KB)")
print(f"   QAPINN: {qapinn_mem:,} bytes ({qapinn_mem / 1024:.2f} KB)")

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
# - **Gradient clipping**: max norm = 1.0 — critical for stabilizing quantum gradients,
#   which can exhibit higher variance than classical gradients due to the
#   parameter-shift rule or adjoint differentiation
#
# #### Metrics Tracked Per Epoch
#
# 1. **PDE Residual Error**:
#    $$\mathcal{L}_{\text{PDE}} = \frac{1}{N_r} \sum_{i=1}^{N_r} \left| \frac{d^2\hat{u}}{dx^2}\bigg|_{x_i} - f(x_i) \right|^2$$
#    This quantifies how well the network satisfies the governing Poisson equation.
#    In real CFD applications (where the exact solution is unknown), this is the
#    **only available metric** for solution quality.
#
# 2. **Relative $L^2$ Error** (evaluated on test grid every 50 epochs):
#    $$\epsilon_{L^2} = \frac{\| \hat{u} - u^* \|_2}{\| u^* \|_2} = \frac{\sqrt{\sum_i (\hat{u}_i - u^*_i)^2}}{\sqrt{\sum_i (u^*_i)^2}}$$
#    This is the standard numerical analysis error metric, invariant to solution scale.
#
# 3. **Training time**: Per-epoch via `time.perf_counter()` and cumulative total.
#
# 4. **Peak memory**: Via `tracemalloc` — measures the maximum memory allocated during
#    the entire training process, capturing optimizer state, intermediate activations,
#    and gradient buffers in addition to model parameters.
#
# 5. **Generalization performance**: Post-training evaluation on the extended domain
#    $[-0.2, 1.2]$, testing both interpolation accuracy and extrapolation behavior.
#
# #### Why These Metrics?
#
# | Metric | What it Measures | Practical Relevance |
# |--------|-----------------|---------------------|
# | PDE Residual | Physics satisfaction | Only metric available without exact solution |
# | Relative L² | Global solution accuracy | Standard FEM/FVM benchmark metric |
# | Training time | Computational cost | Critical for deployment feasibility |
# | Peak memory | Resource requirements | Constrains deployment on edge/quantum hardware |
# | Generalization | Domain transfer | Tests robustness beyond training distribution |

### [NEW COLAB CELL - CODE]
# %%
# ============================================================================
# PHASE 3, CELL 9: Training Loop with Comprehensive Metric Tracking
# ============================================================================

def compute_pde_residual_1d(model, x, f):
    """
    Compute the 1D Poisson PDE residual: d²û/dx² - f(x)

    Uses torch.autograd for exact second derivatives.
    The create_graph=True flag is essential — it allows backpropagation
    through the derivative computation itself (needed for training).
    """
    x = x.clone().requires_grad_(True)
    u = model(x)

    # First derivative du/dx
    u_x = grad(u, x, grad_outputs=torch.ones_like(u),
               create_graph=True, retain_graph=True)[0]

    # Second derivative d²u/dx²
    u_xx = grad(u_x, x, grad_outputs=torch.ones_like(u_x),
                create_graph=True, retain_graph=True)[0]

    # Residual: d²u/dx² - f should be zero
    residual = u_xx - f
    return residual


def train_model(model, train_data, epochs, lr, model_name="Model"):
    """
    Train a PINN model with comprehensive metric tracking.

    Returns:
        history (dict): All tracked metrics per epoch
        total_time (float): Total training wall-clock time in seconds
        peak_memory (int): Peak memory usage in bytes during training
    """
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=300, factor=0.5, min_lr=1e-6
    )

    # Prepare test data tensors for periodic L2 evaluation
    x_test_t = torch.tensor(x_test, dtype=torch.float32).unsqueeze(1).to(device)

    history = {
        'total_loss': [], 'pde_loss': [], 'bc_loss': [],
        'relative_l2': [], 'l2_epoch': [],
        'epoch_time': [], 'lr': [],
    }

    print(f"\n{'='*70}")
    print(f"🚀 Training {model_name} ({model.count_parameters():,} parameters)")
    print(f"{'='*70}")

    # Start memory tracking
    tracemalloc.start()

    total_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        optimizer.zero_grad()

        # ── PDE residual loss ──
        residual = compute_pde_residual_1d(
            model, train_data['x_int'], train_data['f_int']
        )
        pde_loss = torch.mean(residual ** 2)

        # ── Boundary condition loss ──
        u_pred_bc = model(train_data['x_bc'])
        bc_loss = torch.mean((u_pred_bc - train_data['u_bc']) ** 2)

        # ── Total weighted loss ──
        total_loss = LAMBDA_PDE * pde_loss + LAMBDA_BC * bc_loss

        # Backward pass with gradient clipping
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step(total_loss)

        epoch_time = time.perf_counter() - epoch_start

        # Record history
        history['total_loss'].append(total_loss.item())
        history['pde_loss'].append(pde_loss.item())
        history['bc_loss'].append(bc_loss.item())
        history['epoch_time'].append(epoch_time)
        history['lr'].append(optimizer.param_groups[0]['lr'])

        # ── Periodic L2 evaluation (every 50 epochs) ──
        if epoch % 50 == 0 or epoch == 1:
            model.eval()
            with torch.no_grad():
                u_pred_eval = model(x_test_t).cpu().numpy().flatten()
            l2_rel = np.sqrt(np.sum((u_pred_eval - u_exact_test) ** 2)) / \
                     np.sqrt(np.sum(u_exact_test ** 2) + 1e-10)
            history['relative_l2'].append(l2_rel)
            history['l2_epoch'].append(epoch)

        # ── Print progress ──
        if epoch % max(1, epochs // 6) == 0 or epoch == 1:
            elapsed = time.perf_counter() - total_start
            l2_str = f"{history['relative_l2'][-1]:.6f}" if history['relative_l2'] else "N/A"
            print(f"  Epoch {epoch:5d}/{epochs} │ Loss: {total_loss.item():.3e} │ "
                  f"PDE: {pde_loss.item():.3e} │ BC: {bc_loss.item():.3e} │ "
                  f"L²: {l2_str} │ LR: {optimizer.param_groups[0]['lr']:.1e} │ "
                  f"{elapsed:.1f}s")

    total_time = time.perf_counter() - total_start

    # Capture peak memory
    _, peak_memory = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    avg_epoch_time = np.mean(history['epoch_time'])
    print(f"  ✅ Done in {total_time:.1f}s  (avg {avg_epoch_time*1000:.1f} ms/epoch)")
    print(f"  📈 Peak memory: {peak_memory / (1024**2):.2f} MB")

    return history, total_time, peak_memory


# ══════════════════════════════════════════════════════════════════════════════
# TRAIN BOTH MODELS
# ══════════════════════════════════════════════════════════════════════════════

# ── Train CPINN ──
torch.manual_seed(SEED)
np.random.seed(SEED)
cpinn = ClassicalPINN(
    n_inputs=1, n_outputs=1, hidden_size=HIDDEN_SIZE, n_hidden=3
).to(device)

cpinn_history, cpinn_time, cpinn_peak_mem = train_model(
    cpinn, train_data, EPOCHS, LR, "CPINN"
)

# ── Train QAPINN ──
torch.manual_seed(SEED)
np.random.seed(SEED)
qapinn = QAPINN(
    n_inputs=1, n_outputs=1, hidden_size=HIDDEN_SIZE,
    n_qubits=N_QUBITS, n_vqc_layers=N_VQC_LAYERS
).to(device)

qapinn_history, qapinn_time, qapinn_peak_mem = train_model(
    qapinn, train_data, EPOCHS, LR, "QAPINN"
)


# ══════════════════════════════════════════════════════════════════════════════
# POST-TRAINING EVALUATION
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_model_1d(model, x_np, u_exact_np, name="Model"):
    """
    Evaluate a model on a 1D grid.
    Returns: predictions, relative_L2, MAE, max_error
    """
    model.eval()
    x_t = torch.tensor(x_np, dtype=torch.float32).unsqueeze(1).to(device)
    with torch.no_grad():
        u_pred = model(x_t).cpu().numpy().flatten()
    l2_rel = np.sqrt(np.sum((u_pred - u_exact_np) ** 2)) / \
             np.sqrt(np.sum(u_exact_np ** 2) + 1e-10)
    mae = np.mean(np.abs(u_pred - u_exact_np))
    max_err = np.max(np.abs(u_pred - u_exact_np))
    return u_pred, l2_rel, mae, max_err


# Test grid evaluation
cpinn_pred, cpinn_l2, cpinn_mae, cpinn_maxerr = evaluate_model_1d(
    cpinn, x_test, u_exact_test, "CPINN"
)
qapinn_pred, qapinn_l2, qapinn_mae, qapinn_maxerr = evaluate_model_1d(
    qapinn, x_test, u_exact_test, "QAPINN"
)

# Generalization evaluation (extended domain)
cpinn_gen_pred, cpinn_gen_l2, cpinn_gen_mae, cpinn_gen_maxerr = evaluate_model_1d(
    cpinn, x_gen, u_exact_gen, "CPINN-gen"
)
qapinn_gen_pred, qapinn_gen_l2, qapinn_gen_mae, qapinn_gen_maxerr = evaluate_model_1d(
    qapinn, x_gen, u_exact_gen, "QAPINN-gen"
)

# Recompute static memory for final models
cpinn_mem = get_model_memory_bytes(cpinn)
qapinn_mem = get_model_memory_bytes(qapinn)
reduction = (1.0 - qapinn.count_parameters() / cpinn.count_parameters()) * 100

# ── Print comprehensive metrics table ──
print("\n" + "=" * 85)
print("📊 COMPREHENSIVE METRICS COMPARISON")
print("=" * 85)
print(f"{'Metric':<40} {'CPINN':<22} {'QAPINN':<22}")
print("-" * 85)
print(f"{'Trainable Parameters':<40} {cpinn.count_parameters():<22,} {qapinn.count_parameters():<22,}")
print(f"{'  ↳ Quantum Parameters':<40} {'N/A':<22} {qapinn.count_quantum_parameters():<22,}")
print(f"{'  ↳ Classical Parameters':<40} {cpinn.count_parameters():<22,} {qapinn.count_classical_parameters():<22,}")
print(f"{'Parameter Reduction':<40} {'baseline':<22} {f'{reduction:+.1f}%':<22}")
print(f"{'Static Memory (bytes)':<40} {cpinn_mem:<22,} {qapinn_mem:<22,}")
print(f"{'Peak Training Memory (MB)':<40} {cpinn_peak_mem/(1024**2):<22.2f} {qapinn_peak_mem/(1024**2):<22.2f}")
print("-" * 85)
print(f"{'Final Total Loss':<40} {cpinn_history['total_loss'][-1]:<22.6e} {qapinn_history['total_loss'][-1]:<22.6e}")
print(f"{'Final PDE Residual':<40} {cpinn_history['pde_loss'][-1]:<22.6e} {qapinn_history['pde_loss'][-1]:<22.6e}")
print(f"{'Final BC Loss':<40} {cpinn_history['bc_loss'][-1]:<22.6e} {qapinn_history['bc_loss'][-1]:<22.6e}")
print("-" * 85)
print(f"{'Relative L² Error (test)':<40} {cpinn_l2:<22.8f} {qapinn_l2:<22.8f}")
print(f"{'Mean Absolute Error (test)':<40} {cpinn_mae:<22.8f} {qapinn_mae:<22.8f}")
print(f"{'Max Absolute Error (test)':<40} {cpinn_maxerr:<22.8f} {qapinn_maxerr:<22.8f}")
print("-" * 85)
print(f"{'Relative L² Error (generalization)':<40} {cpinn_gen_l2:<22.8f} {qapinn_gen_l2:<22.8f}")
print(f"{'MAE (generalization)':<40} {cpinn_gen_mae:<22.8f} {qapinn_gen_mae:<22.8f}")
print(f"{'Max Error (generalization)':<40} {cpinn_gen_maxerr:<22.8f} {qapinn_gen_maxerr:<22.8f}")
print("-" * 85)
print(f"{'Total Training Time (s)':<40} {cpinn_time:<22.2f} {qapinn_time:<22.2f}")
print(f"{'Avg Epoch Time (ms)':<40} {np.mean(cpinn_history['epoch_time'])*1000:<22.2f} {np.mean(qapinn_history['epoch_time'])*1000:<22.2f}")
print(f"{'Speedup Ratio (CPINN/QAPINN)':<40} {'1.00x':<22} {f'{cpinn_time/qapinn_time:.2f}x':<22}")
print("=" * 85)

### [NEW COLAB CELL - MARKDOWN]
# %% [markdown]
# ---
# ## Phase 4: Comparative XAI & Visualizations
#
# ### Cell 10: Explainable AI (XAI) Techniques
#
# We use three complementary XAI techniques to demonstrate how the introduction of
# the quantum layer **fundamentally alters** the classical learning process:
#
# #### 1. Feature Map / Neuron Activation Analysis
#
# We extract the **activations** (outputs) of individual neurons at each layer and
# visualize them as functions of the spatial coordinate $x$. This reveals:
# - **CPINN Layer 1**: Classical neurons learn smooth, monotonic features (due to
#   $\tanh(wx + b)$ with scalar input). Each neuron is essentially a shifted, scaled
#   sigmoid — limited in frequency content.
# - **QAPINN Quantum Layer**: The $\langle Z_i \rangle$ expectation values are
#   **trigonometric functions** of the Chebyshev-encoded input, exhibiting rich
#   oscillatory structure. This is the quantum advantage in feature space — the VQC
#   naturally produces multi-frequency features from a single input dimension.
#
# #### 2. Activation Distribution Analysis
#
# By comparing the **statistical distribution** of activation values in the post-quantum
# layer (QAPINN) vs. the equivalent second classical layer (CPINN), we can assess:
# - **Diversity**: Are the neurons utilizing their full dynamic range, or are many
#   saturated near $\pm 1$ (dead neurons)?
# - **Information content**: Higher entropy in the activation distribution suggests
#   richer feature representations.
#
# #### 3. Per-Neuron Variance Analysis
#
# The **variance** of each neuron's activation across the spatial domain measures
# how much that neuron's output **changes** with $x$. A neuron with near-zero variance
# is effectively constant — contributing no spatial information. We compare:
# - How many neurons are "active" (high variance) in CPINN vs QAPINN
# - Whether the quantum layer produces more uniformly active features
#
# #### Why These Techniques?
#
# Traditional XAI methods (SHAP, LIME, attention maps) are designed for classification
# and tabular data. For PINNs solving PDEs:
# - The "input" is a spatial coordinate, not a feature vector
# - The "output" is a continuous field, not a class probability
# - **The physics is encoded in the loss, not the data**
#
# Therefore, **activation analysis** is the most physically meaningful XAI approach:
# it directly reveals how each layer transforms the spatial coordinate into increasingly
# refined representations of the PDE solution.

### [NEW COLAB CELL - CODE]
# %%
# ============================================================================
# PHASE 4, CELL 11: Comprehensive Comparative Visualizations
# ============================================================================

# Color scheme
C_CPINN  = '#1976D2'   # Material Blue
C_QAPINN = '#E64A19'   # Material Deep Orange
C_EXACT  = '#2E2E2E'   # Near-black


# ══════════════════════════════════════════════════════════════════════════════
# VISUALIZATION 1: Loss & Error Curves
# ══════════════════════════════════════════════════════════════════════════════
print("📊 Generating Visualization 1: Loss & Error Curves")

fig, axes = plt.subplots(1, 3, figsize=(22, 6))
fig.suptitle("Training Dynamics: CPINN vs QAPINN",
             fontsize=18, fontweight='bold', y=1.02)

# ── Total Loss ──
ax = axes[0]
ax.semilogy(cpinn_history['total_loss'], color=C_CPINN,
            alpha=0.7, linewidth=1, label='CPINN')
ax.semilogy(qapinn_history['total_loss'], color=C_QAPINN,
            alpha=0.7, linewidth=1, label='QAPINN')
ax.set_title('Total Loss $\\mathcal{L}(\\theta)$', fontsize=14)
ax.set_xlabel('Epoch')
ax.set_ylabel('Loss (log scale)')
ax.legend(fontsize=12)
ax.grid(True, alpha=0.3)

# ── PDE Residual Loss ──
ax = axes[1]
ax.semilogy(cpinn_history['pde_loss'], color=C_CPINN,
            alpha=0.7, linewidth=1, label='CPINN')
ax.semilogy(qapinn_history['pde_loss'], color=C_QAPINN,
            alpha=0.7, linewidth=1, label='QAPINN')
ax.set_title('PDE Residual $\\mathcal{L}_{\\mathrm{PDE}}$', fontsize=14)
ax.set_xlabel('Epoch')
ax.set_ylabel('PDE Loss (log scale)')
ax.legend(fontsize=12)
ax.grid(True, alpha=0.3)

# ── Relative L² Error ──
ax = axes[2]
ax.semilogy(cpinn_history['l2_epoch'], cpinn_history['relative_l2'],
            'o-', color=C_CPINN, markersize=3, linewidth=2, label='CPINN')
ax.semilogy(qapinn_history['l2_epoch'], qapinn_history['relative_l2'],
            's-', color=C_QAPINN, markersize=3, linewidth=2, label='QAPINN')
ax.set_title('Relative $L^2$ Error (test grid)', fontsize=14)
ax.set_xlabel('Epoch')
ax.set_ylabel('$\\epsilon_{L^2}$')
ax.legend(fontsize=12)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('viz1_loss_curves.png', dpi=150, bbox_inches='tight')
plt.show()


# ══════════════════════════════════════════════════════════════════════════════
# VISUALIZATION 2: Prediction vs Ground Truth
# ══════════════════════════════════════════════════════════════════════════════
print("📊 Generating Visualization 2: Prediction vs Ground Truth")

fig, axes = plt.subplots(1, 3, figsize=(22, 6))
fig.suptitle("1D Poisson Solution: Exact vs Predictions",
             fontsize=18, fontweight='bold', y=1.02)

# ── Solution comparison ──
ax = axes[0]
ax.plot(x_test, u_exact_test, 'k-', linewidth=3, label='Exact $u^*(x)$', zorder=3)
ax.plot(x_test, cpinn_pred, '--', color=C_CPINN, linewidth=2.2,
        label=f'CPINN (L²={cpinn_l2:.2e})', zorder=2)
ax.plot(x_test, qapinn_pred, '-.', color=C_QAPINN, linewidth=2.2,
        label=f'QAPINN (L²={qapinn_l2:.2e})', zorder=2)
ax.set_title('Predicted vs Exact Solution', fontsize=14)
ax.set_xlabel('$x$')
ax.set_ylabel('$u(x)$')
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)

# ── Absolute Error Distribution ──
ax = axes[1]
cpinn_error = np.abs(cpinn_pred - u_exact_test)
qapinn_error = np.abs(qapinn_pred - u_exact_test)
ax.fill_between(x_test, cpinn_error, alpha=0.3, color=C_CPINN, label='CPINN')
ax.plot(x_test, cpinn_error, color=C_CPINN, linewidth=1.5)
ax.fill_between(x_test, qapinn_error, alpha=0.3, color=C_QAPINN, label='QAPINN')
ax.plot(x_test, qapinn_error, color=C_QAPINN, linewidth=1.5)
ax.set_title('Absolute Error $|\\hat{u}(x) - u^*(x)|$', fontsize=14)
ax.set_xlabel('$x$')
ax.set_ylabel('Absolute Error')
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)
ax.set_yscale('log')

# ── Pointwise error ratio ──
ax = axes[2]
error_ratio = (qapinn_error + 1e-15) / (cpinn_error + 1e-15)
ax.plot(x_test, error_ratio, color='purple', linewidth=2)
ax.axhline(y=1.0, color='gray', linestyle='--', linewidth=1, alpha=0.7)
ax.fill_between(x_test, error_ratio, 1.0,
                where=(error_ratio < 1.0), alpha=0.2, color='green',
                label='QAPINN better')
ax.fill_between(x_test, error_ratio, 1.0,
                where=(error_ratio > 1.0), alpha=0.2, color='red',
                label='CPINN better')
ax.set_title('Error Ratio (QAPINN / CPINN)', fontsize=14)
ax.set_xlabel('$x$')
ax.set_ylabel('Error Ratio')
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)
ax.set_yscale('log')

plt.tight_layout()
plt.savefig('viz2_prediction_vs_truth.png', dpi=150, bbox_inches='tight')
plt.show()


# ══════════════════════════════════════════════════════════════════════════════
# VISUALIZATION 3: Generalization on Extended Domain
# ══════════════════════════════════════════════════════════════════════════════
print("📊 Generating Visualization 3: Generalization Performance")

fig, axes = plt.subplots(1, 3, figsize=(22, 6))
fig.suptitle("Generalization: Extended Domain $[-0.2,\\, 1.2]$",
             fontsize=18, fontweight='bold', y=1.02)

# ── Predictions on extended domain ──
ax = axes[0]
ax.plot(x_gen, u_exact_gen, 'k-', linewidth=3, label='Exact', zorder=3)
ax.plot(x_gen, cpinn_gen_pred, '--', color=C_CPINN, linewidth=2,
        label=f'CPINN (L²={cpinn_gen_l2:.2e})')
ax.plot(x_gen, qapinn_gen_pred, '-.', color=C_QAPINN, linewidth=2,
        label=f'QAPINN (L²={qapinn_gen_l2:.2e})')
ax.axvline(x=0.0, color='gray', linestyle=':', alpha=0.5)
ax.axvline(x=1.0, color='gray', linestyle=':', alpha=0.5)
ax.axvspan(-0.2, 0.0, alpha=0.08, color='red', label='Extrapolation zone')
ax.axvspan(1.0, 1.2, alpha=0.08, color='red')
ax.set_title('Solution on Extended Domain', fontsize=14)
ax.set_xlabel('$x$')
ax.set_ylabel('$u(x)$')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)

# ── Error on extended domain ──
ax = axes[1]
cpinn_gen_error = np.abs(cpinn_gen_pred - u_exact_gen)
qapinn_gen_error = np.abs(qapinn_gen_pred - u_exact_gen)
ax.plot(x_gen, cpinn_gen_error, color=C_CPINN, linewidth=1.5, label='CPINN')
ax.plot(x_gen, qapinn_gen_error, color=C_QAPINN, linewidth=1.5, label='QAPINN')
ax.axvline(x=0.0, color='gray', linestyle=':', alpha=0.5)
ax.axvline(x=1.0, color='gray', linestyle=':', alpha=0.5)
ax.axvspan(-0.2, 0.0, alpha=0.08, color='red')
ax.axvspan(1.0, 1.2, alpha=0.08, color='red')
ax.set_title('Absolute Error (extended domain)', fontsize=14)
ax.set_xlabel('$x$')
ax.set_ylabel('$|\\hat{u} - u^*|$')
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)
ax.set_yscale('log')

# ── Bar chart: test vs generalization metrics ──
ax = axes[2]
metric_names = ['Rel. L²\n(test)', 'Rel. L²\n(gen)', 'MAE\n(test)', 'MAE\n(gen)']
cpinn_vals = [cpinn_l2, cpinn_gen_l2, cpinn_mae, cpinn_gen_mae]
qapinn_vals = [qapinn_l2, qapinn_gen_l2, qapinn_mae, qapinn_gen_mae]
x_pos = np.arange(len(metric_names))

bars1 = ax.bar(x_pos - 0.18, cpinn_vals, 0.35, label='CPINN',
               color=C_CPINN, alpha=0.85)
bars2 = ax.bar(x_pos + 0.18, qapinn_vals, 0.35, label='QAPINN',
               color=C_QAPINN, alpha=0.85)
ax.set_xticks(x_pos)
ax.set_xticklabels(metric_names, fontsize=10)
ax.set_ylabel('Error')
ax.set_title('Test vs Generalization Metrics', fontsize=14)
ax.legend(fontsize=11)
ax.set_yscale('log')
ax.grid(True, alpha=0.3, axis='y')

# Annotate bars
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2., height * 1.15,
                f'{height:.1e}', ha='center', va='bottom', fontsize=7, rotation=45)

plt.tight_layout()
plt.savefig('viz3_generalization.png', dpi=150, bbox_inches='tight')
plt.show()


# ══════════════════════════════════════════════════════════════════════════════
# VISUALIZATION 4: Explainability / Feature Analysis (XAI)
# ══════════════════════════════════════════════════════════════════════════════
print("📊 Generating Visualization 4: Feature Analysis (XAI)")

# Generate a structured 1D sweep for activation analysis
n_xai = 300
x_sweep = np.linspace(0.0, 1.0, n_xai)
inp_xai = torch.tensor(x_sweep, dtype=torch.float32).unsqueeze(1).to(device)

cpinn.eval()
qapinn.eval()
cpinn_acts = cpinn.get_layer_activations(inp_xai)
qapinn_acts = qapinn.get_layer_activations(inp_xai)

fig = plt.figure(figsize=(24, 18))
fig.suptitle("Explainable AI: How the Quantum Layer Changes Feature Extraction",
             fontsize=18, fontweight='bold', y=0.98)

gs = gridspec.GridSpec(3, 4, hspace=0.45, wspace=0.35)

# ── Row 1: Individual neuron activation traces ──

# CPINN Layer 1 (first hidden layer)
ax = fig.add_subplot(gs[0, 0:2])
act_c1 = cpinn_acts[0]  # [300, 32]
for neuron in range(min(16, act_c1.shape[1])):
    ax.plot(x_sweep, act_c1[:, neuron], alpha=0.6, linewidth=1.2)
ax.set_title(f'CPINN — Layer 1 Activations\n'
             f'(first hidden, {act_c1.shape[1]} neurons, showing 16)',
             fontsize=12)
ax.set_xlabel('$x$')
ax.set_ylabel('$\\tanh(w_i x + b_i)$')
ax.grid(True, alpha=0.3)
ax.text(0.02, 0.95, 'Classical neurons:\nmonotonic sigmoids',
        transform=ax.transAxes, fontsize=9, va='top',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

# QAPINN Quantum Layer output
ax = fig.add_subplot(gs[0, 2:4])
act_q = qapinn_acts[0]  # [300, 4]
qubit_colors = ['#E91E63', '#9C27B0', '#3F51B5', '#009688']
for qubit in range(act_q.shape[1]):
    ax.plot(x_sweep, act_q[:, qubit], linewidth=2.5, color=qubit_colors[qubit],
            label=f'Qubit {qubit}: $\\langle Z_{qubit}\\rangle$')
ax.set_title(f'QAPINN — Quantum Layer Output\n'
             f'({act_q.shape[1]} qubits, Chebyshev encoding)',
             fontsize=12)
ax.set_xlabel('$x$')
ax.set_ylabel('$\\langle Z_i \\rangle$')
ax.legend(fontsize=9, loc='upper right')
ax.grid(True, alpha=0.3)
ax.set_ylim(-1.15, 1.15)
ax.text(0.02, 0.05, 'Quantum outputs:\nrich oscillatory structure',
        transform=ax.transAxes, fontsize=9, va='bottom',
        bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.5))


# ── Row 2: Activation heatmaps (layer AFTER first / quantum) ──

# CPINN Layer 2 (second hidden layer — equivalent position to post-quantum)
ax = fig.add_subplot(gs[1, 0:2])
if len(cpinn_acts) > 1:
    act_c2 = cpinn_acts[1]  # [300, 32]
    im = ax.imshow(act_c2.T, aspect='auto', cmap='RdBu_r',
                   extent=[0, 1, 0, act_c2.shape[1]], origin='lower',
                   vmin=-1, vmax=1)
    plt.colorbar(im, ax=ax, shrink=0.85, label='Activation')
    ax.set_title(f'CPINN — Layer 2 Activation Heatmap\n'
                 f'(equivalent to post-quantum, {act_c2.shape[1]} neurons)',
                 fontsize=12)
ax.set_xlabel('$x$')
ax.set_ylabel('Neuron Index')

# QAPINN post-quantum layer (first classical hidden after VQC)
ax = fig.add_subplot(gs[1, 2:4])
if len(qapinn_acts) > 1:
    act_q2 = qapinn_acts[1]  # [300, 32]
    im = ax.imshow(act_q2.T, aspect='auto', cmap='RdBu_r',
                   extent=[0, 1, 0, act_q2.shape[1]], origin='lower',
                   vmin=-1, vmax=1)
    plt.colorbar(im, ax=ax, shrink=0.85, label='Activation')
    ax.set_title(f'QAPINN — Post-Quantum Layer Heatmap\n'
                 f'(layer after VQC, {act_q2.shape[1]} neurons)',
                 fontsize=12)
ax.set_xlabel('$x$')
ax.set_ylabel('Neuron Index')


# ── Row 3: Statistical analysis of activations ──

# Activation value distribution (histogram)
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

# Per-neuron variance comparison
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

    # Annotate mean variance
    ax.axhline(y=np.mean(cpinn_var), color=C_CPINN, linestyle='--',
               alpha=0.6, linewidth=1)
    ax.axhline(y=np.mean(qapinn_var), color=C_QAPINN, linestyle='--',
               alpha=0.6, linewidth=1)

ax.set_title('Per-Neuron Activation Variance\n'
             '(higher = more spatially diverse features)', fontsize=12)
ax.set_xlabel('Neuron Index')
ax.set_ylabel('Variance')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)

plt.savefig('viz4_feature_analysis_xai.png', dpi=150, bbox_inches='tight')
plt.show()


# ══════════════════════════════════════════════════════════════════════════════
# VISUALIZATION 5: Comprehensive Summary Dashboard
# ══════════════════════════════════════════════════════════════════════════════
print("📊 Generating Visualization 5: Summary Dashboard")

fig = plt.figure(figsize=(22, 14))
fig.suptitle("BQP-WISER Challenge — CPINN vs QAPINN Comprehensive Dashboard\n"
             "1D Poisson Equation: $\\frac{d^2u}{dx^2} = -\\pi^2 \\sin(\\pi x)$",
             fontsize=18, fontweight='bold')

gs = gridspec.GridSpec(2, 3, hspace=0.35, wspace=0.35)

# ── Panel 1: Parameter & Memory Comparison ──
ax = fig.add_subplot(gs[0, 0])
categories = ['Total\nParams', 'Static Mem.\n(KB)', 'Peak Mem.\n(MB)']
cpinn_bar = [cpinn.count_parameters(), cpinn_mem / 1024, cpinn_peak_mem / (1024**2)]
qapinn_bar = [qapinn.count_parameters(), qapinn_mem / 1024, qapinn_peak_mem / (1024**2)]
x_p = np.arange(len(categories))
b1 = ax.bar(x_p - 0.18, cpinn_bar, 0.35, label='CPINN', color=C_CPINN, alpha=0.85)
b2 = ax.bar(x_p + 0.18, qapinn_bar, 0.35, label='QAPINN', color=C_QAPINN, alpha=0.85)
ax.set_xticks(x_p)
ax.set_xticklabels(categories, fontsize=10)
ax.set_title('Parameter & Memory Efficiency', fontsize=13)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3, axis='y')
for i, (cv, qv) in enumerate(zip(cpinn_bar, qapinn_bar)):
    ax.text(i - 0.18, cv, f'{cv:.0f}', ha='center', va='bottom', fontsize=8)
    ax.text(i + 0.18, qv, f'{qv:.0f}', ha='center', va='bottom', fontsize=8)

# ── Panel 2: Training Time ──
ax = fig.add_subplot(gs[0, 1])
bars = ax.bar(['CPINN', 'QAPINN'], [cpinn_time, qapinn_time],
              color=[C_CPINN, C_QAPINN], alpha=0.85, width=0.5)
ax.set_title('Total Training Time', fontsize=13)
ax.set_ylabel('Time (seconds)')
ax.grid(True, alpha=0.3, axis='y')
for bar in bars:
    ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height(),
            f'{bar.get_height():.1f}s', ha='center', va='bottom', fontsize=12)

# ── Panel 3: Per-Epoch Time Distribution ──
ax = fig.add_subplot(gs[0, 2])
ax.hist(np.array(cpinn_history['epoch_time']) * 1000, bins=50, alpha=0.6,
        color=C_CPINN,
        label=f'CPINN (avg {np.mean(cpinn_history["epoch_time"])*1000:.1f} ms)')
ax.hist(np.array(qapinn_history['epoch_time']) * 1000, bins=50, alpha=0.6,
        color=C_QAPINN,
        label=f'QAPINN (avg {np.mean(qapinn_history["epoch_time"])*1000:.1f} ms)')
ax.set_title('Per-Epoch Time Distribution', fontsize=13)
ax.set_xlabel('Time per epoch (ms)')
ax.set_ylabel('Count')
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

# ── Panel 4: Overlaid Loss Convergence ──
ax = fig.add_subplot(gs[1, 0])
ax.semilogy(cpinn_history['total_loss'], color=C_CPINN,
            alpha=0.7, linewidth=1, label='CPINN')
ax.semilogy(qapinn_history['total_loss'], color=C_QAPINN,
            alpha=0.7, linewidth=1, label='QAPINN')
ax.set_title('Loss Convergence', fontsize=13)
ax.set_xlabel('Epoch')
ax.set_ylabel('Total Loss')
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)

# ── Panel 5: Solution Overlay ──
ax = fig.add_subplot(gs[1, 1])
ax.plot(x_test, u_exact_test, 'k-', linewidth=3, label='Exact', zorder=3)
ax.plot(x_test, cpinn_pred, '--', color=C_CPINN, linewidth=2, label='CPINN')
ax.plot(x_test, qapinn_pred, '-.', color=C_QAPINN, linewidth=2, label='QAPINN')
ax.set_title('Solution Comparison', fontsize=13)
ax.set_xlabel('$x$')
ax.set_ylabel('$u(x)$')
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)

# ── Panel 6: Normalized Metric Comparison ──
ax = fig.add_subplot(gs[1, 2])
summary_labels = ['L² (test)', 'L² (gen)', 'MAE', 'Max Err', '1/Time\n(higher=faster)']
cpinn_summary = [cpinn_l2, cpinn_gen_l2, cpinn_mae, cpinn_maxerr, 1.0 / cpinn_time]
qapinn_summary = [qapinn_l2, qapinn_gen_l2, qapinn_mae, qapinn_maxerr, 1.0 / qapinn_time]
# Normalize to max per metric
max_vals = [max(c, q, 1e-15) for c, q in zip(cpinn_summary, qapinn_summary)]
cpinn_norm = [c / m for c, m in zip(cpinn_summary, max_vals)]
qapinn_norm = [q / m for q, m in zip(qapinn_summary, max_vals)]
x_rad = np.arange(len(summary_labels))
ax.bar(x_rad - 0.18, cpinn_norm, 0.35, label='CPINN', color=C_CPINN, alpha=0.85)
ax.bar(x_rad + 0.18, qapinn_norm, 0.35, label='QAPINN', color=C_QAPINN, alpha=0.85)
ax.set_xticks(x_rad)
ax.set_xticklabels(summary_labels, fontsize=9)
ax.set_ylabel('Normalized (lower=better for errors)')
ax.set_title('Normalized Metric Comparison', fontsize=13)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3, axis='y')

plt.savefig('viz5_summary_dashboard.png', dpi=150, bbox_inches='tight')
plt.show()


# ══════════════════════════════════════════════════════════════════════════════
# FINAL SUMMARY
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 85)
print("🏆 EXECUTION COMPLETE — ALL VISUALIZATIONS GENERATED")
print("=" * 85)
print(f"""
📁 Output files:
   • viz1_loss_curves.png              — Overlaid training & PDE residual losses
   • viz2_prediction_vs_truth.png      — Solution comparison & error distribution
   • viz3_generalization.png           — Extended domain [-0.2, 1.2] performance
   • viz4_feature_analysis_xai.png     — XAI: activation maps & feature distributions
   • viz5_summary_dashboard.png        — Comprehensive comparison dashboard

📊 Key Results:
   CPINN  — L²: {cpinn_l2:.6e}, Params: {cpinn.count_parameters():,}, Time: {cpinn_time:.1f}s
   QAPINN — L²: {qapinn_l2:.6e}, Params: {qapinn.count_parameters():,}, Time: {qapinn_time:.1f}s
   Parameter reduction: {reduction:+.1f}%
   Peak memory: CPINN={cpinn_peak_mem/(1024**2):.1f} MB, QAPINN={qapinn_peak_mem/(1024**2):.1f} MB
""")
