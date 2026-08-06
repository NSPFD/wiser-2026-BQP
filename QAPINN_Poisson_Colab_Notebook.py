### [NEW COLAB CELL - MARKDOWN]
# %% [markdown]
# # 🔬 Quantum-Assisted PINNs for the 2D Poisson Equation: A Rigorous Comparative Study
#
# **BQP-WISER Global Quantum+AI Challenge 2026**
#
# ---
#
# ## Phase 1, Cell 1: Mathematical Formulation
#
# ### 1.1 The 2D Poisson Equation
#
# The Poisson equation is a fundamental elliptic PDE that arises as the **pressure-correction step**
# in incompressible Navier-Stokes solvers (e.g., Chorin's projection method). Solving:
#
# $$\nabla^2 p = f \quad \Longleftrightarrow \quad \frac{\partial^2 u}{\partial x^2} + \frac{\partial^2 u}{\partial y^2} = f(x, y)$$
#
# is the computational bottleneck consuming **70–80 %** of CFD wall-clock time. Any acceleration
# here directly translates to faster fluid simulations.
#
# **Our benchmark problem.** We solve:
#
# $$\frac{\partial^2 u}{\partial x^2} + \frac{\partial^2 u}{\partial y^2} = -2\pi^2 \sin(\pi x)\sin(\pi y), \quad (x,y) \in \Omega = [0,1]^2$$
#
# with **homogeneous Dirichlet boundary conditions**:
#
# $$u(x, y) = 0 \quad \text{on} \quad \partial\Omega$$
#
# The **exact analytical solution** is:
#
# $$u^*(x, y) = \sin(\pi x)\sin(\pi y)$$
#
# This can be verified by direct substitution:
# - $\frac{\partial^2}{\partial x^2}\sin(\pi x)\sin(\pi y) = -\pi^2 \sin(\pi x)\sin(\pi y)$
# - $\frac{\partial^2}{\partial y^2}\sin(\pi x)\sin(\pi y) = -\pi^2 \sin(\pi x)\sin(\pi y)$
# - Sum $= -2\pi^2 \sin(\pi x)\sin(\pi y) = f(x,y)$ ✓
#
# ### 1.2 PINN Loss Function Formulation
#
# A Physics-Informed Neural Network $\hat{u}_\theta(x, y)$ parameterized by $\theta$ is trained by
# minimizing a composite loss that encodes **both** the physics (PDE) and the data (boundary conditions):
#
# $$\mathcal{L}(\theta) = \underbrace{\lambda_{\text{PDE}} \cdot \mathcal{L}_{\text{PDE}}(\theta)}_{\text{Physics residual}} + \underbrace{\lambda_{\text{BC}} \cdot \mathcal{L}_{\text{BC}}(\theta)}_{\text{Boundary data}}$$
#
# where:
#
# **PDE Residual Loss** — enforces the governing equation at $N_r$ interior collocation points:
#
# $$\mathcal{L}_{\text{PDE}}(\theta) = \frac{1}{N_r} \sum_{i=1}^{N_r} \left| \frac{\partial^2 \hat{u}_\theta}{\partial x^2}\bigg|_{(x_i, y_i)} + \frac{\partial^2 \hat{u}_\theta}{\partial y^2}\bigg|_{(x_i, y_i)} - f(x_i, y_i) \right|^2$$
#
# The second-order derivatives $\frac{\partial^2 \hat{u}}{\partial x^2}$ are computed **exactly** via
# automatic differentiation (torch.autograd), not finite differences — a key advantage of PINNs.
#
# **Boundary Condition Loss** — enforces Dirichlet BCs at $N_b$ boundary points:
#
# $$\mathcal{L}_{\text{BC}}(\theta) = \frac{1}{N_b} \sum_{j=1}^{N_b} \left| \hat{u}_\theta(x_j, y_j) - 0 \right|^2$$
#
# ### 1.3 Why This Formulation Matters for Learning Dynamics
#
# The interplay between $\lambda_{\text{PDE}}$ and $\lambda_{\text{BC}}$ governs the **learning dynamics**:
# - Too large $\lambda_{\text{BC}}$: the network satisfies boundaries but ignores interior physics.
# - Too large $\lambda_{\text{PDE}}$: the network may find a solution to the PDE that violates boundaries.
#
# We use $\lambda_{\text{PDE}} = 1.0$ and $\lambda_{\text{BC}} = 10.0$ to enforce hard boundary satisfaction
# early in training, then let PDE residual minimization refine the interior solution — a strategy
# validated in [Raissi et al., 2019] and subsequent PINN literature.

### [NEW COLAB CELL - CODE]
# %%
# ============================================================================
# PHASE 1, CELL 2: Library Imports & Environment Setup
# ============================================================================

# ── Install required packages (Colab) ──
!pip install pennylane -q
!pip install pennylane-lightning -q
!pip install torch -q
!pip install matplotlib -q
!pip install seaborn -q

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.autograd import grad
import pennylane as qml
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib import cm
import seaborn as sns
import time
import warnings
import tracemalloc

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

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🖥️  Device: {device}")
if device.type == 'cuda':
    print(f"   GPU: {torch.cuda.get_device_name(0)}")

# Reproducibility
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# ── Global hyperparameters ──
EPOCHS = 3000          # Set ≤500 for quick test, ≥3000 for publication quality
LR = 1e-3
LAMBDA_PDE = 1.0       # Weight for PDE residual loss
LAMBDA_BC = 10.0       # Weight for boundary condition loss

# ── Quantum simulator backend ──
# True  → lightning.qubit (C++ backend, ~5-10x faster, uses adjoint diff)
# False → default.qubit   (Python backend, uses backprop diff)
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
    print("⚠️  lightning.qubit not available, falling back to default.qubit")

print(f"⚙️  Epochs: {EPOCHS} | LR: {LR}")
print(f"⚙️  λ_PDE: {LAMBDA_PDE} | λ_BC: {LAMBDA_BC}")
print(f"⚙️  Quantum backend: {QML_DEVICE} (diff_method={QML_DIFF_METHOD})")
print(f"⚙️  PennyLane {qml.__version__} | PyTorch {torch.__version__}")

### [NEW COLAB CELL - CODE]
# %%
# ============================================================================
# PHASE 1, CELL 3: Synthetic Data — 2D Poisson Equation
# ============================================================================
# We generate:
#   1. Interior collocation points — where PDE residual is enforced
#   2. Boundary points — where Dirichlet BC u=0 is enforced
#   3. A dense test grid — for evaluation and visualization
#   4. A separate generalization grid — on an UNSEEN refined mesh

def poisson_source(x, y):
    """Source term f(x,y) = -2π² sin(πx) sin(πy)."""
    return -2.0 * (np.pi ** 2) * np.sin(np.pi * x) * np.sin(np.pi * y)

def poisson_exact(x, y):
    """Exact solution u*(x,y) = sin(πx) sin(πy)."""
    return np.sin(np.pi * x) * np.sin(np.pi * y)

def generate_training_data(n_interior=2000, n_bc_per_side=100):
    """
    Generate training collocation points.

    Interior points: Latin Hypercube-like random sampling in (0,1)²
    Boundary points: Uniform sampling along each of the 4 edges
    """
    # ── Interior collocation points ──
    x_int = np.random.uniform(0.0, 1.0, n_interior)
    y_int = np.random.uniform(0.0, 1.0, n_interior)
    f_int = poisson_source(x_int, y_int)

    # ── Boundary points (4 sides × n_bc_per_side) ──
    # Bottom: y=0
    x_b = np.random.uniform(0.0, 1.0, n_bc_per_side)
    y_b = np.zeros(n_bc_per_side)
    # Top: y=1
    x_t = np.random.uniform(0.0, 1.0, n_bc_per_side)
    y_t = np.ones(n_bc_per_side)
    # Left: x=0
    x_l = np.zeros(n_bc_per_side)
    y_l = np.random.uniform(0.0, 1.0, n_bc_per_side)
    # Right: x=1
    x_r = np.ones(n_bc_per_side)
    y_r = np.random.uniform(0.0, 1.0, n_bc_per_side)

    x_bc = np.concatenate([x_b, x_t, x_l, x_r])
    y_bc = np.concatenate([y_b, y_t, y_l, y_r])
    u_bc = np.zeros(4 * n_bc_per_side)   # Homogeneous Dirichlet

    data = {
        'x_int': torch.tensor(x_int, dtype=torch.float32).unsqueeze(1).to(device),
        'y_int': torch.tensor(y_int, dtype=torch.float32).unsqueeze(1).to(device),
        'f_int': torch.tensor(f_int, dtype=torch.float32).unsqueeze(1).to(device),
        'x_bc':  torch.tensor(x_bc,  dtype=torch.float32).unsqueeze(1).to(device),
        'y_bc':  torch.tensor(y_bc,  dtype=torch.float32).unsqueeze(1).to(device),
        'u_bc':  torch.tensor(u_bc,  dtype=torch.float32).unsqueeze(1).to(device),
    }
    return data

def generate_test_grid(nx=80, ny=80):
    """Dense uniform grid for evaluation."""
    x = np.linspace(0.0, 1.0, nx)
    y = np.linspace(0.0, 1.0, ny)
    X, Y = np.meshgrid(x, y)
    U_exact = poisson_exact(X, Y)
    return X, Y, U_exact

def generate_generalization_grid(nx=120, ny=120):
    """Finer grid for generalization testing — points never seen during training."""
    # Offset by half-step to guarantee unseen coordinates
    x = np.linspace(0.0, 1.0, nx + 2)[1:-1]
    y = np.linspace(0.0, 1.0, ny + 2)[1:-1]
    X, Y = np.meshgrid(x, y)
    U_exact = poisson_exact(X, Y)
    return X, Y, U_exact

# Generate all datasets
train_data = generate_training_data(n_interior=2000, n_bc_per_side=100)
X_test, Y_test, U_exact_test = generate_test_grid(80, 80)
X_gen, Y_gen, U_exact_gen = generate_generalization_grid(100, 100)

print(f"✅ Training data generated:")
print(f"   Interior collocation points: {train_data['x_int'].shape[0]}")
print(f"   Boundary points:             {train_data['x_bc'].shape[0]}")
print(f"   Test grid:                    {X_test.shape[0]}×{X_test.shape[1]} = {X_test.size}")
print(f"   Generalization grid:          {X_gen.shape[0]}×{X_gen.shape[1]} = {X_gen.size}")

# Quick sanity-check visualization
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Data Generation Sanity Check", fontsize=16, fontweight='bold')

# Collocation points
ax = axes[0]
ax.scatter(train_data['x_int'].cpu().numpy(), train_data['y_int'].cpu().numpy(),
           s=1, alpha=0.3, c='blue', label='Interior')
ax.scatter(train_data['x_bc'].cpu().numpy(), train_data['y_bc'].cpu().numpy(),
           s=5, alpha=0.8, c='red', label='Boundary')
ax.set_title('Training Points')
ax.set_xlabel('x'); ax.set_ylabel('y')
ax.legend()
ax.set_aspect('equal')

# Exact solution
ax = axes[1]
c = ax.contourf(X_test, Y_test, U_exact_test, levels=50, cmap='viridis')
plt.colorbar(c, ax=ax)
ax.set_title('Exact Solution $u^*(x,y) = \\sin(\\pi x)\\sin(\\pi y)$')
ax.set_xlabel('x'); ax.set_ylabel('y')
ax.set_aspect('equal')

# Source term
ax = axes[2]
F_test = poisson_source(X_test, Y_test)
c = ax.contourf(X_test, Y_test, F_test, levels=50, cmap='RdBu_r')
plt.colorbar(c, ax=ax)
ax.set_title('Source $f(x,y) = -2\\pi^2 \\sin(\\pi x)\\sin(\\pi y)$')
ax.set_xlabel('x'); ax.set_ylabel('y')
ax.set_aspect('equal')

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
# $$\hat{u}_\theta(x, y) = W^{(L)} \sigma\!\left( W^{(L-1)} \sigma\!\left( \cdots \sigma\!\left( W^{(1)} \mathbf{x} + \mathbf{b}^{(1)} \right) \cdots \right) + \mathbf{b}^{(L-1)} \right) + \mathbf{b}^{(L)}$$
#
# where $\sigma = \tanh$ is chosen because:
# 1. **Smooth & infinitely differentiable** — critical since PINN loss requires computing
#    $\frac{\partial^2 \hat{u}}{\partial x^2}$ via backpropagation. ReLU ($C^0$) fails here because
#    its second derivative is zero almost everywhere.
# 2. **Bounded output** $\in (-1, 1)$ — helps gradient stability in the early training phase.
# 3. **Odd symmetry** $\tanh(-x) = -\tanh(x)$ — aligns with the symmetry of
#    $\sin(\pi x)\sin(\pi y)$.
#
# **Architecture**: $[2] \to [64] \to [64] \to [64] \to [1]$
#
# - **Input**: $(x, y) \in \mathbb{R}^2$
# - **3 hidden layers**, each with 64 neurons and $\tanh$ activation
# - **Output**: $\hat{u} \in \mathbb{R}$
#
# **Initialization**: Xavier (Glorot) normal initialization is used:
#
# $$W^{(l)}_{ij} \sim \mathcal{N}\!\left(0, \frac{2}{n_{\text{in}}^{(l)} + n_{\text{out}}^{(l)}}\right)$$
#
# This keeps the variance of activations and gradients roughly constant across layers, preventing
# vanishing/exploding gradients at initialization — essential for deep PINN training.

### [NEW COLAB CELL - CODE]
# %%
# ============================================================================
# PHASE 2, CELL 5: Classical PINN Implementation
# ============================================================================

class ClassicalPINN(nn.Module):
    """
    Classical Physics-Informed Neural Network.
    Architecture: [2] → [64] → [64] → [64] → [1]
    Activation:   tanh (C∞, required for second-order PDE residual)
    """
    def __init__(self, n_inputs=2, n_outputs=1, hidden_size=64, n_hidden=3):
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
        """Extract post-activation outputs at every hidden layer (for XAI)."""
        activations = []
        current = x
        for layer in self.network:
            current = layer(current)
            if isinstance(layer, nn.Tanh):
                activations.append(current.detach().cpu().numpy())
        return activations


# Instantiate and inspect
cpinn = ClassicalPINN(n_inputs=2, n_outputs=1, hidden_size=64, n_hidden=3).to(device)
print("✅ Classical PINN (CPINN)")
print(f"   Architecture: {cpinn.network}")
print(f"   Trainable parameters: {cpinn.count_parameters():,}")

### [NEW COLAB CELL - MARKDOWN]
# %% [markdown]
# ---
# ### Cell 6: Quantum-Assisted PINN (QAPINN) Architecture
#
# The QAPINN **replaces the first hidden layer** of the CPINN with a **Variational Quantum
# Circuit (VQC)**. The remaining classical layers are identical.
#
# #### Architecture Overview
#
# $$\mathbf{x} = (x, y) \;\xrightarrow{\text{pre-process}}\; \tilde{\mathbf{x}} \;\xrightarrow{\text{VQC}}\; \mathbf{z} \in \mathbb{R}^{n_q} \;\xrightarrow{\text{Classical NN}}\; \hat{u}$$
#
# where $n_q$ is the number of qubits.
#
# #### Data Encoding: Angle Embedding
#
# Each input feature is encoded as a **rotation angle** on a qubit:
#
# $$|0\rangle \;\xrightarrow{R_X(\tilde{x}_i)}\; \xrightarrow{R_Y(\tilde{x}_i)}\; |\psi_i\rangle$$
#
# where $\tilde{x}_i = \tanh(W_{\text{pre}} \mathbf{x} + \mathbf{b}_{\text{pre}})_i$ is a learned
# pre-processing that maps raw coordinates into $(-1, 1)$.
#
# **Why angle embedding?**
# - It maps each input value to a point on the Bloch sphere.
# - The resulting quantum state has the Fourier decomposition:
#
# $$\langle Z_i \rangle = \sum_{\omega \in \Omega} c_\omega \, e^{i\omega \tilde{x}}$$
#
# where $\Omega = \{-n_q, \ldots, n_q\}$. This means $n_q$ qubits can represent up to
# $2n_q + 1$ Fourier frequencies — a **natural basis for spatial frequency extraction**
# in PDE solutions.
#
# #### Ansatz: Variational Layers with Linear Entanglement
#
# Each variational layer consists of:
#
# 1. **Single-qubit rotations** (parameterized):
#    $$\prod_{i=0}^{n_q-1} R_Z(\theta^{(l)}_{i,2}) \, R_Y(\theta^{(l)}_{i,1}) \, R_X(\theta^{(l)}_{i,0})$$
#    This provides a **universal single-qubit rotation** on each qubit, parameterized by 3 Euler
#    angles per qubit per layer.
#
# 2. **Entangling CNOT ladder** (linear connectivity):
#    $$\text{CNOT}_{0 \to 1} \cdot \text{CNOT}_{1 \to 2} \cdots \text{CNOT}_{(n_q-2) \to (n_q-1)}$$
#
# **Why linear entanglement?**
# - Creates correlations between neighboring qubits — analogous to spatial correlations in the PDE.
# - Avoids the $O(n_q^2)$ CNOT overhead of full entanglement.
# - Empirically, it provides a good **expressivity-trainability tradeoff**: ring or full
#   entanglement can increase expressivity but accelerates **barren plateau onset**
#   (exponential vanishing of gradient variance with qubit count).
#
# We use $L = 2$ variational layers, giving **$3 \times n_q \times L$ quantum parameters**.
#
# #### Measurement: Pauli-Z Expectation Values
#
# The output of the VQC is:
#
# $$z_i = \langle \psi(\tilde{\mathbf{x}}, \boldsymbol{\theta}) | \hat{Z}_i | \psi(\tilde{\mathbf{x}}, \boldsymbol{\theta}) \rangle \in [-1, 1], \quad i = 0, \ldots, n_q - 1$$
#
# **Why expectation values over probabilities?**
# - Output dimension = $n_q$ (linear in qubits), vs $2^{n_q}$ for probability vectors.
# - Expectation values are **smooth, differentiable** functions of circuit parameters —
#   critical for gradient-based optimization of PDE residuals.
# - Bounded output $\in [-1, 1]$ naturally matches $\tanh$ activations in downstream layers.

### [NEW COLAB CELL - CODE]
# %%
# ============================================================================
# PHASE 2, CELL 7: VQC & Hybrid QAPINN Implementation
# ============================================================================

def create_quantum_circuit(n_qubits, n_inputs, n_layers=2):
    """
    Create a PennyLane QNode:
      Encoding:     Angle embedding (RX + RY per qubit)
      Ansatz:       {RX, RY, RZ} rotations + CNOT ladder, repeated n_layers times
      Measurement:  ⟨Z_i⟩ for each qubit
    """
    dev = qml.device(QML_DEVICE, wires=n_qubits)

    @qml.qnode(dev, interface="torch", diff_method=QML_DIFF_METHOD)
    def circuit(inputs, weights):
        # ── Angle Encoding ──
        for i in range(n_qubits):
            idx = i % n_inputs
            qml.RX(inputs[idx], wires=i)
            qml.RY(inputs[idx], wires=i)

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
    Includes a learned linear pre-processing: x → tanh(Wx + b).
    """
    def __init__(self, n_qubits, n_inputs, n_vqc_layers=2):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_vqc_layers = n_vqc_layers
        self.n_outputs = n_qubits

        # Trainable VQC parameters: [n_layers, n_qubits, 3]
        self.weights = nn.Parameter(0.01 * torch.randn(n_vqc_layers, n_qubits, 3))

        # Learned pre-processing (maps raw input to encoding-friendly range)
        self.pre_process = nn.Linear(n_inputs, n_inputs)

        # Build the circuit
        self.circuit = create_quantum_circuit(n_qubits, n_inputs, n_vqc_layers)

    def forward(self, x):
        batch_size = x.shape[0]
        # Pre-process: learned affine → tanh  ∈ (-1, 1)
        x_pre = torch.tanh(self.pre_process(x))

        # Evaluate circuit per sample (PennyLane batching)
        outputs = []
        for i in range(batch_size):
            out = self.circuit(x_pre[i], self.weights)
            out = torch.stack(out)       # list → tensor of shape [n_qubits]
            outputs.append(out)

        return torch.stack(outputs)      # [batch, n_qubits]


class QAPINN(nn.Module):
    """
    Quantum-Assisted Physics-Informed Neural Network.
    Architecture: [2] → [QuantumLayer] → [64] → [64] → [1]

    The first hidden layer of the CPINN is replaced by a VQC.
    """
    def __init__(self, n_inputs=2, n_outputs=1, hidden_size=64,
                 n_qubits=4, n_vqc_layers=2):
        super().__init__()
        self.n_qubits = n_qubits

        # ── Quantum layer (replaces first hidden layer) ──
        self.quantum_layer = QuantumLayer(n_qubits, n_inputs, n_vqc_layers)
        q_out_dim = self.quantum_layer.n_outputs  # = n_qubits

        # ── Classical post-processing layers ──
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
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def count_quantum_parameters(self):
        return sum(p.numel() for p in self.quantum_layer.parameters() if p.requires_grad)

    def count_classical_parameters(self):
        return sum(p.numel() for p in self.classical_layers.parameters() if p.requires_grad)

    def get_layer_activations(self, x):
        """Extract activations at each layer for XAI analysis."""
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
qapinn = QAPINN(n_inputs=2, n_outputs=1, hidden_size=64,
                n_qubits=4, n_vqc_layers=2).to(device)

print("✅ QAPINN (4 qubits, 2 VQC layers)")
print(f"   Total parameters:    {qapinn.count_parameters():,}")
print(f"   Quantum parameters:  {qapinn.count_quantum_parameters():,}")
print(f"   Classical parameters:{qapinn.count_classical_parameters():,}")

print(f"\n📊 Parameter Comparison:")
print(f"   CPINN total:  {cpinn.count_parameters():,}")
print(f"   QAPINN total: {qapinn.count_parameters():,}")
reduction = (1.0 - qapinn.count_parameters() / cpinn.count_parameters()) * 100
print(f"   Reduction:    {reduction:+.1f}%")

# Memory comparison
def get_memory_bytes(model):
    """Calculate model memory in bytes."""
    param_bytes = sum(p.nelement() * p.element_size() for p in model.parameters())
    buffer_bytes = sum(b.nelement() * b.element_size() for b in model.buffers())
    return param_bytes + buffer_bytes

cpinn_mem = get_memory_bytes(cpinn)
qapinn_mem = get_memory_bytes(qapinn)
print(f"\n💾 Memory Requirements:")
print(f"   CPINN:  {cpinn_mem:,} bytes ({cpinn_mem / 1024:.2f} KB)")
print(f"   QAPINN: {qapinn_mem:,} bytes ({qapinn_mem / 1024:.2f} KB)")

### [NEW COLAB CELL - MARKDOWN]
# %% [markdown]
# ---
# ## Phase 3: Training & Metric Tracking
#
# ### Cell 8: Training Loop Design
#
# Both models are trained under **identical conditions**:
# - **Optimizer**: Adam ($\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$)
# - **Learning rate**: $10^{-3}$ with ReduceLROnPlateau scheduler (patience=300, factor=0.5)
# - **Loss weights**: $\lambda_{\text{PDE}} = 1.0$, $\lambda_{\text{BC}} = 10.0$
# - **Gradient clipping**: max norm = 1.0 (stabilizes quantum gradients)
# - **Epochs**: 3000
#
# #### Metrics Tracked Per Epoch:
#
# 1. **PDE Residual Error**: $\mathcal{L}_{\text{PDE}} = \frac{1}{N_r}\sum_i |r(x_i, y_i)|^2$
#    where $r = \nabla^2 \hat{u} - f$
#
# 2. **Relative $L^2$ Error** (evaluated on test grid every 100 epochs):
#    $$\epsilon_{L^2} = \frac{\| \hat{u} - u^* \|_2}{\| u^* \|_2} = \frac{\sqrt{\sum_i (\hat{u}_i - u^*_i)^2}}{\sqrt{\sum_i (u^*_i)^2}}$$
#
# 3. **Training time** (per epoch via `time.perf_counter()` and cumulative)
#
# 4. **Generalization performance** on the unseen refined grid (evaluated post-training)
#
# #### Why These Metrics?
#
# - **PDE residual** measures how well the network satisfies the governing physics — independent
#   of knowing the exact solution. In real CFD, this is the only available metric.
# - **Relative $L^2$** is the standard numerical analysis error metric, invariant to solution scale.
# - **Training time** quantifies the wall-clock cost, critical for practical deployment.
# - **Generalization** tests whether the learned solution transfers to unseen spatial resolutions.

### [NEW COLAB CELL - CODE]
# %%
# ============================================================================
# PHASE 3, CELL 9: Training Loop
# ============================================================================

def compute_pde_residual(model, x, y, f):
    """
    Compute Poisson PDE residual: ∇²û - f
    Uses torch.autograd for exact second derivatives.
    """
    x = x.clone().requires_grad_(True)
    y = y.clone().requires_grad_(True)
    inp = torch.cat([x, y], dim=1)
    u = model(inp)

    # First derivatives
    u_x = grad(u, x, grad_outputs=torch.ones_like(u), create_graph=True)[0]
    u_y = grad(u, y, grad_outputs=torch.ones_like(u), create_graph=True)[0]

    # Second derivatives
    u_xx = grad(u_x, x, grad_outputs=torch.ones_like(u_x), create_graph=True)[0]
    u_yy = grad(u_y, y, grad_outputs=torch.ones_like(u_y), create_graph=True)[0]

    # Residual: ∇²u - f should = 0
    residual = u_xx + u_yy - f
    return residual


def train_model(model, train_data, epochs, lr, model_name="Model"):
    """
    Train a PINN model and track comprehensive metrics.
    Returns: history dict, total_training_time
    """
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=300, factor=0.5, min_lr=1e-6
    )

    # Prepare test data tensors (for periodic L2 evaluation)
    x_test_flat = torch.tensor(X_test.flatten(), dtype=torch.float32).unsqueeze(1).to(device)
    y_test_flat = torch.tensor(Y_test.flatten(), dtype=torch.float32).unsqueeze(1).to(device)
    u_exact_flat = U_exact_test.flatten()

    history = {
        'total_loss': [], 'pde_loss': [], 'bc_loss': [],
        'relative_l2': [], 'l2_epoch': [],
        'epoch_time': [], 'lr': [],
    }

    print(f"\n{'='*70}")
    print(f"🚀 Training {model_name} ({model.count_parameters():,} parameters)")
    print(f"{'='*70}")

    total_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        optimizer.zero_grad()

        # ── PDE residual loss ──
        residual = compute_pde_residual(
            model, train_data['x_int'], train_data['y_int'], train_data['f_int']
        )
        pde_loss = torch.mean(residual ** 2)

        # ── Boundary condition loss ──
        inp_bc = torch.cat([train_data['x_bc'], train_data['y_bc']], dim=1)
        u_pred_bc = model(inp_bc)
        bc_loss = torch.mean((u_pred_bc - train_data['u_bc']) ** 2)

        # ── Total weighted loss ──
        total_loss = LAMBDA_PDE * pde_loss + LAMBDA_BC * bc_loss

        # Backward pass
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

        # ── Periodic L2 evaluation ──
        if epoch % 100 == 0 or epoch == 1:
            model.eval()
            with torch.no_grad():
                inp_eval = torch.cat([x_test_flat, y_test_flat], dim=1)
                u_pred_eval = model(inp_eval).cpu().numpy().flatten()
            l2_rel = np.sqrt(np.sum((u_pred_eval - u_exact_flat) ** 2)) / \
                     np.sqrt(np.sum(u_exact_flat ** 2) + 1e-10)
            history['relative_l2'].append(l2_rel)
            history['l2_epoch'].append(epoch)

        # ── Print progress ──
        if epoch % max(1, epochs // 6) == 0 or epoch == 1:
            elapsed = time.perf_counter() - total_start
            l2_str = f"{history['relative_l2'][-1]:.6f}" if history['relative_l2'] else "N/A"
            print(f"  Epoch {epoch:5d}/{epochs} │ Loss: {total_loss.item():.3e} │ "
                  f"PDE: {pde_loss.item():.3e} │ BC: {bc_loss.item():.3e} │ "
                  f"L2: {l2_str} │ LR: {optimizer.param_groups[0]['lr']:.1e} │ "
                  f"{elapsed:.1f}s")

    total_time = time.perf_counter() - total_start
    avg_epoch_time = np.mean(history['epoch_time'])
    print(f"  ✅ Done in {total_time:.1f}s  (avg {avg_epoch_time*1000:.1f} ms/epoch)")

    return history, total_time


# ══════════════════════════════════════════════════════════════════════════
# TRAIN BOTH MODELS
# ══════════════════════════════════════════════════════════════════════════

# Re-initialize for clean comparison
torch.manual_seed(SEED)
np.random.seed(SEED)

cpinn = ClassicalPINN(n_inputs=2, n_outputs=1, hidden_size=64, n_hidden=3).to(device)
cpinn_history, cpinn_time = train_model(cpinn, train_data, EPOCHS, LR, "CPINN")

torch.manual_seed(SEED)
np.random.seed(SEED)

qapinn = QAPINN(n_inputs=2, n_outputs=1, hidden_size=64,
                n_qubits=4, n_vqc_layers=2).to(device)
qapinn_history, qapinn_time = train_model(qapinn, train_data, EPOCHS, LR, "QAPINN-4q")

# ══════════════════════════════════════════════════════════════════════════
# POST-TRAINING METRICS SUMMARY
# ══════════════════════════════════════════════════════════════════════════

def evaluate_model(model, X, Y, U_exact, name="Model"):
    """Evaluate on a grid and return predictions + metrics."""
    model.eval()
    x_flat = torch.tensor(X.flatten(), dtype=torch.float32).unsqueeze(1).to(device)
    y_flat = torch.tensor(Y.flatten(), dtype=torch.float32).unsqueeze(1).to(device)

    with torch.no_grad():
        inp = torch.cat([x_flat, y_flat], dim=1)
        u_pred = model(inp).cpu().numpy().flatten().reshape(X.shape)

    l2_rel = np.sqrt(np.sum((u_pred - U_exact) ** 2)) / \
             np.sqrt(np.sum(U_exact ** 2) + 1e-10)
    mae = np.mean(np.abs(u_pred - U_exact))
    max_err = np.max(np.abs(u_pred - U_exact))

    return u_pred, l2_rel, mae, max_err


# Test grid evaluation
cpinn_pred, cpinn_l2, cpinn_mae, cpinn_maxerr = evaluate_model(
    cpinn, X_test, Y_test, U_exact_test, "CPINN"
)
qapinn_pred, qapinn_l2, qapinn_mae, qapinn_maxerr = evaluate_model(
    qapinn, X_test, Y_test, U_exact_test, "QAPINN"
)

# Generalization evaluation (unseen grid)
cpinn_gen_pred, cpinn_gen_l2, cpinn_gen_mae, cpinn_gen_maxerr = evaluate_model(
    cpinn, X_gen, Y_gen, U_exact_gen, "CPINN-gen"
)
qapinn_gen_pred, qapinn_gen_l2, qapinn_gen_mae, qapinn_gen_maxerr = evaluate_model(
    qapinn, X_gen, Y_gen, U_exact_gen, "QAPINN-gen"
)

# ── Print comprehensive metrics table ──
print("\n" + "=" * 80)
print("📊 COMPREHENSIVE METRICS COMPARISON")
print("=" * 80)
print(f"{'Metric':<35} {'CPINN':<22} {'QAPINN-4q':<22}")
print("-" * 80)
print(f"{'Trainable Parameters':<35} {cpinn.count_parameters():<22,} {qapinn.count_parameters():<22,}")
print(f"{'  ↳ Quantum Parameters':<35} {'N/A':<22} {qapinn.count_quantum_parameters():<22,}")
print(f"{'  ↳ Classical Parameters':<35} {cpinn.count_parameters():<22,} {qapinn.count_classical_parameters():<22,}")
print(f"{'Parameter Reduction':<35} {'baseline':<22} {f'{reduction:+.1f}%':<22}")
print(f"{'Memory (bytes)':<35} {cpinn_mem:<22,} {qapinn_mem:<22,}")
print("-" * 80)
print(f"{'Final Total Loss':<35} {cpinn_history['total_loss'][-1]:<22.6e} {qapinn_history['total_loss'][-1]:<22.6e}")
print(f"{'Final PDE Residual':<35} {cpinn_history['pde_loss'][-1]:<22.6e} {qapinn_history['pde_loss'][-1]:<22.6e}")
print(f"{'Final BC Loss':<35} {cpinn_history['bc_loss'][-1]:<22.6e} {qapinn_history['bc_loss'][-1]:<22.6e}")
print("-" * 80)
print(f"{'Relative L² Error (test)':<35} {cpinn_l2:<22.8f} {qapinn_l2:<22.8f}")
print(f"{'Mean Absolute Error (test)':<35} {cpinn_mae:<22.8f} {qapinn_mae:<22.8f}")
print(f"{'Max Absolute Error (test)':<35} {cpinn_maxerr:<22.8f} {qapinn_maxerr:<22.8f}")
print("-" * 80)
print(f"{'Relative L² Error (generalization)':<35} {cpinn_gen_l2:<22.8f} {qapinn_gen_l2:<22.8f}")
print(f"{'MAE (generalization)':<35} {cpinn_gen_mae:<22.8f} {qapinn_gen_mae:<22.8f}")
print(f"{'Max Error (generalization)':<35} {cpinn_gen_maxerr:<22.8f} {qapinn_gen_maxerr:<22.8f}")
print("-" * 80)
print(f"{'Total Training Time (s)':<35} {cpinn_time:<22.2f} {qapinn_time:<22.2f}")
print(f"{'Avg Epoch Time (ms)':<35} {np.mean(cpinn_history['epoch_time'])*1000:<22.2f} {np.mean(qapinn_history['epoch_time'])*1000:<22.2f}")
print("=" * 80)

### [NEW COLAB CELL - CODE]
# %%
# ============================================================================
# PHASE 4, CELL 10: Comprehensive Comparative Visualizations
# ============================================================================

# ══════════════════════════════════════════════════════════════════════════
# VISUALIZATION 1: Loss Curves — CPINN vs QAPINN
# ══════════════════════════════════════════════════════════════════════════
print("📊 Generating Visualization 1: Loss Curves")

fig, axes = plt.subplots(1, 3, figsize=(22, 6))
fig.suptitle("Training Dynamics: CPINN vs QAPINN-4q", fontsize=18, fontweight='bold')

colors = {'CPINN': '#1976D2', 'QAPINN-4q': '#E64A19'}

# Total loss
ax = axes[0]
ax.semilogy(cpinn_history['total_loss'], color=colors['CPINN'],
            alpha=0.7, linewidth=1, label='CPINN')
ax.semilogy(qapinn_history['total_loss'], color=colors['QAPINN-4q'],
            alpha=0.7, linewidth=1, label='QAPINN-4q')
ax.set_title('Total Loss (log scale)', fontsize=14)
ax.set_xlabel('Epoch')
ax.set_ylabel('$\\mathcal{L}(\\theta)$')
ax.legend(fontsize=12)
ax.grid(True, alpha=0.3)

# PDE residual loss
ax = axes[1]
ax.semilogy(cpinn_history['pde_loss'], color=colors['CPINN'],
            alpha=0.7, linewidth=1, label='CPINN')
ax.semilogy(qapinn_history['pde_loss'], color=colors['QAPINN-4q'],
            alpha=0.7, linewidth=1, label='QAPINN-4q')
ax.set_title('PDE Residual Error (log scale)', fontsize=14)
ax.set_xlabel('Epoch')
ax.set_ylabel('$\\mathcal{L}_{PDE}$')
ax.legend(fontsize=12)
ax.grid(True, alpha=0.3)

# Relative L2 error over training
ax = axes[2]
ax.semilogy(cpinn_history['l2_epoch'], cpinn_history['relative_l2'],
            'o-', color=colors['CPINN'], markersize=4, linewidth=2, label='CPINN')
ax.semilogy(qapinn_history['l2_epoch'], qapinn_history['relative_l2'],
            's-', color=colors['QAPINN-4q'], markersize=4, linewidth=2, label='QAPINN-4q')
ax.set_title('Relative $L^2$ Error (test grid)', fontsize=14)
ax.set_xlabel('Epoch')
ax.set_ylabel('$\\epsilon_{L^2}$')
ax.legend(fontsize=12)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('viz1_loss_curves.png', dpi=150, bbox_inches='tight')
plt.show()


# ══════════════════════════════════════════════════════════════════════════
# VISUALIZATION 2: Prediction vs Ground Truth — Contour Plots
# ══════════════════════════════════════════════════════════════════════════
print("📊 Generating Visualization 2: Prediction vs Ground Truth")

fig, axes = plt.subplots(2, 3, figsize=(22, 13))
fig.suptitle("2D Poisson Solution: Exact vs Predictions vs Pointwise Error",
             fontsize=18, fontweight='bold')

# Determine shared colorbar range for solutions
vmin_sol = min(U_exact_test.min(), cpinn_pred.min(), qapinn_pred.min())
vmax_sol = max(U_exact_test.max(), cpinn_pred.max(), qapinn_pred.max())

# Row 1: Solutions
solutions = [
    ('Exact: $u^* = \\sin(\\pi x)\\sin(\\pi y)$', U_exact_test),
    (f'CPINN Prediction (L²={cpinn_l2:.4e})', cpinn_pred),
    (f'QAPINN-4q Prediction (L²={qapinn_l2:.4e})', qapinn_pred),
]
for idx, (title, sol) in enumerate(solutions):
    ax = axes[0, idx]
    c = ax.contourf(X_test, Y_test, sol, levels=50, cmap='viridis',
                    vmin=vmin_sol, vmax=vmax_sol)
    plt.colorbar(c, ax=ax, shrink=0.85)
    ax.set_title(title, fontsize=13)
    ax.set_xlabel('$x$')
    ax.set_ylabel('$y$')
    ax.set_aspect('equal')

# Row 2: Error maps + cross-section
cpinn_error = np.abs(cpinn_pred - U_exact_test)
qapinn_error = np.abs(qapinn_pred - U_exact_test)
vmax_err = max(cpinn_error.max(), qapinn_error.max())

ax = axes[1, 0]
c = ax.contourf(X_test, Y_test, cpinn_error, levels=50, cmap='hot_r',
                vmin=0, vmax=vmax_err)
plt.colorbar(c, ax=ax, shrink=0.85)
ax.set_title(f'CPINN Absolute Error\nMax={cpinn_maxerr:.4e}', fontsize=13)
ax.set_xlabel('$x$'); ax.set_ylabel('$y$')
ax.set_aspect('equal')

ax = axes[1, 1]
c = ax.contourf(X_test, Y_test, qapinn_error, levels=50, cmap='hot_r',
                vmin=0, vmax=vmax_err)
plt.colorbar(c, ax=ax, shrink=0.85)
ax.set_title(f'QAPINN-4q Absolute Error\nMax={qapinn_maxerr:.4e}', fontsize=13)
ax.set_xlabel('$x$'); ax.set_ylabel('$y$')
ax.set_aspect('equal')

# Cross-section at y = 0.5
ax = axes[1, 2]
y_idx = X_test.shape[0] // 2  # y = 0.5
x_line = X_test[y_idx, :]
ax.plot(x_line, U_exact_test[y_idx, :], 'k-', linewidth=2.5, label='Exact')
ax.plot(x_line, cpinn_pred[y_idx, :], '--', color=colors['CPINN'],
        linewidth=2, label='CPINN')
ax.plot(x_line, qapinn_pred[y_idx, :], '-.', color=colors['QAPINN-4q'],
        linewidth=2, label='QAPINN-4q')
ax.set_title('Cross-section at $y = 0.5$', fontsize=13)
ax.set_xlabel('$x$')
ax.set_ylabel('$u(x, 0.5)$')
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('viz2_prediction_vs_truth.png', dpi=150, bbox_inches='tight')
plt.show()


# ══════════════════════════════════════════════════════════════════════════
# VISUALIZATION 3: Feature Analysis / Explainability (XAI)
#   Activation maps in the layer IMMEDIATELY FOLLOWING the quantum layer
#   vs the equivalent first hidden layer in the CPINN
# ══════════════════════════════════════════════════════════════════════════
print("📊 Generating Visualization 3: Feature Analysis (XAI)")

# Generate a structured 1D sweep: x varies from 0→1, y fixed at 0.5
n_xai = 200
x_sweep = np.linspace(0.0, 1.0, n_xai)
y_fixed = np.full(n_xai, 0.5)
inp_xai = torch.tensor(np.stack([x_sweep, y_fixed], axis=1),
                        dtype=torch.float32).to(device)

cpinn_acts = cpinn.get_layer_activations(inp_xai)
qapinn_acts = qapinn.get_layer_activations(inp_xai)

fig = plt.figure(figsize=(24, 16))
fig.suptitle("Explainability: Feature Maps & Neuron Activations\n"
             "How the quantum layer changes feature extraction",
             fontsize=18, fontweight='bold')

gs = gridspec.GridSpec(3, 4, hspace=0.4, wspace=0.35)

# ── Row 1: Individual neuron activation traces ──
# CPINN Layer 1 (first hidden layer, 64 neurons)
ax = fig.add_subplot(gs[0, 0:2])
act = cpinn_acts[0]  # Layer 1 activations [200, 64]
for neuron in range(min(12, act.shape[1])):
    ax.plot(x_sweep, act[:, neuron], alpha=0.6, linewidth=1.2)
ax.set_title(f'CPINN — Layer 1 (first hidden, {act.shape[1]} neurons)', fontsize=13)
ax.set_xlabel('$x$ (at $y=0.5$)')
ax.set_ylabel('Activation')
ax.grid(True, alpha=0.3)

# QAPINN Quantum Layer output (4 qubits → 4 outputs)
ax = fig.add_subplot(gs[0, 2:4])
act_q = qapinn_acts[0]  # Quantum layer output [200, 4]
for qubit in range(act_q.shape[1]):
    ax.plot(x_sweep, act_q[:, qubit], linewidth=2,
            label=f'Qubit {qubit} ($\\langle Z_{qubit}\\rangle$)')
ax.set_title(f'QAPINN — Quantum Layer Output ({act_q.shape[1]} qubits)', fontsize=13)
ax.set_xlabel('$x$ (at $y=0.5$)')
ax.set_ylabel('$\\langle Z_i \\rangle$')
ax.legend(fontsize=9, loc='upper right')
ax.grid(True, alpha=0.3)
ax.set_ylim(-1.1, 1.1)

# ── Row 2: Activation distribution heatmaps (layer immediately after quantum) ──
# CPINN Layer 2 (second hidden layer, i.e., layer AFTER first hidden)
ax = fig.add_subplot(gs[1, 0:2])
if len(cpinn_acts) > 1:
    act_c2 = cpinn_acts[1]  # [200, 64]
    im = ax.imshow(act_c2.T, aspect='auto', cmap='RdBu_r',
                   extent=[0, 1, 0, act_c2.shape[1]], origin='lower')
    plt.colorbar(im, ax=ax, shrink=0.85)
    ax.set_title(f'CPINN — Layer 2 Activation Heatmap\n'
                 f'(equivalent layer, {act_c2.shape[1]} neurons)', fontsize=12)
else:
    ax.text(0.5, 0.5, 'Only 1 hidden layer', ha='center', va='center')
ax.set_xlabel('$x$ (at $y=0.5$)')
ax.set_ylabel('Neuron Index')

# QAPINN Layer immediately after quantum (first classical hidden, 64 neurons)
ax = fig.add_subplot(gs[1, 2:4])
if len(qapinn_acts) > 1:
    act_q2 = qapinn_acts[1]  # [200, 64]
    im = ax.imshow(act_q2.T, aspect='auto', cmap='RdBu_r',
                   extent=[0, 1, 0, act_q2.shape[1]], origin='lower')
    plt.colorbar(im, ax=ax, shrink=0.85)
    ax.set_title(f'QAPINN — Post-Quantum Layer Activation Heatmap\n'
                 f'(layer after VQC, {act_q2.shape[1]} neurons)', fontsize=12)
else:
    ax.text(0.5, 0.5, 'Insufficient layers', ha='center', va='center')
ax.set_xlabel('$x$ (at $y=0.5$)')
ax.set_ylabel('Neuron Index')

# ── Row 3: Activation statistics comparison ──
# Distribution of activation values (histogram)
ax = fig.add_subplot(gs[2, 0:2])
if len(cpinn_acts) > 1 and len(qapinn_acts) > 1:
    ax.hist(cpinn_acts[1].flatten(), bins=80, alpha=0.5, density=True,
            color=colors['CPINN'], label='CPINN Layer 2')
    ax.hist(qapinn_acts[1].flatten(), bins=80, alpha=0.5, density=True,
            color=colors['QAPINN-4q'], label='QAPINN Post-Quantum Layer')
ax.set_title('Activation Value Distribution\n(layer after first / after quantum)', fontsize=12)
ax.set_xlabel('Activation Value')
ax.set_ylabel('Density')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)

# Per-neuron variance comparison
ax = fig.add_subplot(gs[2, 2:4])
if len(cpinn_acts) > 1 and len(qapinn_acts) > 1:
    cpinn_var = np.var(cpinn_acts[1], axis=0)
    qapinn_var = np.var(qapinn_acts[1], axis=0)
    neurons = np.arange(max(len(cpinn_var), len(qapinn_var)))
    if len(cpinn_var) > 0:
        ax.bar(neurons[:len(cpinn_var)] - 0.2, cpinn_var, width=0.4,
               alpha=0.7, color=colors['CPINN'], label='CPINN Layer 2')
    if len(qapinn_var) > 0:
        ax.bar(neurons[:len(qapinn_var)] + 0.2, qapinn_var, width=0.4,
               alpha=0.7, color=colors['QAPINN-4q'], label='QAPINN Post-Quantum')
ax.set_title('Per-Neuron Activation Variance\n(higher = more diverse features)', fontsize=12)
ax.set_xlabel('Neuron Index')
ax.set_ylabel('Variance')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)

plt.savefig('viz3_feature_analysis_xai.png', dpi=150, bbox_inches='tight')
plt.show()


# ══════════════════════════════════════════════════════════════════════════
# VISUALIZATION 4: Generalization Performance on Unseen Domain
# ══════════════════════════════════════════════════════════════════════════
print("📊 Generating Visualization 4: Generalization on Unseen Grid")

fig, axes = plt.subplots(1, 3, figsize=(22, 6))
fig.suptitle("Generalization Performance — Evaluation on Unseen 100×100 Grid",
             fontsize=18, fontweight='bold')

cpinn_gen_error = np.abs(cpinn_gen_pred - U_exact_gen)
qapinn_gen_error = np.abs(qapinn_gen_pred - U_exact_gen)
vmax_gen = max(cpinn_gen_error.max(), qapinn_gen_error.max())

ax = axes[0]
c = ax.contourf(X_gen, Y_gen, cpinn_gen_error, levels=50, cmap='hot_r',
                vmin=0, vmax=vmax_gen)
plt.colorbar(c, ax=ax, shrink=0.85)
ax.set_title(f'CPINN Generalization Error\nL²={cpinn_gen_l2:.4e}, Max={cpinn_gen_maxerr:.4e}',
             fontsize=13)
ax.set_xlabel('$x$'); ax.set_ylabel('$y$')
ax.set_aspect('equal')

ax = axes[1]
c = ax.contourf(X_gen, Y_gen, qapinn_gen_error, levels=50, cmap='hot_r',
                vmin=0, vmax=vmax_gen)
plt.colorbar(c, ax=ax, shrink=0.85)
ax.set_title(f'QAPINN-4q Generalization Error\nL²={qapinn_gen_l2:.4e}, Max={qapinn_gen_maxerr:.4e}',
             fontsize=13)
ax.set_xlabel('$x$'); ax.set_ylabel('$y$')
ax.set_aspect('equal')

# Bar chart summary
ax = axes[2]
metrics_names = ['Rel. L² (test)', 'Rel. L² (gen)', 'MAE (test)', 'MAE (gen)']
cpinn_vals = [cpinn_l2, cpinn_gen_l2, cpinn_mae, cpinn_gen_mae]
qapinn_vals = [qapinn_l2, qapinn_gen_l2, qapinn_mae, qapinn_gen_mae]
x_pos = np.arange(len(metrics_names))

bars1 = ax.bar(x_pos - 0.18, cpinn_vals, 0.35, label='CPINN',
               color=colors['CPINN'], alpha=0.85)
bars2 = ax.bar(x_pos + 0.18, qapinn_vals, 0.35, label='QAPINN-4q',
               color=colors['QAPINN-4q'], alpha=0.85)

ax.set_xticks(x_pos)
ax.set_xticklabels(metrics_names, fontsize=10)
ax.set_ylabel('Error')
ax.set_title('Test vs Generalization Metrics', fontsize=13)
ax.legend(fontsize=11)
ax.set_yscale('log')
ax.grid(True, alpha=0.3, axis='y')

# Annotate bars
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2., height,
                f'{height:.2e}', ha='center', va='bottom', fontsize=7, rotation=45)

plt.tight_layout()
plt.savefig('viz4_generalization.png', dpi=150, bbox_inches='tight')
plt.show()


# ══════════════════════════════════════════════════════════════════════════
# VISUALIZATION 5: Comprehensive Summary Dashboard
# ══════════════════════════════════════════════════════════════════════════
print("📊 Generating Visualization 5: Summary Dashboard")

fig = plt.figure(figsize=(22, 14))
fig.suptitle("BQP-WISER Challenge — CPINN vs QAPINN Comprehensive Dashboard\n"
             "2D Poisson Equation: $\\nabla^2 u = -2\\pi^2 \\sin(\\pi x)\\sin(\\pi y)$",
             fontsize=18, fontweight='bold')

gs = gridspec.GridSpec(2, 3, hspace=0.35, wspace=0.35)

# Panel 1: Parameter comparison
ax = fig.add_subplot(gs[0, 0])
categories = ['Total\nParams', 'Memory\n(KB)']
cpinn_bar = [cpinn.count_parameters(), cpinn_mem / 1024]
qapinn_bar = [qapinn.count_parameters(), qapinn_mem / 1024]
x_p = np.arange(len(categories))
ax.bar(x_p - 0.18, cpinn_bar, 0.35, label='CPINN', color=colors['CPINN'], alpha=0.85)
ax.bar(x_p + 0.18, qapinn_bar, 0.35, label='QAPINN-4q', color=colors['QAPINN-4q'], alpha=0.85)
ax.set_xticks(x_p)
ax.set_xticklabels(categories)
ax.set_title('Parameter & Memory Efficiency', fontsize=13)
ax.legend()
ax.grid(True, alpha=0.3, axis='y')
# Annotate
for i, (cv, qv) in enumerate(zip(cpinn_bar, qapinn_bar)):
    ax.text(i - 0.18, cv, f'{cv:.0f}', ha='center', va='bottom', fontsize=9)
    ax.text(i + 0.18, qv, f'{qv:.0f}', ha='center', va='bottom', fontsize=9)

# Panel 2: Training time
ax = fig.add_subplot(gs[0, 1])
bars = ax.bar(['CPINN', 'QAPINN-4q'], [cpinn_time, qapinn_time],
              color=[colors['CPINN'], colors['QAPINN-4q']], alpha=0.85)
ax.set_title('Training Time (s)', fontsize=13)
ax.set_ylabel('Time (seconds)')
ax.grid(True, alpha=0.3, axis='y')
for bar in bars:
    ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height(),
            f'{bar.get_height():.1f}s', ha='center', va='bottom', fontsize=11)

# Panel 3: Epoch timing distribution
ax = fig.add_subplot(gs[0, 2])
ax.hist(np.array(cpinn_history['epoch_time']) * 1000, bins=50, alpha=0.6,
        color=colors['CPINN'], label=f'CPINN (avg {np.mean(cpinn_history["epoch_time"])*1000:.1f} ms)')
ax.hist(np.array(qapinn_history['epoch_time']) * 1000, bins=50, alpha=0.6,
        color=colors['QAPINN-4q'], label=f'QAPINN (avg {np.mean(qapinn_history["epoch_time"])*1000:.1f} ms)')
ax.set_title('Per-Epoch Time Distribution', fontsize=13)
ax.set_xlabel('Time per epoch (ms)')
ax.set_ylabel('Count')
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

# Panel 4: Overlaid loss curves
ax = fig.add_subplot(gs[1, 0])
ax.semilogy(cpinn_history['total_loss'], color=colors['CPINN'],
            alpha=0.7, linewidth=1, label='CPINN')
ax.semilogy(qapinn_history['total_loss'], color=colors['QAPINN-4q'],
            alpha=0.7, linewidth=1, label='QAPINN-4q')
ax.set_title('Overlaid Loss Convergence', fontsize=13)
ax.set_xlabel('Epoch')
ax.set_ylabel('Total Loss')
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)

# Panel 5: Solution at y=0.5 cross-section
ax = fig.add_subplot(gs[1, 1])
y_idx = X_test.shape[0] // 2
x_line = X_test[y_idx, :]
ax.plot(x_line, U_exact_test[y_idx, :], 'k-', linewidth=2.5, label='Exact')
ax.plot(x_line, cpinn_pred[y_idx, :], '--', color=colors['CPINN'], linewidth=2, label='CPINN')
ax.plot(x_line, qapinn_pred[y_idx, :], '-.', color=colors['QAPINN-4q'], linewidth=2, label='QAPINN-4q')
ax.set_title('Solution Cross-Section ($y=0.5$)', fontsize=13)
ax.set_xlabel('$x$')
ax.set_ylabel('$u(x, 0.5)$')
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)

# Panel 6: Final metrics radar-style summary
ax = fig.add_subplot(gs[1, 2])
summary_labels = ['L² (test)', 'L² (gen)', 'MAE', 'Max Err', '1/Time']
cpinn_summary = [cpinn_l2, cpinn_gen_l2, cpinn_mae, cpinn_maxerr, 1.0 / cpinn_time]
qapinn_summary = [qapinn_l2, qapinn_gen_l2, qapinn_mae, qapinn_maxerr, 1.0 / qapinn_time]

# Normalize to max per metric for visual comparison
max_vals = [max(c, q) for c, q in zip(cpinn_summary, qapinn_summary)]
cpinn_norm = [c / (m + 1e-15) for c, m in zip(cpinn_summary, max_vals)]
qapinn_norm = [q / (m + 1e-15) for q, m in zip(qapinn_summary, max_vals)]

x_rad = np.arange(len(summary_labels))
ax.bar(x_rad - 0.18, cpinn_norm, 0.35, label='CPINN', color=colors['CPINN'], alpha=0.85)
ax.bar(x_rad + 0.18, qapinn_norm, 0.35, label='QAPINN-4q', color=colors['QAPINN-4q'], alpha=0.85)
ax.set_xticks(x_rad)
ax.set_xticklabels(summary_labels, fontsize=9)
ax.set_ylabel('Normalized (lower = better for errors)')
ax.set_title('Normalized Metric Comparison', fontsize=13)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3, axis='y')

plt.savefig('viz5_summary_dashboard.png', dpi=150, bbox_inches='tight')
plt.show()


# ══════════════════════════════════════════════════════════════════════════
# FINAL SUMMARY
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 80)
print("🏆 EXECUTION COMPLETE — ALL VISUALIZATIONS GENERATED")
print("=" * 80)
print(f"""
📁 Output files:
   • viz1_loss_curves.png              — Overlaid training & PDE residual losses
   • viz2_prediction_vs_truth.png      — Contour plots: exact vs predicted vs error
   • viz3_feature_analysis_xai.png     — Activation maps & feature distributions (XAI)
   • viz4_generalization.png           — Performance on unseen grid
   • viz5_summary_dashboard.png        — Comprehensive comparison dashboard

📊 Key Results:
   CPINN  — L²: {cpinn_l2:.6e}, Params: {cpinn.count_parameters():,}, Time: {cpinn_time:.1f}s
   QAPINN — L²: {qapinn_l2:.6e}, Params: {qapinn.count_parameters():,}, Time: {qapinn_time:.1f}s
   Parameter reduction: {reduction:+.1f}%
""")
