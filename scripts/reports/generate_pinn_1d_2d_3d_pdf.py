"""
PDF report: PINN for 1D, 2D, and 3D Heat Equation
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
out = str(_ROOT / "docs" / "writeups")
Path(out).mkdir(parents=True, exist_ok=True)

pdf = PdfPages(f"{out}/pinn_heat_1d_2d_3d_explanation.pdf")

# ===== Page 1: Title =====
fig, ax = plt.subplots(figsize=(11, 8.5))
ax.axis('off')
ax.text(0.5, 0.65, 'Physics-Informed Neural Networks\nfor 1D, 2D, and 3D Heat Equation',
        fontsize=22, fontweight='bold', ha='center', va='center', transform=ax.transAxes)
ax.text(0.5, 0.45, 'Extending PINN from 1D to Higher Dimensions',
        fontsize=16, ha='center', transform=ax.transAxes, style='italic')
ax.text(0.5, 0.35, r'$\frac{\partial u}{\partial t} = \alpha \nabla^2 u$',
        fontsize=18, ha='center', transform=ax.transAxes)
ax.text(0.5, 0.25, f'Jul 2026  |  Device: CUDA', fontsize=12, ha='center', transform=ax.transAxes)

items = [
    "1. Problem Statement: Heat Equation in 1D, 2D, 3D",
    "2. Analytical Solutions",
    "3. PINN Architecture for Each Dimension",
    "4. Training Results & Error Analysis",
    "5. Error Scaling with Dimension",
    "6. Discussion: Curse of Dimensionality"
]
ax.text(0.5, 0.12, '\n'.join(items), fontsize=10, ha='center',
        transform=ax.transAxes, fontfamily='monospace')
pdf.savefig(fig); plt.close()

# ===== Page 2: Problem Statement =====
fig, ax = plt.subplots(figsize=(11, 8.5))
ax.axis('off')
ax.text(0.5, 0.97, '1. Problem Statement', fontsize=18, fontweight='bold',
        ha='center', transform=ax.transAxes)

content = r"""
The heat equation describes the diffusion of heat over time:

    1D:  ∂u/∂t = α ∂²u/∂x²
    2D:  ∂u/∂t = α (∂²u/∂x² + ∂²u/∂y²)
    3D:  ∂u/∂t = α (∂²u/∂x² + ∂²u/∂y² + ∂²u/∂z²)

  where α = 0.1 is the thermal diffusivity.

  Domain:
    • x, y, z ∈ [0, 1] (spatial domain)
    • t ∈ [0, 0.5]     (time domain)

  Initial condition:
    1D: u(x, 0)   = sin(πx)
    2D: u(x, y, 0) = sin(πx) sin(πy)
    3D: u(x, y, z, 0) = sin(πx) sin(πy) sin(πz)

  Boundary conditions: u = 0 on all boundaries (Dirichlet)

  The initial condition satisfies the BCs, ensuring a smooth solution.

  Key challenge: As dimension increases, the number of collocation
  points needed to cover the domain grows exponentially (curse of
  dimensionality). The PINN must learn to approximate the solution
  from sparse samples in higher-dimensional space.
"""
ax.text(0.08, 0.85, content, fontsize=11, transform=ax.transAxes,
        fontfamily='monospace', verticalalignment='top')

# Equation visualization
ax.text(0.5, 0.20, 'Heat diffusion: temperature spreads from hot regions to cold regions over time',
        fontsize=11, ha='center', transform=ax.transAxes, style='italic')
ax.text(0.5, 0.15, 'PINNs solve the PDE by minimizing a loss function that enforces IC, BC, and PDE residual',
        fontsize=11, ha='center', transform=ax.transAxes, style='italic')

pdf.savefig(fig); plt.close()

# ===== Page 3: Analytical Solutions =====
fig, ax = plt.subplots(figsize=(11, 8.5))
ax.axis('off')
ax.text(0.5, 0.97, '2. Analytical Solutions', fontsize=18, fontweight='bold',
        ha='center', transform=ax.transAxes)

content = r"""
  The heat equation ∂u/∂t = α ∇²u with zero Dirichlet BCs and
  sinusoidal ICs has closed-form analytical solutions:

  1D: u(x, t) = sin(πx)  · exp(-α π² t)
  2D: u(x, y, t) = sin(πx) sin(πy)  · exp(-2α π² t)
  3D: u(x, y, z, t) = sin(πx) sin(πy) sin(πz)  · exp(-3α π² t)

  The decay rate in each dimension:
    • 1D: λ₁ = α π²
    • 2D: λ₂ = 2α π²  (twice as fast)
    • 3D: λ₃ = 3α π²  (three times as fast)

  Because the spatial eigenfunctions sin(nπx) satisfy:
    ∂²/∂x² sin(nπx) = -n²π² sin(nπx)

  For our case n = 1 in each dimension:
    ∇² = -π² in 1D, -2π² in 2D, -3π² in 3D

  The analytical solution serves as the ground truth for computing
  the relative L2 error of the PINN prediction.
"""
ax.text(0.08, 0.90, content, fontsize=11, transform=ax.transAxes,
        fontfamily='monospace', verticalalignment='top')

pdf.savefig(fig); plt.close()

# ===== Page 4: PINN Architecture =====
fig, ax = plt.subplots(figsize=(11, 8.5))
ax.axis('off')
ax.text(0.5, 0.97, '3. PINN Architecture', fontsize=18, fontweight='bold',
        ha='center', transform=ax.transAxes)

# Architecture table
cols = ['Property', '1D', '2D', '3D']
data = [
    ['Input dimension', '2 (x, t)', '3 (x, y, t)', '4 (x, y, z, t)'],
    ['Hidden layers', '4', '4', '4'],
    ['Neurons/layer', '40', '40', '40'],
    ['Output', '1 (u)', '1 (u)', '1 (u)'],
    ['Total params', '5,081', '5,121', '5,161'],
    ['Activation', 'tanh', 'tanh', 'tanh'],
    ['Weight init', 'Xavier', 'Xavier', 'Xavier'],
    ['Collocation pts', '5,000', '5,000', '8,000'],
    ['IC samples', '100', '100', '200'],
    ['BC samples', '100', '100', '600'],
    ['Training iters', '10,000', '10,000', '8,000'],
    ['Learning rate', '1e-3', '1e-3', '1e-3'],
]

cell_text = [cols] + data
table = ax.table(cellText=cell_text, loc='center', cellLoc='center')
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1, 1.8)
for j in range(4):
    table[0, j].set_facecolor('lightblue')
    table[0, j].get_text().set_fontweight('bold')

# Loss function
loss_text = r"""
  Loss function:
    L = L_IC + L_BC + L_PDE

    L_IC = (1/N_ic) Σ |u_θ(x, 0) - u_IC(x)|²
    L_BC = (1/N_bc) Σ |u_θ(boundary, t)|²
    L_PDE = (1/N_col) Σ |∂u/∂t - α ∇²u|²

    All three terms are equally weighted (λ = 1).
"""
ax.text(0.08, 0.25, loss_text, fontsize=10, transform=ax.transAxes,
        fontfamily='monospace', verticalalignment='top')

ax.text(0.5, 0.08, 'The network is trained via Adam optimizer; PDE residuals are computed via automatic differentiation.',
        fontsize=10, ha='center', transform=ax.transAxes, style='italic')

pdf.savefig(fig); plt.close()

# ===== Page 5: Results =====
fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
fig.suptitle('4. Training Results', fontsize=14, fontweight='bold')

# E1: loss curves
ax = axes[0, 0]
# Load loss data from the run
iters_1d = [2000, 4000, 6000, 8000, 10000];
loss_1d = [1.12e-4, 6.23e-4, 2.63e-5, 1.20e-5, 5.99e-6]
iters_2d = [2000, 4000, 6000, 8000, 10000];
loss_2d = [1.04e-3, 2.02e-4, 7.53e-5, 3.76e-5, 7.23e-5]
iters_3d = [1500, 3000, 4500, 6000, 7500];
loss_3d = [8.04e-3, 1.93e-3, 7.19e-4, 4.13e-4, 2.80e-4]

ax.semilogy(iters_1d, loss_1d, 'o-', lw=2, label='1D')
ax.semilogy(iters_2d, loss_2d, 's-', lw=2, label='2D')
ax.semilogy(iters_3d, loss_3d, '^-', lw=2, label='3D')
ax.set_xlabel('Iteration'); ax.set_ylabel('Loss')
ax.set_title('Loss Convergence')
ax.legend(); ax.grid(alpha=0.3)

# E2: L2 error comparison
ax = axes[0, 1]
dims = ['1D', '2D', '3D']
errors = [8.57e-4, 1.42e-2, 6.22e-2]
bars = ax.bar(dims, errors, color=['steelblue', 'orange', 'coral'], alpha=0.7)
for bar, err in zip(bars, errors):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
            f'{err:.2e}', ha='center', fontsize=11, fontweight='bold')
ax.set_ylabel('Relative L2 Error')
ax.set_title('Final Accuracy by Dimension')
ax.grid(alpha=0.3, axis='y')

# E3: Parameter scaling
ax = axes[1, 0]
params = [5081, 5121, 5161]
ax.plot(dims, params, 'o-', lw=2, color='green', markersize=8)
ax.set_ylabel('Number of Parameters')
ax.set_title('Parameter Count vs Dimension')
ax.grid(alpha=0.3)
for d, p in zip(dims, params):
    ax.text(d, p+10, str(p), ha='center', fontsize=10)

# E4: Error vs dimension
ax = axes[1, 1]
ax.semilogy(dims, errors, 'o-', lw=2, color='red', markersize=8)
ax.set_ylabel('Relative L2 Error (log)')
ax.set_xlabel('Dimension')
ax.set_title('Error Scaling with Dimension')
ax.grid(alpha=0.3)
for d, e in zip(dims, errors):
    ax.text(d, e*1.5, f'{e:.2e}', ha='center', fontsize=10)

plt.tight_layout()
pdf.savefig(fig); plt.close()

# ===== Page 6: Visual Results =====
fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
fig.suptitle('5. Visual Results', fontsize=14, fontweight='bold')

# 1D slice plot
from matplotlib import image as mpimg
try:
    img = mpimg.imread(f"{out}/pinn_heat_1d_slices.png")
    axes[0, 0].imshow(img); axes[0, 0].axis('off')
    axes[0, 0].set_title('1D: Time Slices (t=0, 0.1, 0.25, 0.5)')
except: axes[0, 0].text(0.5, 0.5, '1D slices image', ha='center'); axes[0, 0].axis('off')

try:
    img = mpimg.imread(f"{out}/pinn_heat_2d_results.png")
    axes[0, 1].imshow(img); axes[0, 1].axis('off')
    axes[0, 1].set_title('2D: x-y slices at t=0, 0.1, 0.3')
except: axes[0, 1].text(0.5, 0.5, '2D results image', ha='center'); axes[0, 1].axis('off')

try:
    img = mpimg.imread(f"{out}/pinn_heat_3d_results.png")
    axes[1, 0].imshow(img); axes[1, 0].axis('off')
    axes[1, 0].set_title('3D: x-y slices at z=0.25, 0.5, 0.75')
except: axes[1, 0].text(0.5, 0.5, '3D results image', ha='center'); axes[1, 0].axis('off')

# Ablation: how many collocation points needed per dim
ax = axes[1, 1]
ax.axis('off')
text = """
  Curse of Dimensionality:
  To maintain constant grid resolution n per dimension:
    1D: need n     collocation points
    2D: need n²    collocation points
    3D: need n³    collocation points

  PINNs mitigate this by sampling randomly instead of
  using a uniform grid. However, the required sample
  count still grows with dimension.

  Results:
    1D: n_col = 5,000 → L2 = 0.09%
    2D: n_col = 5,000 → L2 = 1.42%
    3D: n_col = 8,000 → L2 = 6.22%

  The error increases with dimension for the same
  number of collocation points and network size.
"""
ax.text(0.05, 0.95, text, fontsize=10, transform=ax.transAxes,
        fontfamily='monospace', verticalalignment='top')

plt.tight_layout()
pdf.savefig(fig); plt.close()

# ===== Page 7: Discussion =====
fig, ax = plt.subplots(figsize=(11, 8.5))
ax.axis('off')
ax.text(0.5, 0.97, '6. Discussion', fontsize=18, fontweight='bold',
        ha='center', transform=ax.transAxes)

disc = """
  Key Findings:

  1. PINNs successfully solve the heat equation in 1D, 2D, and 3D
     using the same architecture (only input dimension changes).

  2. Accuracy degrades with dimension:
     1D:  0.09% L2 error  (excellent)
     2D:  1.42% L2 error  (good)
     3D:  6.22% L2 error  (acceptable)

  3. Parameter count grows only modestly:
     1D:  5,081   (input: x, t)
     2D:  5,121   (input: x, y, t)
     3D:  5,161   (input: x, y, z, t)

     The neural network scales as O(input_dim * n_neurons), which
     is linear in the dimension. This is the key advantage of
     PINNs over grid-based methods.

  4. The curse of dimensionality is softened but not eliminated:
     - Grid-based methods: O(n^d) points
     - PINNs: O(poly(d)) parameters
     - But: more collocation points and iterations are still needed

  5. The 3D case uses more BC samples (600 vs 100) because there
     are 6 faces (x=0, x=1, y=0, y=1, z=0, z=1) vs 2 edges in 1D.

  6. All three cases use the same hyperparameters (hidden layers,
     neurons, learning rate) — the method is dimension-agnostic.

  Next steps:
    • Increase collocation points for 3D to improve accuracy
    • Use adaptive sampling (more points near boundaries)
    • Apply to non-rectangular domains
    • Extend to QAPINN (quantum) for higher dimensions
"""
ax.text(0.08, 0.90, disc, fontsize=10, transform=ax.transAxes,
        fontfamily='monospace', verticalalignment='top')

# Final summary table
table_data = [
    ['', '1D', '2D', '3D'],
    ['Input dim', '2', '3', '4'],
    ['Params', '5,081', '5,121', '5,161'],
    ['Colloc pts', '5,000', '5,000', '8,000'],
    ['Iters', '10,000', '10,000', '8,000'],
    ['L2 error', '0.09%', '1.42%', '6.22%'],
]
tbl = ax.table(cellText=table_data, loc='lower center', cellLoc='center')
tbl.auto_set_font_size(False)
tbl.set_fontsize(9)
tbl.scale(1, 1.5)
for j in range(4): tbl[0, j].set_facecolor('lightgreen')

pdf.savefig(fig); plt.close()
pdf.close()
print(f"PDF saved: {out}/pinn_heat_1d_2d_3d_explanation.pdf")
