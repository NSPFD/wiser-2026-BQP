"""
PINN for 1D, 2D, and 3D Heat Equation
∂u/∂t = α ∇²u

IC: u(x,0) = sin(πx) (1D), sin(πx)sin(πy) (2D), sin(πx)sin(πy)sin(πz) (3D)
BC: u=0 on all boundaries
Analytical:
  u(x,t) = sin(πx) * exp(-απ²t)
  u(x,y,t) = sin(πx) sin(πy) * exp(-2απ²t)
  u(x,y,z,t) = sin(πx) sin(πy) sin(πz) * exp(-3απ²t)
"""

import numpy as np
from pathlib import Path
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

torch.manual_seed(42)
np.random.seed(42)

_ROOT = Path(__file__).resolve().parents[2]
_OUT = _ROOT / "exp_and_results" / "heat_equation"
_OUT.mkdir(parents=True, exist_ok=True)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

alpha = 0.1
L = 1.0
T = 0.5

n_ic = 100
n_bc = 100
n_colloc = 5000
n_neurons = 40
n_hidden = 4
n_iters = 10000
lr = 1e-3

class PINN(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        layers = []
        shapes = [input_dim] + [n_neurons] * n_hidden + [1]
        for i in range(len(shapes) - 1):
            layer = nn.Linear(shapes[i], shapes[i+1])
            nn.init.xavier_normal_(layer.weight)
            nn.init.zeros_(layer.bias)
            layers.append(layer)
        self.layers = nn.ModuleList(layers)

    def forward(self, *args):
        h = torch.cat(args, dim=1)
        for layer in self.layers[:-1]:
            h = torch.tanh(layer(h))
        return self.layers[-1](h)

# =========================================================================
# 1D Heat Equation
# =========================================================================
print("\n" + "="*60)
print(" 1D HEAT EQUATION")
print("="*60)

model_1d = PINN(input_dim=2).to(device)

def analytical_1d(x, t):
    return torch.sin(np.pi * x) * torch.exp(-alpha * np.pi**2 * t)

x_ic = torch.rand(n_ic, 1, device=device) * L
t_ic = torch.zeros(n_ic, 1, device=device)
u_ic_1d = analytical_1d(x_ic, t_ic)

x_bc_l = torch.zeros(n_bc // 2, 1, device=device)
x_bc_r = torch.ones(n_bc // 2, 1, device=device)
t_bc = torch.rand(n_bc // 2, 1, device=device) * T
x_bc = torch.cat([x_bc_l, x_bc_r], dim=0)
t_bc = torch.cat([t_bc, t_bc], dim=0)
u_bc = torch.zeros(n_bc, 1, device=device)

x_col = torch.rand(n_colloc, 1, device=device) * L; x_col.requires_grad_(True)
t_col = torch.rand(n_colloc, 1, device=device) * T; t_col.requires_grad_(True)

optimizer = torch.optim.Adam(model_1d.parameters(), lr=lr)
print(f"{'Iter':>6} | {'Loss':>12} | {'IC':>12} | {'BC':>12} | {'PDE':>12}")
print("-" * 60)

for i in range(1, n_iters + 1):
    optimizer.zero_grad()
    u_pred_ic = model_1d(x_ic, t_ic)
    loss_ic = torch.mean((u_pred_ic - u_ic_1d) ** 2)
    u_pred_bc = model_1d(x_bc, t_bc)
    loss_bc = torch.mean((u_pred_bc - u_bc) ** 2)
    u_pred_col = model_1d(x_col, t_col)
    grads = torch.autograd.grad(u_pred_col, [x_col, t_col],
        grad_outputs=torch.ones_like(u_pred_col), create_graph=True)
    u_x, u_t = grads[0], grads[1]
    u_xx = torch.autograd.grad(u_x, x_col,
        grad_outputs=torch.ones_like(u_x), create_graph=True)[0]
    loss_pde = torch.mean((u_t - alpha * u_xx) ** 2)
    loss = loss_ic + loss_bc + loss_pde
    loss.backward()
    optimizer.step()
    if i % 2000 == 0:
        print(f"{i:6d} | {loss.item():12.6e} | {loss_ic.item():12.6e} | {loss_bc.item():12.6e} | {loss_pde.item():12.6e}")

model_1d.eval()
with torch.no_grad():
    x_test = torch.linspace(0, L, 200, device=device).reshape(-1, 1)
    t_test = torch.linspace(0, T, 100, device=device).reshape(-1, 1)
    X, T_mesh = torch.meshgrid(x_test.flatten(), t_test.flatten(), indexing='ij')
    U_pred = model_1d(X.reshape(-1, 1), T_mesh.reshape(-1, 1)).reshape(200, 100)
    U_exact = analytical_1d(X, T_mesh)
    rel_l2 = torch.norm(U_pred - U_exact) / torch.norm(U_exact)
    print(f"\n1D Relative L2 error: {rel_l2.item():.6e}")

    plt.figure(figsize=(15, 4))
    plt.subplot(1, 3, 1)
    plt.pcolormesh(X.cpu(), T_mesh.cpu(), U_exact.cpu(), shading='auto')
    plt.colorbar(); plt.xlabel('x'); plt.ylabel('t'); plt.title('1D Analytical')
    plt.subplot(1, 3, 2)
    plt.pcolormesh(X.cpu(), T_mesh.cpu(), U_pred.cpu(), shading='auto')
    plt.colorbar(); plt.xlabel('x'); plt.ylabel('t'); plt.title('1D PINN')
    plt.subplot(1, 3, 3)
    plt.pcolormesh(X.cpu(), T_mesh.cpu(), torch.abs(U_pred - U_exact).cpu(), shading='auto')
    plt.colorbar(); plt.xlabel('x'); plt.ylabel('t'); plt.title('1D |Error|')
    plt.tight_layout()
    plt.savefig(str(_OUT / 'pinn_heat_1d_results.png'), dpi=150)
    plt.close()
    print("Saved pinn_heat_1d_results.png")

    plt.figure(figsize=(10, 5))
    for t_val in [0.0, 0.1, 0.25, 0.5]:
        tt = torch.full_like(x_test, t_val)
        u_ex = analytical_1d(x_test, tt)
        u_pr = model_1d(x_test, tt)
        plt.plot(x_test.cpu(), u_ex.cpu(), '-', lw=2, label=f't={t_val:.2f} exact')
        plt.plot(x_test.cpu(), u_pr.cpu(), '--', lw=2, label=f't={t_val:.2f} PINN')
    plt.xlabel('x'); plt.ylabel('u(x,t)'); plt.legend(); plt.grid(alpha=0.3)
    plt.savefig(str(_OUT / 'pinn_heat_1d_slices.png'), dpi=150)
    plt.close()
    print("Saved pinn_heat_1d_slices.png")

# =========================================================================
# 2D Heat Equation
# =========================================================================
print("\n" + "="*60)
print(" 2D HEAT EQUATION")
print("="*60)

model_2d = PINN(input_dim=3).to(device)

def analytical_2d(x, y, t):
    return torch.sin(np.pi * x) * torch.sin(np.pi * y) * torch.exp(-2 * alpha * np.pi**2 * t)

x_ic = torch.rand(n_ic, 1, device=device) * L
y_ic = torch.rand(n_ic, 1, device=device) * L
t_ic = torch.zeros(n_ic, 1, device=device)
u_ic_2d = analytical_2d(x_ic, y_ic, t_ic)

# BCs: u=0 on x=0, x=1, y=0, y=1
n_bc_side = n_bc // 4
x_bc_x0 = torch.zeros(n_bc_side, 1, device=device)
y_bc_x0 = torch.rand(n_bc_side, 1, device=device) * L
x_bc_x1 = torch.ones(n_bc_side, 1, device=device)
y_bc_x1 = torch.rand(n_bc_side, 1, device=device) * L
x_bc_y0 = torch.rand(n_bc_side, 1, device=device) * L
y_bc_y0 = torch.zeros(n_bc_side, 1, device=device)
x_bc_y1 = torch.rand(n_bc_side, 1, device=device) * L
y_bc_y1 = torch.ones(n_bc_side, 1, device=device)

x_bc_2d = torch.cat([x_bc_x0, x_bc_x1, x_bc_y0, x_bc_y1])
y_bc_2d = torch.cat([y_bc_x0, y_bc_x1, y_bc_y0, y_bc_y1])
t_bc_2d = torch.rand(n_bc, 1, device=device) * T
u_bc_2d = torch.zeros(n_bc, 1, device=device)

x_col_2d = torch.rand(n_colloc, 1, device=device) * L; x_col_2d.requires_grad_(True)
y_col_2d = torch.rand(n_colloc, 1, device=device) * L; y_col_2d.requires_grad_(True)
t_col_2d = torch.rand(n_colloc, 1, device=device) * T; t_col_2d.requires_grad_(True)

optimizer = torch.optim.Adam(model_2d.parameters(), lr=lr)
print(f"{'Iter':>6} | {'Loss':>12} | {'IC':>12} | {'BC':>12} | {'PDE':>12}")
print("-" * 60)

for i in range(1, n_iters + 1):
    optimizer.zero_grad()
    u_pred_ic = model_2d(x_ic, y_ic, t_ic)
    loss_ic = torch.mean((u_pred_ic - u_ic_2d) ** 2)
    u_pred_bc = model_2d(x_bc_2d, y_bc_2d, t_bc_2d)
    loss_bc = torch.mean((u_pred_bc - u_bc_2d) ** 2)
    u_pred_col = model_2d(x_col_2d, y_col_2d, t_col_2d)
    grads = torch.autograd.grad(u_pred_col, [x_col_2d, y_col_2d, t_col_2d],
        grad_outputs=torch.ones_like(u_pred_col), create_graph=True)
    u_x, u_y, u_t = grads[0], grads[1], grads[2]
    u_xx = torch.autograd.grad(u_x, x_col_2d,
        grad_outputs=torch.ones_like(u_x), create_graph=True)[0]
    u_yy = torch.autograd.grad(u_y, y_col_2d,
        grad_outputs=torch.ones_like(u_y), create_graph=True)[0]
    loss_pde = torch.mean((u_t - alpha * (u_xx + u_yy)) ** 2)
    loss = loss_ic + loss_bc + loss_pde
    loss.backward()
    optimizer.step()
    if i % 2000 == 0:
        print(f"{i:6d} | {loss.item():12.6e} | {loss_ic.item():12.6e} | {loss_bc.item():12.6e} | {loss_pde.item():12.6e}")

model_2d.eval()
with torch.no_grad():
    ng = 50
    x_test = torch.linspace(0, L, ng, device=device).reshape(-1, 1)
    y_test = torch.linspace(0, L, ng, device=device).reshape(-1, 1)
    Xg, Yg = torch.meshgrid(x_test.flatten(), y_test.flatten(), indexing='ij')
    t_snapshots = [0.0, 0.1, 0.3]
    
    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    for row, t_val in enumerate(t_snapshots):
        tt = torch.full((ng*ng, 1), t_val, device=device)
        Xf = Xg.reshape(-1, 1); Yf = Yg.reshape(-1, 1)
        U_ex = analytical_2d(Xf, Yf, tt).reshape(ng, ng)
        U_pr = model_2d(Xf, Yf, tt).reshape(ng, ng)

        im0 = axes[row, 0].pcolormesh(Xg.cpu(), Yg.cpu(), U_ex.cpu(), shading='auto')
        axes[row, 0].set_title(f'Analytical t={t_val}')
        axes[row, 0].set_xlabel('x'); axes[row, 0].set_ylabel('y')
        plt.colorbar(im0, ax=axes[row, 0])

        im1 = axes[row, 1].pcolormesh(Xg.cpu(), Yg.cpu(), U_pr.cpu(), shading='auto')
        axes[row, 1].set_title(f'PINN t={t_val}')
        axes[row, 1].set_xlabel('x'); axes[row, 1].set_ylabel('y')
        plt.colorbar(im1, ax=axes[row, 1])

        err = torch.abs(U_ex - U_pr)
        im2 = axes[row, 2].pcolormesh(Xg.cpu(), Yg.cpu(), err.cpu(), shading='auto')
        axes[row, 2].set_title(f'|Error| t={t_val}')
        axes[row, 2].set_xlabel('x'); axes[row, 2].set_ylabel('y')
        plt.colorbar(im2, ax=axes[row, 2])

    plt.tight_layout()
    plt.savefig(str(_OUT / 'pinn_heat_2d_results.png'), dpi=150)
    plt.close()
    print("Saved pinn_heat_2d_results.png")

    rel_l2 = torch.norm(U_pr.reshape(-1) - U_ex.reshape(-1)) / torch.norm(U_ex.reshape(-1))
    print(f"2D Relative L2 error (t=0.3): {rel_l2.item():.6e}")

# =========================================================================
# 3D Heat Equation
# =========================================================================
print("\n" + "="*60)
print(" 3D HEAT EQUATION")
print("="*60)

model_3d = PINN(input_dim=4).to(device)

def analytical_3d(x, y, z, t):
    return (torch.sin(np.pi * x) * torch.sin(np.pi * y) * torch.sin(np.pi * z)
            * torch.exp(-3 * alpha * np.pi**2 * t))

n_ic_3d = 200
n_bc_3d = 600
n_colloc_3d = 8000
n_iters_3d = 8000

x_ic = torch.rand(n_ic_3d, 1, device=device) * L
y_ic = torch.rand(n_ic_3d, 1, device=device) * L
z_ic = torch.rand(n_ic_3d, 1, device=device) * L
t_ic = torch.zeros(n_ic_3d, 1, device=device)
u_ic_3d = analytical_3d(x_ic, y_ic, z_ic, t_ic)

# BCs: u=0 on all faces: x=0, x=1, y=0, y=1, z=0, z=1
n_bc_face = n_bc_3d // 6
def sample_face(axis, val):
    pts = torch.rand(n_bc_face, 3, device=device) * L
    pts[:, axis] = val
    return pts[:, 0:1], pts[:, 1:2], pts[:, 2:3]

all_x, all_y, all_z = [], [], []
for axis, val in [(0,0.0), (0,1.0), (1,0.0), (1,1.0), (2,0.0), (2,1.0)]:
    xs, ys, zs = sample_face(axis, val)
    all_x.append(xs); all_y.append(ys); all_z.append(zs)

x_bc_3d = torch.cat(all_x); y_bc_3d = torch.cat(all_y); z_bc_3d = torch.cat(all_z)
t_bc_3d = torch.rand(n_bc_3d, 1, device=device) * T
u_bc_3d = torch.zeros(n_bc_3d, 1, device=device)

x_col = torch.rand(n_colloc_3d, 1, device=device) * L; x_col.requires_grad_(True)
y_col = torch.rand(n_colloc_3d, 1, device=device) * L; y_col.requires_grad_(True)
z_col = torch.rand(n_colloc_3d, 1, device=device) * L; z_col.requires_grad_(True)
t_col = torch.rand(n_colloc_3d, 1, device=device) * T; t_col.requires_grad_(True)

optimizer = torch.optim.Adam(model_3d.parameters(), lr=lr)
print(f"{'Iter':>6} | {'Loss':>12} | {'IC':>12} | {'BC':>12} | {'PDE':>12}")
print("-" * 60)

for i in range(1, n_iters_3d + 1):
    optimizer.zero_grad()
    u_pred_ic = model_3d(x_ic, y_ic, z_ic, t_ic)
    loss_ic = torch.mean((u_pred_ic - u_ic_3d) ** 2)
    u_pred_bc = model_3d(x_bc_3d, y_bc_3d, z_bc_3d, t_bc_3d)
    loss_bc = torch.mean((u_pred_bc - u_bc_3d) ** 2)
    u_pred_col = model_3d(x_col, y_col, z_col, t_col)
    grads = torch.autograd.grad(u_pred_col, [x_col, y_col, z_col, t_col],
        grad_outputs=torch.ones_like(u_pred_col), create_graph=True)
    u_x, u_y, u_z, u_t = grads[0], grads[1], grads[2], grads[3]
    u_xx = torch.autograd.grad(u_x, x_col,
        grad_outputs=torch.ones_like(u_x), create_graph=True)[0]
    u_yy = torch.autograd.grad(u_y, y_col,
        grad_outputs=torch.ones_like(u_y), create_graph=True)[0]
    u_zz = torch.autograd.grad(u_z, z_col,
        grad_outputs=torch.ones_like(u_z), create_graph=True)[0]
    loss_pde = torch.mean((u_t - alpha * (u_xx + u_yy + u_zz)) ** 2)
    loss = loss_ic + loss_bc + loss_pde
    loss.backward()
    optimizer.step()
    if i % 1500 == 0:
        print(f"{i:6d} | {loss.item():12.6e} | {loss_ic.item():12.6e} | {loss_bc.item():12.6e} | {loss_pde.item():12.6e}")

model_3d.eval()
with torch.no_grad():
    ng = 30
    xs = torch.linspace(0, L, ng, device=device).reshape(-1, 1)
    ys = torch.linspace(0, L, ng, device=device).reshape(-1, 1)
    zs = torch.linspace(0, L, ng, device=device).reshape(-1, 1)
    t_val = 0.1

    Xg, Yg, Zg = torch.meshgrid(xs.flatten(), ys.flatten(), zs.flatten(), indexing='ij')
    pts = torch.stack([Xg.reshape(-1), Yg.reshape(-1), Zg.reshape(-1)], dim=1)
    tt = torch.full((pts.shape[0], 1), t_val, device=device)

    U_ex = analytical_3d(pts[:, 0:1], pts[:, 1:2], pts[:, 2:3], tt).reshape(ng, ng, ng)
    U_pr = model_3d(pts[:, 0:1], pts[:, 1:2], pts[:, 2:3], tt).reshape(ng, ng, ng)

    rel_l2 = torch.norm(U_pr - U_ex) / torch.norm(U_ex)
    print(f"3D Relative L2 error (t=0.1): {rel_l2.item():.6e}")

    # Plot slices at z = 0.25, 0.5, 0.75
    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    z_slices = [0.25, 0.5, 0.75]
    nz = ng - 1
    for row, z_val in enumerate(z_slices):
        zi = int(z_val * nz)
        U_ex_slice = U_ex[:, :, zi].cpu()
        U_pr_slice = U_pr[:, :, zi].cpu()
        err_slice = torch.abs(U_ex_slice - U_pr_slice)

        Xg2d = Xg[:, :, 0].cpu()
        Yg2d = Yg[:, :, 0].cpu()

        im0 = axes[row, 0].pcolormesh(Xg2d, Yg2d, U_ex_slice, shading='auto')
        axes[row, 0].set_title(f'Analytical z={z_val}'); axes[row, 0].set_xlabel('x'); axes[row, 0].set_ylabel('y')
        plt.colorbar(im0, ax=axes[row, 0])

        im1 = axes[row, 1].pcolormesh(Xg2d, Yg2d, U_pr_slice, shading='auto')
        axes[row, 1].set_title(f'PINN z={z_val}'); axes[row, 1].set_xlabel('x'); axes[row, 1].set_ylabel('y')
        plt.colorbar(im1, ax=axes[row, 1])

        im2 = axes[row, 2].pcolormesh(Xg2d, Yg2d, err_slice, shading='auto')
        axes[row, 2].set_title(f'|Error| z={z_val}'); axes[row, 2].set_xlabel('x'); axes[row, 2].set_ylabel('y')
        plt.colorbar(im2, ax=axes[row, 2])

    plt.tight_layout()
    plt.savefig(str(_OUT / 'pinn_heat_3d_results.png'), dpi=150)
    plt.close()
    print("Saved pinn_heat_3d_results.png")

# =========================================================================
# Summary
# =========================================================================
print("\n" + "="*60)
print(" SUMMARY")
print("="*60)

n_params_1d = sum(p.numel() for p in model_1d.parameters())
n_params_2d = sum(p.numel() for p in model_2d.parameters())
n_params_3d = sum(p.numel() for p in model_3d.parameters())

print(f"{'Dim':>5} | {'Input Size':>12} | {'Params':>8} | {'Iters':>8}")
print("-" * 40)
print(f"{'1D':>5} | {'2 (x,t)':>12} | {n_params_1d:>8} | {n_iters:>8}")
print(f"{'2D':>5} | {'3 (x,y,t)':>12} | {n_params_2d:>8} | {n_iters:>8}")
print(f"{'3D':>5} | {'4 (x,y,z,t)':>12} | {n_params_3d:>8} | {n_iters_3d:>8}")

print("\nOutput files:")
print("  pinn_heat_1d_results.png  |  pinn_heat_1d_slices.png")
print("  pinn_heat_2d_results.png")
print("  pinn_heat_3d_results.png")
print("Done!")
