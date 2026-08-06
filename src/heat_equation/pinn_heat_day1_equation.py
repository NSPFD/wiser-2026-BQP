"""
Classical PINN for 1D Heat Equation
∂u/∂t = α ∂²u/∂x²

IC: u(x, 0) = sin(πx)
BC: u(0, t) = u(1, t) = 0
Analytical: u(x, t) = sin(πx) * exp(-απ²t)
"""

import numpy as np
from pathlib import Path
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

torch.manual_seed(42)
np.random.seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

_ROOT = Path(__file__).resolve().parents[2]
_OUT = _ROOT / "exp_and_results" / "heat_equation"
_OUT.mkdir(parents=True, exist_ok=True)

alpha = 0.1
L = 1.0
T = 0.5

n_ic = 100
n_bc = 100
n_colloc = 10000
n_neurons = 40
n_hidden = 4
n_iters = 20000
lr = 1e-3

class PINN(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        shapes = [2] + [n_neurons] * n_hidden + [1]
        for i in range(len(shapes) - 1):
            layer = nn.Linear(shapes[i], shapes[i+1])
            nn.init.xavier_normal_(layer.weight)
            nn.init.zeros_(layer.bias)
            layers.append(layer)
        self.layers = nn.ModuleList(layers)

    def forward(self, x, t):
        h = torch.cat([x, t], dim=1)
        for layer in self.layers[:-1]:
            h = torch.tanh(layer(h))
        return self.layers[-1](h)

model = PINN().to(device)

def analytical(x, t):
    return torch.sin(np.pi * x) * torch.exp(-alpha * np.pi**2 * t)

x_ic = torch.rand(n_ic, 1, device=device) * L
t_ic = torch.zeros(n_ic, 1, device=device)
u_ic = analytical(x_ic, t_ic)

x_bc_l = torch.zeros(n_bc // 2, 1, device=device)
x_bc_r = torch.ones(n_bc // 2, 1, device=device)
t_bc = torch.rand(n_bc // 2, 1, device=device) * T
x_bc = torch.cat([x_bc_l, x_bc_r], dim=0)
t_bc = torch.cat([t_bc, t_bc], dim=0)
u_bc = torch.zeros(n_bc, 1, device=device)

x_col = torch.rand(n_colloc, 1, device=device) * L
t_col = torch.rand(n_colloc, 1, device=device) * T
x_col.requires_grad_(True)
t_col.requires_grad_(True)

optimizer = torch.optim.Adam(model.parameters(), lr=lr)

print(f"{'Iter':>6} | {'Loss':>12} | {'IC':>12} | {'BC':>12} | {'PDE':>12}")
print("-" * 60)

for i in range(1, n_iters + 1):
    optimizer.zero_grad()

    u_pred_ic = model(x_ic, t_ic)
    loss_ic = torch.mean((u_pred_ic - u_ic) ** 2)

    u_pred_bc = model(x_bc, t_bc)
    loss_bc = torch.mean((u_pred_bc - u_bc) ** 2)

    u_pred_col = model(x_col, t_col)
    grads = torch.autograd.grad(
        u_pred_col, [x_col, t_col],
        grad_outputs=torch.ones_like(u_pred_col),
        create_graph=True
    )
    u_x = grads[0]
    u_t = grads[1]
    u_xx = torch.autograd.grad(
        u_x, x_col,
        grad_outputs=torch.ones_like(u_x),
        create_graph=True
    )[0]
    loss_pde = torch.mean((u_t - alpha * u_xx) ** 2)

    loss = loss_ic + loss_bc + loss_pde
    loss.backward()
    optimizer.step()

    if i % 1000 == 0:
        print(f"{i:6d} | {loss.item():12.6e} | {loss_ic.item():12.6e} | {loss_bc.item():12.6e} | {loss_pde.item():12.6e}")

print("\nEvaluating...")
model.eval()
with torch.no_grad():
    x_test = torch.linspace(0, L, 200, device=device).reshape(-1, 1)
    t_test = torch.linspace(0, T, 100, device=device).reshape(-1, 1)

    X, T_mesh = torch.meshgrid(x_test.flatten(), t_test.flatten(), indexing='ij')
    X_f = X.reshape(-1, 1)
    T_f = T_mesh.reshape(-1, 1)
    U_pred = model(X_f, T_f).reshape(200, 100)
    U_exact = analytical(X, T_mesh)

    rel_l2 = torch.norm(U_pred - U_exact) / torch.norm(U_exact)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Relative L2 error: {rel_l2.item():.6e}")
    print(f"Trainable params: {n_params}")

    X_np = X.cpu().numpy()
    T_np = T_mesh.cpu().numpy()
    U_exact_np = U_exact.cpu().numpy()
    U_pred_np = U_pred.cpu().numpy()

    plt.figure(figsize=(15, 4))
    plt.subplot(1, 3, 1)
    plt.pcolormesh(X_np, T_np, U_exact_np, shading='auto')
    plt.colorbar(); plt.xlabel('x'); plt.ylabel('t'); plt.title('Analytical')

    plt.subplot(1, 3, 2)
    plt.pcolormesh(X_np, T_np, U_pred_np, shading='auto')
    plt.colorbar(); plt.xlabel('x'); plt.ylabel('t'); plt.title('PINN')

    plt.subplot(1, 3, 3)
    plt.pcolormesh(X_np, T_np, np.abs(U_pred_np - U_exact_np), shading='auto')
    plt.colorbar(); plt.xlabel('x'); plt.ylabel('t'); plt.title('|Error|')
    plt.tight_layout()
    plt.savefig(str(_OUT / 'pinn_heat_equation_results.png'), dpi=150)
    plt.close()
    print("Saved pinn_heat_equation_results.png")

    plt.figure(figsize=(10, 5))
    for t_val in [0.0, 0.1, 0.25, 0.5]:
        t_t = torch.full_like(x_test, t_val)
        u_ex = analytical(x_test, t_t)
        u_pr = model(x_test, t_t)
        plt.plot(x_test.cpu(), u_ex.cpu(), '-', lw=2, label=f't={t_val:.2f} exact')
        plt.plot(x_test.cpu(), u_pr.cpu(), '--', lw=2, label=f't={t_val:.2f} PINN')
    plt.xlabel('x'); plt.ylabel('u(x,t)'); plt.legend(); plt.grid(alpha=0.3)
    plt.savefig(str(_OUT / 'pinn_heat_time_slices.png'), dpi=150)
    plt.close()
    print("Saved pinn_heat_time_slices.png")
    print("Done!")
