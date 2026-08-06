"""
Quantum-Assisted PINN (QAPINN) for 1D Heat Equation
∂u/∂t = α ∂²u/∂x²

Architecture: Classical input → VQC (quantum hidden layer) → Classical hidden layers → Output

IC: u(x, 0) = sin(πx)
BC: u(0, t) = u(1, t) = 0
Analytical: u(x, t) = sin(πx) * exp(-απ²t)
"""

import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import pennylane as qml
import matplotlib.pyplot as plt

torch.manual_seed(42)
np.random.seed(42)

_ROOT = Path(__file__).resolve().parents[2]
_OUT = _ROOT / "exp_and_results" / "heat_equation"
_OUT.mkdir(parents=True, exist_ok=True)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

alpha = 0.1; L = 1.0; T = 0.5

n_ic = 50; n_bc = 50; n_colloc = 500
n_neurons = 16; n_hidden = 2
n_iters = 2000; lr = 1e-3

n_qubits = 10; n_qlayers = 2

dev = qml.device('default.qubit', wires=n_qubits)

@qml.qnode(dev, interface='torch', diff_method='backprop')
def quantum_circuit(inputs, weights):
    x_vals = inputs[:, 0] if inputs.dim() > 1 else inputs[0]
    t_vals = inputs[:, 1] if inputs.dim() > 1 else inputs[1]
    for i in range(n_qubits):
        qml.RY(x_vals * np.pi, wires=i)
        qml.RZ(t_vals * np.pi, wires=i)
    for l in range(n_qlayers):
        for i in range(n_qubits):
            qml.RY(weights[l, i, 0], wires=i)
            qml.RZ(weights[l, i, 1], wires=i)
        for i in range(n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
    return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

weight_shapes = {"weights": (n_qlayers, n_qubits, 2)}

class QAPINN(nn.Module):
    def __init__(self):
        super().__init__()
        self.qlayer = qml.qnn.TorchLayer(quantum_circuit, weight_shapes)
        shapes = [n_qubits] + [n_neurons] * n_hidden + [1]
        layers = []
        for i in range(len(shapes) - 1):
            layer = nn.Linear(shapes[i], shapes[i + 1])
            nn.init.xavier_normal_(layer.weight)
            nn.init.zeros_(layer.bias)
            layers.append(layer)
        self.classical_layers = nn.ModuleList(layers)

    def forward(self, x, t):
        h = torch.cat([x, t], dim=1)
        h = self.qlayer(h.cpu()).to(h.device)
        for layer in self.classical_layers[:-1]:
            h = torch.tanh(layer(h))
        return self.classical_layers[-1](h)

model = QAPINN().to(device)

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

n_params = sum(p.numel() for p in model.parameters())
q_params = sum(p.numel() for n, p in model.named_parameters() if 'qlayer' in n)
print(f"Params: {n_params} (quantum: {q_params}, classical: {n_params - q_params})")
print(f"{'Iter':>6} | {'Loss':>12} | {'IC':>12} | {'BC':>12} | {'PDE':>12} | {'Time':>8}")
print("-" * 72)

t0 = time.time()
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
    u_x, u_t = grads[0], grads[1]
    u_xx = torch.autograd.grad(
        u_x, x_col,
        grad_outputs=torch.ones_like(u_x),
        create_graph=True
    )[0]
    loss_pde = torch.mean((u_t - alpha * u_xx) ** 2)
    loss = loss_ic + loss_bc + loss_pde
    loss.backward()
    optimizer.step()
    if i % 200 == 0:
        dt = time.time() - t0
        print(f"{i:6d} | {loss.item():12.6e} | {loss_ic.item():12.6e} | {loss_bc.item():12.6e} | {loss_pde.item():12.6e} | {dt:7.1f}s")

print(f"\nTotal training time: {time.time() - t0:.1f}s")
print("Evaluating...")
model.eval()
with torch.no_grad():
    x_test = torch.linspace(0, L, 200, device=device).reshape(-1, 1)
    t_test = torch.linspace(0, T, 100, device=device).reshape(-1, 1)
    X, T_mesh = torch.meshgrid(x_test.flatten(), t_test.flatten(), indexing='ij')
    X_f, T_f = X.reshape(-1, 1), T_mesh.reshape(-1, 1)
    U_pred = model(X_f, T_f).reshape(200, 100)
    U_exact = analytical(X, T_mesh)
    rel_l2 = torch.norm(U_pred - U_exact) / torch.norm(U_exact)
    print(f"Relative L2 error: {rel_l2.item():.6e}")
    print(f"Total params: {n_params} (Quantum: {q_params}, Classical: {n_params - q_params})")

    X_np, T_np = X.cpu().numpy(), T_mesh.cpu().numpy()
    U_en, U_pn = U_exact.cpu().numpy(), U_pred.cpu().numpy()

    plt.figure(figsize=(15, 4))
    for k, (title, data) in enumerate([
        ('Analytical', U_en), ('QAPINN', U_pn), ('|Error|', np.abs(U_pn - U_en))
    ]):
        plt.subplot(1, 3, k + 1)
        plt.pcolormesh(X_np, T_np, data, shading='auto')
        plt.colorbar(); plt.xlabel('x'); plt.ylabel('t'); plt.title(title)
    plt.tight_layout()
    plt.savefig(str(_OUT / 'qapinn_heat_equation_results.png'), dpi=150)
    plt.close()
    print("Saved qapinn_heat_equation_results.png")

    plt.figure(figsize=(10, 5))
    for t_val in [0.0, 0.1, 0.25, 0.5]:
        t_t = torch.full_like(x_test, t_val)
        u_ex = analytical(x_test, t_t).cpu()
        u_pr = model(x_test, t_t).cpu()
        plt.plot(x_test.cpu(), u_ex, '-', lw=2, label=f't={t_val:.2f} exact')
        plt.plot(x_test.cpu(), u_pr, '--', lw=2, label=f't={t_val:.2f} QAPINN')
    plt.xlabel('x'); plt.ylabel('u(x,t)'); plt.legend(); plt.grid(alpha=0.3)
    plt.savefig(str(_OUT / 'qapinn_heat_time_slices.png'), dpi=150)
    plt.close()
    print("Saved qapinn_heat_time_slices.png")
    print("Done!")
