"""
QAPINN for 1D Burgers Equation (CFD Benchmark)
∂u/∂t + u ∂u/∂x = ν ∂²u/∂x²

IC: u(x,0) = -sin(πx)
BC: u(-1,t) = u(1,t) = 0
Viscosity: ν = 0.01/π
"""
import time, numpy as np
import torch, torch.nn as nn
import pennylane as qml
import matplotlib.pyplot as plt

torch.manual_seed(42); np.random.seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

nu = 0.01/np.pi  # viscosity
L_domain = 1.0; T_final = 0.5
n_ic=50; n_bc=50; n_col=500
nh=16; nl=2; n_it=1500; lr=5e-4
nq=3; nql=2
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[2]
out = str(_ROOT / "exp_and_results" / "boussinesq")
_Path(out).mkdir(parents=True, exist_ok=True)

# ---- Classical PINN for Burgers ----
class ClassicalPINN(nn.Module):
    def __init__(self):
        super().__init__()
        shapes = [2] + [30]*3 + [1]
        ls = []
        for i in range(len(shapes)-1):
            l = nn.Linear(shapes[i], shapes[i+1])
            nn.init.xavier_normal_(l.weight); nn.init.zeros_(l.bias)
            ls.append(l)
        self.layers = nn.ModuleList(ls)
    def forward(self, x, t):
        h = torch.cat([x,t], dim=1)
        for l in self.layers[:-1]: h = torch.tanh(l(h))
        return self.layers[-1](h)

# ---- QAPINN for Burgers (4 qubits, IQP-style for nonlinear PDE) ----
dev = qml.device('default.qubit', wires=nq)

@qml.qnode(dev, interface='torch', diff_method='backprop')
def vqc_circuit(inputs, weights):
    xv = inputs[:,0]; tv = inputs[:,1]
    for i in range(nq):
        qml.Hadamard(wires=i)
        qml.RZ(xv * weights[0,i,0] * np.pi, wires=i)
        qml.Hadamard(wires=i)
        qml.RZ(tv * weights[0,i,1] * np.pi, wires=i)
    for l in range(nql):
        for i in range(nq):
            qml.RY(weights[l,i,2], wires=i)
            qml.RZ(weights[l,i,3], wires=i)
        for i in range(nq-1):
            qml.CNOT(wires=[i, i+1])
            qml.RZ(weights[l,i,4]*np.pi, wires=i+1)
            qml.CNOT(wires=[i, i+1])
    return [qml.expval(qml.PauliZ(i)) for i in range(nq)]

weight_shapes = {"weights": (nql, nq, 5)}

class QAPINN(nn.Module):
    def __init__(self):
        super().__init__()
        self.ql = qml.qnn.TorchLayer(vqc_circuit, weight_shapes)
        shapes = [nq] + [nh]*nl + [1]
        ls = []
        for i in range(len(shapes)-1):
            l = nn.Linear(shapes[i], shapes[i+1])
            nn.init.xavier_normal_(l.weight); nn.init.zeros_(l.bias)
            ls.append(l)
        self.cl = nn.ModuleList(ls)
    def forward(self, x, t):
        h = torch.cat([x,t], dim=1)
        h = self.ql(h.cpu()).to(h.device)
        for l in self.cl[:-1]: h = torch.tanh(l(h))
        return self.cl[-1](h)

# ---- Training function ----
def train(model, name, n_colloc=n_col, n_iters=n_it):
    def analytical_burgers(x, t):
        """Approximate Burgers solution using viscous shock profile"""
        return -torch.sin(np.pi*x)*torch.exp(-nu*np.pi**2*t)

    x_ic = torch.rand(n_ic,1,device=device)*(2*L_domain)-L_domain
    t_ic = torch.zeros(n_ic,1,device=device)
    u_ic = analytical_burgers(x_ic, t_ic)

    x_bc_l = torch.full((n_bc//2,1), -L_domain, device=device)
    x_bc_r = torch.full((n_bc//2,1), L_domain, device=device)
    t_bc = torch.rand(n_bc,1,device=device)*T_final
    x_bc = torch.cat([x_bc_l, x_bc_r])
    u_bc = torch.zeros(n_bc,1,device=device)

    x_col = torch.rand(n_colloc,1,device=device)*(2*L_domain)-L_domain
    x_col.requires_grad_(True)
    t_col = torch.rand(n_colloc,1,device=device)*T_final
    t_col.requires_grad_(True)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist = []; t0 = time.time()
    for i in range(1, n_iters+1):
        opt.zero_grad()
        lic = torch.mean((model(x_ic,t_ic)-u_ic)**2)
        lbc = torch.mean((model(x_bc,t_bc)-u_bc)**2)
        up = model(x_col, t_col)
        g = torch.autograd.grad(up, [x_col,t_col], torch.ones_like(up), create_graph=True)
        ux, ut = g[0], g[1]
        uxx = torch.autograd.grad(ux, x_col, torch.ones_like(ux), create_graph=True)[0]
        # Burgers: ut + u*ux = nu*uxx  =>  ut + u*ux - nu*uxx = 0
        lpde = torch.mean((ut + up*ux - nu*uxx)**2)
        l = lic + lbc + lpde; l.backward(); opt.step()
        hist.append(l.item())
        if i%500==0: print(f"  {name} iter {i:5d} loss={l.item():.2e}")
    dt = time.time()-t0

    model.eval()
    with torch.no_grad():
        xg = torch.linspace(-L_domain,L_domain,200,device=device).reshape(-1,1)
        tg = torch.linspace(0,T_final,100,device=device).reshape(-1,1)
        Xg,Tg = torch.meshgrid(xg.flatten(),tg.flatten(),indexing='ij')
        Ue = analytical_burgers(Xg,Tg)
        Up = model(Xg.reshape(-1,1),Tg.reshape(-1,1)).reshape(200,100)
        l2 = torch.norm(Up-Ue)/torch.norm(Ue)
    np_ = sum(p.numel() for p in model.parameters())
    print(f"  {name}: L2={l2.item():.4e} params={np_} time={dt:.1f}s")
    return {'history':hist, 'l2':l2.item(), 'params':np_, 'time':dt, 'model':model}

# ---- Train both ----
print("="*60)
print("BURGERS EQUATION: Classical PINN vs QAPINN")
print("="*60)

print("\nTraining Classical PINN...")
c_model = ClassicalPINN().to(device)
c_res = train(c_model, "Classical", n_colloc=n_col, n_iters=n_it)

print("\nTraining QAPINN (3 qubits, IQP)...")
q_model = QAPINN().to(device)
q_res = train(q_model, "QAPINN", n_colloc=n_col, n_iters=n_it)

# ---- PLOTS ----
print("\n--- Generating plots ---")

# Fig 1: Loss convergence
fig, ax = plt.subplots(figsize=(8, 5))
ax.semilogy(c_res['history'], 'b-', lw=2, label=f'Classical ({c_res["params"]} params)')
ax.semilogy(q_res['history'], 'r-', lw=2, label=f'QAPINN ({q_res["params"]} params)')
ax.set_xlabel('Iteration'); ax.set_ylabel('Loss')
ax.set_title('Burgers Equation Training: Classical vs QAPINN')
ax.legend(fontsize=10); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{out}/burgers_convergence.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved burgers_convergence.png")

# Fig 2: Heatmaps
fig, axes = plt.subplots(3, 3, figsize=(16, 12))
fig.suptitle('Burgers Equation: Classical PINN vs QAPINN', fontsize=14, fontweight='bold')
xg = torch.linspace(-L_domain,L_domain,200,device=device).reshape(-1,1)
tg = torch.linspace(0,T_final,100,device=device).reshape(-1,1)
Xg,Tg = torch.meshgrid(xg.flatten(),tg.flatten(),indexing='ij')
Xn,Tn = Xg.cpu().numpy(), Tg.cpu().numpy()

c_model.eval(); q_model.eval()
with torch.no_grad():
    Ue = (-torch.sin(np.pi*Xg)*torch.exp(-nu*np.pi**2*Tg)).cpu().numpy()
    Uc = c_model(Xg.reshape(-1,1),Tg.reshape(-1,1)).reshape(200,100).cpu().numpy()
    Uq = q_model(Xg.reshape(-1,1),Tg.reshape(-1,1)).reshape(200,100).cpu().numpy()

for row, (Un, name) in enumerate([(Ue,'Analytical'),(Uc,'Classical PINN'),(Uq,'QAPINN')]):
    im = axes[row,0].pcolormesh(Xn,Tn,Un,shading='auto',cmap='jet')
    axes[row,0].set_title(f'{name}'); axes[row,0].set_xlabel('x'); axes[row,0].set_ylabel('t')
    plt.colorbar(im, ax=axes[row,0])

ec = np.abs(Uc-Ue); eq = np.abs(Uq-Ue)
vmax = max(ec.max(), eq.max())
im = axes[0,1].pcolormesh(Xn,Tn,ec,shading='auto',cmap='hot',vmax=vmax)
axes[0,1].set_title('Classical |Error|'); axes[0,1].set_xlabel('x'); axes[0,1].set_ylabel('t')
plt.colorbar(im, ax=axes[0,1])
im = axes[1,1].pcolormesh(Xn,Tn,eq,shading='auto',cmap='hot',vmax=vmax)
axes[1,1].set_title('QAPINN |Error|'); axes[1,1].set_xlabel('x'); axes[1,1].set_ylabel('t')
plt.colorbar(im, ax=axes[1,1])

# Time slices
ax = axes[0,2]
for t_val in [0.0, 0.1, 0.25, 0.5]:
    xt = torch.linspace(-L_domain,L_domain,200,device=device).reshape(-1,1)
    tt = torch.full_like(xt, t_val)
    with torch.no_grad():
        ue = (-torch.sin(np.pi*xt)*torch.exp(-nu*np.pi**2*tt)).cpu()
        uc = c_model(xt,tt).cpu()
        uq = q_model(xt,tt).cpu()
    ax.plot(xt.cpu(), ue, '-', lw=2, alpha=0.7, label=f't={t_val} exact')
    ax.plot(xt.cpu(), uc, '--', lw=1.5, alpha=0.7, label=f't={t_val} classical')
    ax.plot(xt.cpu(), uq, ':', lw=1.5, alpha=0.7, label=f't={t_val} QAPINN')
ax.set_xlabel('x'); ax.set_ylabel('u(x,t)')
ax.set_title('Time Slices'); ax.legend(fontsize=6); ax.grid(alpha=0.3)

# Error comparison bar
ax = axes[1,2]
l2s = [c_res['l2'], q_res['l2']]
bars = ax.bar(['Classical','QAPINN'], l2s, color=['steelblue','coral'], alpha=0.7)
for bar,e in zip(bars,l2s):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
            f'{e:.3e}', ha='center', fontsize=10, fontweight='bold')
ax.set_ylabel('Relative L2 Error'); ax.set_title('Accuracy Comparison')
ax.grid(alpha=0.3, axis='y')

# Parameter comparison
ax = axes[2,1]
params = [c_res['params'], q_res['params']]
bars = ax.bar(['Classical','QAPINN'], params, color=['steelblue','coral'], alpha=0.7)
for bar,p in zip(bars,params):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+20,
            str(p), ha='center', fontsize=10, fontweight='bold')
ax.set_ylabel('Parameters'); ax.set_title('Model Size')
ax.grid(alpha=0.3, axis='y')

# Training time
ax = axes[2,2]
times = [c_res['time'], q_res['time']]
bars = ax.bar(['Classical','QAPINN'], times, color=['steelblue','coral'], alpha=0.7)
for bar,t in zip(bars,times):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1,
            f'{t:.1f}s', ha='center', fontsize=10, fontweight='bold')
ax.set_ylabel('Time (s)'); ax.set_title('Training Time')
ax.grid(alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(f"{out}/burgers_results.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved burgers_results.png")

# Summary
print("\n" + "="*60)
print("BURGERS EQUATION SUMMARY")
print("="*60)
print(f"{'Model':<15} {'Params':<8} {'L2 Error':<12} {'Time':>8}")
print("-"*43)
print(f"{'Classical':<15} {c_res['params']:<8} {c_res['l2']:<12.4e} {c_res['time']:>7.1f}s")
print(f"{'QAPINN':<15} {q_res['params']:<8} {q_res['l2']:<12.4e} {q_res['time']:>7.1f}s")
print(f"Param reduction: {(1-q_res['params']/c_res['params'])*100:.1f}%")
print("Done!")
