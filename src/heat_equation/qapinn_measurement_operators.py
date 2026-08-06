"""
Effect of Measurement Operators on QAPINN Performance
Comparing: Pauli-Z, Pauli-X, Pauli-Y expectation values vs probability vectors
"""
import time, numpy as np
from pathlib import Path
import torch, torch.nn as nn
import pennylane as qml
import matplotlib.pyplot as plt

torch.manual_seed(42); np.random.seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

alpha=0.1; L=1.0; T=0.5
nq=3; nql=2; nh=16; nl=2; n_ic=50; n_bc=50; n_col=500; n_it=2000; lr=1e-3
_ROOT = Path(__file__).resolve().parents[2]
out = str(_ROOT / "exp_and_results" / "heat_equation")
Path(out).mkdir(parents=True, exist_ok=True)

# ---- Circuit builders for different measurement types ----
def make_circuit_pauliZ():
    dev = qml.device('default.qubit', wires=nq)
    @qml.qnode(dev, interface='torch', diff_method='backprop')
    def circ(inputs, weights):
        xv = inputs[:,0]; tv = inputs[:,1]
        for i in range(nq):
            qml.RY(xv*np.pi, wires=i); qml.RZ(tv*np.pi, wires=i)
        for l in range(nql):
            for i in range(nq):
                qml.RY(weights[l,i,0], wires=i); qml.RZ(weights[l,i,1], wires=i)
            for i in range(nq-1): qml.CNOT(wires=[i,i+1])
        return [qml.expval(qml.PauliZ(i)) for i in range(nq)]
    return circ, {"weights": (nql,nq,2)}, nq

def make_circuit_pauliX():
    dev = qml.device('default.qubit', wires=nq)
    @qml.qnode(dev, interface='torch', diff_method='backprop')
    def circ(inputs, weights):
        xv = inputs[:,0]; tv = inputs[:,1]
        for i in range(nq):
            qml.RY(xv*np.pi, wires=i); qml.RZ(tv*np.pi, wires=i)
        for l in range(nql):
            for i in range(nq):
                qml.RY(weights[l,i,0], wires=i); qml.RZ(weights[l,i,1], wires=i)
            for i in range(nq-1): qml.CNOT(wires=[i,i+1])
        return [qml.expval(qml.PauliX(i)) for i in range(nq)]
    return circ, {"weights": (nql,nq,2)}, nq

def make_circuit_pauliY():
    dev = qml.device('default.qubit', wires=nq)
    @qml.qnode(dev, interface='torch', diff_method='backprop')
    def circ(inputs, weights):
        xv = inputs[:,0]; tv = inputs[:,1]
        for i in range(nq):
            qml.RY(xv*np.pi, wires=i); qml.RZ(tv*np.pi, wires=i)
        for l in range(nql):
            for i in range(nq):
                qml.RY(weights[l,i,0], wires=i); qml.RZ(weights[l,i,1], wires=i)
            for i in range(nq-1): qml.CNOT(wires=[i,i+1])
        return [qml.expval(qml.PauliY(i)) for i in range(nq)]
    return circ, {"weights": (nql,nq,2)}, nq

def make_circuit_probability():
    """Probability vector: returns 2^nq probabilities instead of nq expectation values"""
    dev = qml.device('default.qubit', wires=nq)
    @qml.qnode(dev, interface='torch', diff_method='backprop')
    def circ(inputs, weights):
        xv = inputs[:,0]; tv = inputs[:,1]
        for i in range(nq):
            qml.RY(xv*np.pi, wires=i); qml.RZ(tv*np.pi, wires=i)
        for l in range(nql):
            for i in range(nq):
                qml.RY(weights[l,i,0], wires=i); qml.RZ(weights[l,i,1], wires=i)
            for i in range(nq-1): qml.CNOT(wires=[i,i+1])
        return qml.probs(wires=range(nq))
    return circ, {"weights": (nql,nq,2)}, 2**nq

# ---- Model builder ----
def build_model(circ_fn, ws, qout_dim):
    class QAPINN(nn.Module):
        def __init__(self):
            super().__init__()
            self.ql = qml.qnn.TorchLayer(circ_fn, ws)
            shapes = [qout_dim] + [nh]*nl + [1]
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
    return QAPINN()

def analytical(x, t):
    return torch.sin(np.pi*x)*torch.exp(-alpha*np.pi**2*t)

# ---- Data ----
x_ic=torch.rand(n_ic,1,device=device)*L; t_ic=torch.zeros(n_ic,1,device=device)
u_ic=analytical(x_ic,t_ic)
x_bc=torch.cat([torch.zeros(n_bc//2,1,device=device),torch.ones(n_bc//2,1,device=device)])
t_bc=torch.rand(n_bc,1,device=device)*T; u_bc=torch.zeros(n_bc,1,device=device)
x_col=torch.rand(n_col,1,device=device)*L; x_col.requires_grad_(True)
t_col=torch.rand(n_col,1,device=device)*T; t_col.requires_grad_(True)

# ---- Train all 4 variants ----
configs = [
    ("Pauli-Z (⟨Z⟩)", make_circuit_pauliZ),
    ("Pauli-X (⟨X⟩)", make_circuit_pauliX),
    ("Pauli-Y (⟨Y⟩)", make_circuit_pauliY),
    ("Probability vec", make_circuit_probability),
]

results = {}
for name, make_fn in configs:
    print(f"\n--- {name} ---")
    cf, ws, qout = make_fn()
    model = build_model(cf, ws, qout).to(device)
    nparams = sum(p.numel() for p in model.parameters())
    print(f"  Output dim: {qout}, Params: {nparams}")

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist = []; t0 = time.time()
    for i in range(1, n_it+1):
        opt.zero_grad()
        lic = torch.mean((model(x_ic,t_ic)-u_ic)**2)
        lbc = torch.mean((model(x_bc,t_bc)-u_bc)**2)
        up = model(x_col, t_col)
        g = torch.autograd.grad(up, [x_col,t_col], torch.ones_like(up), create_graph=True)
        ux, ut = g[0], g[1]
        uxx = torch.autograd.grad(ux, x_col, torch.ones_like(ux), create_graph=True)[0]
        lpde = torch.mean((ut-alpha*uxx)**2)
        l = lic+lbc+lpde; l.backward(); opt.step()
        hist.append(l.item())
        if i%500==0: print(f"  iter {i:5d} loss={l.item():.2e}")
    dt = time.time()-t0

    model.eval()
    with torch.no_grad():
        xg = torch.linspace(0,L,200,device=device).reshape(-1,1)
        tg = torch.linspace(0,T,100,device=device).reshape(-1,1)
        Xg,Tg = torch.meshgrid(xg.flatten(),tg.flatten(),indexing='ij')
        Ue = analytical(Xg,Tg)
        Up = model(Xg.reshape(-1,1),Tg.reshape(-1,1)).reshape(200,100)
        l2 = torch.norm(Up-Ue)/torch.norm(Ue)

    results[name] = {
        'history': hist, 'l2': l2.item(), 'params': nparams,
        'time': dt, 'model': model, 'qout': qout
    }
    print(f"  L2={l2.item():.4e}  params={nparams}  time={dt:.1f}s")

# ---- PLOTS ----
print("\n--- Generating plots ---")

# Fig 1: Training convergence
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
ax = axes[0]
for name, r in results.items():
    ax.semilogy(r['history'], lw=1.5, label=name)
ax.set_xlabel('Iteration'); ax.set_ylabel('Loss')
ax.set_title('Training Convergence by Measurement Operator')
ax.legend(fontsize=9); ax.grid(alpha=0.3)

# Fig 2: L2 error comparison
ax = axes[1]
names = list(results.keys())
l2s = [results[n]['l2'] for n in names]
colors = ['steelblue','coral','seagreen','goldenrod']
bars = ax.bar(range(len(names)), l2s, color=colors, alpha=0.7)
for i,(bar,e) in enumerate(zip(bars,l2s)):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.001,
            f'{e:.3e}', ha='center', fontsize=9, fontweight='bold')
ax.set_xticks(range(len(names))); ax.set_xticklabels(names, fontsize=9, rotation=15)
ax.set_ylabel('Relative L2 Error'); ax.set_title('Accuracy by Measurement Type')
ax.grid(alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(f"{out}/measurement_operators_comparison.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved measurement_operators_comparison.png")

# Fig 3: Feature space comparison
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
fig.suptitle('Quantum Feature Space by Measurement Operator', fontsize=14, fontweight='bold')
for idx, (name, r) in enumerate(results.items()):
    ax = axes[idx//2, idx%2]
    m = r['model']
    xg = torch.linspace(0,L,200,device=device).reshape(-1,1)
    tg = torch.full_like(xg, 0.25)
    with torch.no_grad():
        feat = m.ql(torch.cat([xg,tg],dim=1).cpu()).detach().numpy()
    if feat.ndim == 1: feat = feat.reshape(-1, 1)
    for j in range(min(feat.shape[1], 4)):
        ax.plot(xg.cpu(), feat[:,j], lw=1.5, label=f'out_{j}')
    ax.set_title(f'{name}\n(L2={r["l2"]:.3e})'); ax.set_xlabel('x')
    ax.legend(fontsize=7); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{out}/measurement_feature_space.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved measurement_feature_space.png")

# Summary
print("\n" + "="*60)
print("MEASUREMENT OPERATOR COMPARISON SUMMARY")
print("="*60)
print(f"{'Method':<20} {'Q-out':<8} {'Params':<8} {'L2 Error':<12} {'Time':>8}")
print("-"*56)
for name, r in results.items():
    print(f"{name:<20} {r['qout']:<8} {r['params']:<8} {r['l2']:<12.4e} {r['time']:>7.1f}s")
print("Done!")
