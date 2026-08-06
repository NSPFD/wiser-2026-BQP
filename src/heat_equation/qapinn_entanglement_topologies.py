"""
Effect of Entanglement Topology on QAPINN Performance
Comparing: No CNOT, Linear chain, Ring CNOT, Full all-to-all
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

# ---- Entanglement topologies ----
def make_circuit_no_cnot():
    """No entanglement: product state (independent qubits)"""
    dev = qml.device('default.qubit', wires=nq)
    @qml.qnode(dev, interface='torch', diff_method='backprop')
    def circ(inputs, weights):
        xv = inputs[:,0]; tv = inputs[:,1]
        for i in range(nq):
            qml.RY(xv*np.pi, wires=i); qml.RZ(tv*np.pi, wires=i)
        for l in range(nql):
            for i in range(nq):
                qml.RY(weights[l,i,0], wires=i); qml.RZ(weights[l,i,1], wires=i)
            # No CNOT gates
        return [qml.expval(qml.PauliZ(i)) for i in range(nq)]
    return circ, {"weights": (nql,nq,2)}

def make_circuit_linear():
    """Linear CNOT chain: 0→1→2"""
    dev = qml.device('default.qubit', wires=nq)
    @qml.qnode(dev, interface='torch', diff_method='backprop')
    def circ(inputs, weights):
        xv = inputs[:,0]; tv = inputs[:,1]
        for i in range(nq):
            qml.RY(xv*np.pi, wires=i); qml.RZ(tv*np.pi, wires=i)
        for l in range(nql):
            for i in range(nq):
                qml.RY(weights[l,i,0], wires=i); qml.RZ(weights[l,i,1], wires=i)
            for i in range(nq-1):
                qml.CNOT(wires=[i, i+1])
        return [qml.expval(qml.PauliZ(i)) for i in range(nq)]
    return circ, {"weights": (nql,nq,2)}

def make_circuit_ring():
    """Ring CNOT: 0→1→2→0 (periodic)"""
    dev = qml.device('default.qubit', wires=nq)
    @qml.qnode(dev, interface='torch', diff_method='backprop')
    def circ(inputs, weights):
        xv = inputs[:,0]; tv = inputs[:,1]
        for i in range(nq):
            qml.RY(xv*np.pi, wires=i); qml.RZ(tv*np.pi, wires=i)
        for l in range(nql):
            for i in range(nq):
                qml.RY(weights[l,i,0], wires=i); qml.RZ(weights[l,i,1], wires=i)
            for i in range(nq):
                qml.CNOT(wires=[i, (i+1)%nq])
        return [qml.expval(qml.PauliZ(i)) for i in range(nq)]
    return circ, {"weights": (nql,nq,2)}

def make_circuit_full():
    """Full all-to-all entanglement: every qubit connected to every other"""
    dev = qml.device('default.qubit', wires=nq)
    @qml.qnode(dev, interface='torch', diff_method='backprop')
    def circ(inputs, weights):
        xv = inputs[:,0]; tv = inputs[:,1]
        for i in range(nq):
            qml.RY(xv*np.pi, wires=i); qml.RZ(tv*np.pi, wires=i)
        for l in range(nql):
            for i in range(nq):
                qml.RY(weights[l,i,0], wires=i); qml.RZ(weights[l,i,1], wires=i)
            for i in range(nq):
                for j in range(i+1, nq):
                    qml.CNOT(wires=[i, j])
        return [qml.expval(qml.PauliZ(i)) for i in range(nq)]
    return circ, {"weights": (nql,nq,2)}

# ---- Model builder ----
def build_model(circ_fn, ws):
    class QAPINN(nn.Module):
        def __init__(self):
            super().__init__()
            self.ql = qml.qnn.TorchLayer(circ_fn, ws)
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

# ---- Train all 4 topologies ----
configs = [
    ("No CNOT", make_circuit_no_cnot),
    ("Linear chain", make_circuit_linear),
    ("Ring CNOT", make_circuit_ring),
    ("Full all-to-all", make_circuit_full),
]

results = {}
for name, make_fn in configs:
    print(f"\n--- {name} ---")
    cf, ws = make_fn()
    model = build_model(cf, ws).to(device)
    nparams = sum(p.numel() for p in model.parameters())
    # Count CNOT gates
    if 'No' in name: ncnot = 0
    elif 'Linear' in name: ncnot = nq-1
    elif 'Ring' in name: ncnot = nq
    else: ncnot = nq*(nq-1)//2
    print(f"  CNOT gates: {ncnot}, Params: {nparams}")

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
        'time': dt, 'cnots': ncnot, 'model': model
    }
    print(f"  L2={l2.item():.4e}  cnots={ncnot}  time={dt:.1f}s")

# ---- PLOTS ----
print("\n--- Generating plots ---")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Entanglement Topology Comparison on Heat Equation', fontsize=14, fontweight='bold')
colors = ['steelblue', 'coral', 'seagreen', 'goldenrod']

# E1: Loss convergence
ax = axes[0,0]
for (name,r),c in zip(results.items(), colors):
    ax.semilogy(r['history'], color=c, lw=1.5, label=name)
ax.set_xlabel('Iteration'); ax.set_ylabel('Loss')
ax.set_title('Training Convergence'); ax.legend(fontsize=9); ax.grid(alpha=0.3)

# E2: L2 error bar chart
ax = axes[0,1]
names = list(results.keys())
l2s = [results[n]['l2'] for n in names]
cnots = [results[n]['cnots'] for n in names]
bars = ax.bar(range(len(names)), l2s, color=colors, alpha=0.7)
for i,(bar,e,c) in enumerate(zip(bars,l2s,cnots)):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.001,
            f'{e:.3e}\n({c} CNOT)', ha='center', fontsize=8, fontweight='bold')
ax.set_xticks(range(len(names))); ax.set_xticklabels(names, fontsize=9)
ax.set_ylabel('Relative L2 Error'); ax.set_title('Accuracy vs Entanglement')
ax.grid(alpha=0.3, axis='y')

# E3: Circuit gate count
ax = axes[1,0]
ncnots = [results[n]['cnots'] for n in names]
ax.bar(range(len(names)), ncnots, color=colors, alpha=0.7)
ax.set_xticks(range(len(names))); ax.set_xticklabels(names, fontsize=9)
ax.set_ylabel('Number of CNOT Gates'); ax.set_title('Circuit Gate Complexity')
ax.grid(alpha=0.3, axis='y')

# E4: VQC output comparison
ax = axes[1,1]
xg = torch.linspace(0,L,200,device=device).reshape(-1,1)
tg = torch.full_like(xg, 0.25)
with torch.no_grad():
    for (name,r),c in zip(results.items(), colors):
        m = r['model']
        feat = m.ql(torch.cat([xg,tg],dim=1).cpu()).detach().numpy()
        ax.plot(xg.cpu(), feat[:,0], color=c, lw=1.5, label=name)
ax.set_xlabel('x'); ax.set_ylabel('Qubit-0 Output')
ax.set_title('VQC Output (qubit 0) at t=0.25')
ax.legend(fontsize=8); ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(f"{out}/entanglement_topology_comparison.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved entanglement_topology_comparison.png")

# Summary
print("\n" + "="*60)
print("ENTANGLEMENT TOPOLOGY COMPARISON SUMMARY")
print("="*60)
print(f"{'Topology':<18} {'CNOTs':<8} {'Params':<8} {'L2 Error':<12} {'Time':>8}")
print("-"*54)
for name, r in results.items():
    print(f"{name:<18} {r['cnots']:<8} {r['params']:<8} {r['l2']:<12.4e} {r['time']:>7.1f}s")
print("Done!")
