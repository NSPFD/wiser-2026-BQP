"""
XAI Analysis: Classical PINN vs QAPINN for 1D Heat Equation

Techniques implemented:
  1. Fourier Spectrum Analysis  - frequency content of learned features
  2. Loss Landscape / Barren Plateau - optimization surface comparison
  3. Input Sensitivity (Grad-CAM style) - |du/dx|, |du/dt| maps
  4. PDE Residual Distribution - spatial error mapping
  5. Parameter Efficiency - accuracy vs complexity tradeoff
  6. Quantum Feature Analysis - VQC output correlation & entanglement
  7. Training Dynamics - convergence comparison
"""

import time, os, numpy as np
import torch, torch.nn as nn
import pennylane as qml
import matplotlib.pyplot as plt

torch.manual_seed(42); np.random.seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

alpha = 0.1; L = 1.0; T = 0.5

# ===================== MODEL DEFINITIONS =====================
class ClassicalPINN(nn.Module):
    def __init__(self):
        super().__init__()
        shapes = [2] + [40]*4 + [1]
        layers = []
        for i in range(len(shapes)-1):
            l = nn.Linear(shapes[i], shapes[i+1])
            nn.init.xavier_normal_(l.weight); nn.init.zeros_(l.bias)
            layers.append(l)
        self.layers = nn.ModuleList(layers)
    def forward(self, x, t, return_features=False):
        h = torch.cat([x, t], dim=1)
        feats = []
        for layer in self.layers[:-1]:
            h = torch.tanh(layer(h))
            feats.append(h)
        out = self.layers[-1](h)
        if return_features:
            return out, feats
        return out

n_qubits = 3; n_qlayers = 2
dev = qml.device('default.qubit', wires=n_qubits)

@qml.qnode(dev, interface='torch', diff_method='backprop')
def quantum_circuit(inputs, weights):
    xv = inputs[:,0] if inputs.dim()>1 else inputs[0]
    tv = inputs[:,1] if inputs.dim()>1 else inputs[1]
    for i in range(n_qubits):
        qml.RY(xv*np.pi, wires=i); qml.RZ(tv*np.pi, wires=i)
    for l in range(n_qlayers):
        for i in range(n_qubits):
            qml.RY(weights[l,i,0], wires=i); qml.RZ(weights[l,i,1], wires=i)
        for i in range(n_qubits-1): qml.CNOT(wires=[i,i+1])
    return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

weight_shapes = {"weights": (n_qlayers, n_qubits, 2)}

class QAPINN(nn.Module):
    def __init__(self):
        super().__init__()
        self.qlayer = qml.qnn.TorchLayer(quantum_circuit, weight_shapes)
        shapes = [3] + [16]*2 + [1]
        layers = []
        for i in range(len(shapes)-1):
            l = nn.Linear(shapes[i], shapes[i+1])
            nn.init.xavier_normal_(l.weight); nn.init.zeros_(l.bias)
            layers.append(l)
        self.classical_layers = nn.ModuleList(layers)
    def forward(self, x, t, return_features=False):
        h = torch.cat([x, t], dim=1)
        qh = self.qlayer(h.cpu()).to(h.device)
        feats = [qh]
        for layer in self.classical_layers[:-1]:
            qh = torch.tanh(layer(qh))
            feats.append(qh)
        out = self.classical_layers[-1](qh)
        if return_features:
            return out, feats
        return out

def analytical(x, t):
    return torch.sin(np.pi*x) * torch.exp(-alpha*np.pi**2*t)

# ===================== TRAINING =====================
def train_model(model, name, n_ic=50, n_bc=50, n_colloc=500, n_iters=2000, lr=1e-3):
    print(f"\nTraining {name}...")
    t0 = time.time()
    model.to(device).train()

    x_ic = torch.rand(n_ic,1,device=device)*L
    t_ic = torch.zeros(n_ic,1,device=device)
    u_ic = analytical(x_ic, t_ic)
    x_bc_l = torch.zeros(n_bc//2,1,device=device)
    x_bc_r = torch.ones(n_bc//2,1,device=device)
    t_bc = torch.rand(n_bc//2,1,device=device)*T
    x_bc = torch.cat([x_bc_l, x_bc_r]); t_bc = torch.cat([t_bc, t_bc])
    u_bc = torch.zeros(n_bc,1,device=device)
    x_col = torch.rand(n_colloc,1,device=device)*L
    t_col = torch.rand(n_colloc,1,device=device)*T
    x_col.requires_grad_(True); t_col.requires_grad_(True)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    for i in range(1, n_iters+1):
        opt.zero_grad()
        uic = model(x_ic, t_ic); lic = torch.mean((uic-u_ic)**2)
        ubc = model(x_bc, t_bc); lbc = torch.mean((ubc-u_bc)**2)
        uc = model(x_col, t_col)
        g = torch.autograd.grad(uc, [x_col, t_col], torch.ones_like(uc), create_graph=True)
        ux, ut = g[0], g[1]
        uxx = torch.autograd.grad(ux, x_col, torch.ones_like(ux), create_graph=True)[0]
        lpde = torch.mean((ut - alpha*uxx)**2)
        loss = lic + lbc + lpde
        loss.backward(); opt.step()
        losses.append(loss.item())
        if i % 500 == 0: print(f"  {name} iter {i}: loss={loss.item():.3e}")
    print(f"  {name} done in {time.time()-t0:.1f}s")
    return np.array(losses), time.time()-t0

print("="*60)
print("XAI ANALYSIS: Classical PINN vs QAPINN")
print("="*60)

c_model = ClassicalPINN()
q_model = QAPINN()

c_losses, c_time = train_model(c_model, "Classical PINN", n_colloc=1000, n_iters=3000)
q_losses, q_time = train_model(q_model, "QAPINN", n_colloc=500, n_iters=2000)

c_model.eval(); q_model.eval()
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[2]
out_dir = str(_ROOT / "exp_and_results" / "heat_equation")
_Path(out_dir).mkdir(parents=True, exist_ok=True)
print(f"\nOutput dir: {out_dir}")

# ===================== XAI ANALYSIS FUNCTIONS =====================

def analyze_fourier_spectrum(model, name, is_quantum=False):
    """FFT of learned features along x-direction at fixed t."""
    with torch.no_grad():
        n_fft = 512
        x_g = torch.linspace(0, L, n_fft, device=device).reshape(-1,1)
        t_fixed = torch.full_like(x_g, 0.25)

        if is_quantum:
            _, feats = model(x_g, t_fixed, return_features=True)
            layer0 = feats[0].cpu().numpy()  # (512, 3) Pauli-Z outputs
        else:
            _, feats = model(x_g, t_fixed, return_features=True)
            layer0 = feats[0].cpu().numpy()  # (512, 40) tanh activations

        spectra = []
        for i in range(layer0.shape[1]):
            fft = np.fft.rfft(layer0[:, i])
            ps = np.abs(fft)**2
            spectra.append(ps)
        avg_spectrum = np.mean(spectra, axis=0)
        freqs = np.fft.rfftfreq(n_fft, d=L/n_fft)
    return freqs, avg_spectrum, layer0

def analyze_sensitivity(model, name):
    """|du/dx| and |du/dt| maps across the domain."""
    n = 100
    x = torch.linspace(0, L, n, device=device).reshape(-1,1)
    t = torch.linspace(0, T, n, device=device).reshape(-1,1)
    X, T_ = torch.meshgrid(x.flatten(), t.flatten(), indexing='ij')
    Xf = X.reshape(-1,1).detach().requires_grad_(True)
    Tf = T_.reshape(-1,1).detach().requires_grad_(True)
    u = model(Xf, Tf)
    g = torch.autograd.grad(u, [Xf, Tf], torch.ones_like(u), create_graph=False)
    ux_map = g[0].reshape(n, n).abs().cpu().numpy()
    ut_map = g[1].reshape(n, n).abs().cpu().numpy()
    return X.cpu().numpy(), T_.cpu().numpy(), ux_map, ut_map

def analyze_pde_residual(model, name):
    """PDE residual r = |ut - alpha*uxx| across domain."""
    n = 100
    x = torch.linspace(0, L, n, device=device).reshape(-1,1)
    t = torch.linspace(0, T, n, device=device).reshape(-1,1)
    X, T_ = torch.meshgrid(x.flatten(), t.flatten(), indexing='ij')
    Xf = X.reshape(-1,1).detach().requires_grad_(True)
    Tf = T_.reshape(-1,1).detach().requires_grad_(True)
    u = model(Xf, Tf)
    g = torch.autograd.grad(u, [Xf, Tf], torch.ones_like(u), create_graph=True)
    ux, ut = g[0], g[1]
    uxx = torch.autograd.grad(ux, Xf, torch.ones_like(ux), create_graph=True)[0]
    res = (ut - alpha*uxx).abs().detach().cpu().numpy().reshape(n, n)
    return X.cpu().numpy(), T_.cpu().numpy(), res

def analyze_quantum_features(q_model):
    """Quantum feature analysis: VQC output correlation and distribution."""
    with torch.no_grad():
        n = 500
        x = torch.rand(n,1,device=device)*L
        t = torch.rand(n,1,device=device)*T
        _, feats = q_model(x, t, return_features=True)
        q_out = feats[0].cpu().numpy()  # (500, 3)

        corr = np.corrcoef(q_out.T)
        means = q_out.mean(axis=0)
        stds = q_out.std(axis=0)
    return q_out, corr, means, stds

def analyze_barren_plateau(model, name, n_samples=50):
    """Gradient variance analysis - indicator of barren plateau."""
    grads = []
    for _ in range(n_samples):
        model.zero_grad()
        x = torch.rand(10,1,device=device)*L
        t = torch.rand(10,1,device=device)*T
        x.requires_grad_(True); t.requires_grad_(True)
        xc = torch.rand(20,1,device=device)*L
        tc = torch.rand(20,1,device=device)*T
        xc.requires_grad_(True); tc.requires_grad_(True)
        u = model(x, t)
        lic = torch.mean(u**2)
        uc = model(xc, tc)
        g = torch.autograd.grad(uc, [xc, tc], torch.ones_like(uc), create_graph=True)
        uxx = torch.autograd.grad(g[0], xc, torch.ones_like(g[0]), create_graph=True)[0]
        lpde = torch.mean((g[1] - alpha*uxx)**2)
        loss = lic + lpde
        loss.backward()
        all_grads = []
        for p in model.parameters():
            if p.grad is not None:
                all_grads.append(p.grad.detach().cpu().numpy().ravel())
        grads.append(np.concatenate(all_grads))
    grads = np.array(grads)
    grad_var = np.var(grads, axis=0).mean()
    grad_mean = np.mean(np.abs(grads))
    return grad_var, grad_mean

def compute_accuracy(model, name):
    """Relative L2 error."""
    with torch.no_grad():
        x = torch.linspace(0, L, 200, device=device).reshape(-1,1)
        t = torch.linspace(0, T, 100, device=device).reshape(-1,1)
        X, Tm = torch.meshgrid(x.flatten(), t.flatten(), indexing='ij')
        u_pred = model(X.reshape(-1,1), Tm.reshape(-1,1)).reshape(200,100)
        u_ex = analytical(X, Tm)
        err = torch.norm(u_pred-u_ex)/torch.norm(u_ex)
    return err.item()

# ===================== RUN ALL ANALYSES =====================
results = {}

print("\n[1/7] Computing accuracy...")
results['c_l2'] = compute_accuracy(c_model, "Classical PINN")
results['q_l2'] = compute_accuracy(q_model, "QAPINN")
results['c_params'] = sum(p.numel() for p in c_model.parameters())
results['q_params'] = sum(p.numel() for p in q_model.parameters())
results['q_qparams'] = sum(p.numel() for n,p in q_model.named_parameters() if 'qlayer' in n)
print(f"  Classical PINN: L2={results['c_l2']:.3e}, params={results['c_params']}")
print(f"  QAPINN: L2={results['q_l2']:.3e}, params={results['q_params']} (quantum={results['q_qparams']})")

print("\n[2/7] Fourier Spectrum Analysis...")
c_freqs, c_spec, c_feats = analyze_fourier_spectrum(c_model, "Classical")
q_freqs, q_spec, q_feats = analyze_fourier_spectrum(q_model, "QAPINN", is_quantum=True)

print("\n[3/7] Sensitivity Analysis...")
c_X, c_T, c_ux, c_ut = analyze_sensitivity(c_model, "Classical")
q_X, q_T, q_ux, q_ut = analyze_sensitivity(q_model, "QAPINN")

print("\n[4/7] PDE Residual Distribution...")
c_rX, c_rT, c_res = analyze_pde_residual(c_model, "Classical")
q_rX, q_rT, q_res = analyze_pde_residual(q_model, "QAPINN")

print("\n[5/7] Quantum Feature Analysis...")
q_out, q_corr, q_means, q_stds = analyze_quantum_features(q_model)

print("\n[6/7] Barren Plateau / Gradient Variance...")
c_gvar, c_gmean = analyze_barren_plateau(c_model, "Classical")
q_gvar, q_gmean = analyze_barren_plateau(q_model, "QAPINN")
print(f"  Classical: grad_var={c_gvar:.3e}, grad_mean={c_gmean:.3e}")
print(f"  QAPINN:     grad_var={q_gvar:.3e}, grad_mean={q_gmean:.3e}")

print("\n[7/7] Generating comparison plots...")

# ----- FIGURE 1: Fourier Spectrum -----
fig, axes = plt.subplots(2, 3, figsize=(16, 8))
fig.suptitle("Fourier Spectrum Analysis: Classical Hidden Layer vs Quantum VQC", fontsize=13, fontweight='bold')

ax = axes[0,0]; ax.plot(c_freqs[:50], c_spec[:50]/c_spec.max(), 'b-', lw=2)
ax.set_title("Classical Layer 1\nFrequency Spectrum"); ax.set_xlabel("Frequency"); ax.set_ylabel("Norm. Power")
ax.grid(alpha=0.3)

ax = axes[0,1]; ax.plot(q_freqs[:50], q_spec[:50]/q_spec.max(), 'r-', lw=2)
ax.set_title("Quantum VQC Output\nFrequency Spectrum"); ax.set_xlabel("Frequency")
ax.grid(alpha=0.3)

ax = axes[0,2]; ax.plot(c_freqs[:50], c_spec[:50]/c_spec.max(), 'b-', lw=1.5, label='Classical', alpha=0.8)
ax.plot(q_freqs[:50], q_spec[:50]/q_spec.max(), 'r-', lw=1.5, label='Quantum VQC', alpha=0.8)
ax.set_title("Overlay Comparison"); ax.set_xlabel("Frequency")
ax.legend(); ax.grid(alpha=0.3)

ax = axes[1,0]; ax.plot(c_freqs[:50], np.cumsum(c_spec[:50])/np.sum(c_spec), 'b-', lw=2)
ax.set_title("Cumulative Spectral Energy\n(Classical)"); ax.set_xlabel("Frequency"); ax.set_ylabel("Cumulative Energy")
ax.grid(alpha=0.3)

ax = axes[1,1]; ax.plot(q_freqs[:50], np.cumsum(q_spec[:50])/np.sum(q_spec), 'r-', lw=2)
ax.set_title("Cumulative Spectral Energy\n(Quantum VQC)"); ax.set_xlabel("Frequency")
ax.grid(alpha=0.3)

c_idx = 0; q_idx = 0
ax = axes[1,2]
ax.plot(c_feats[:100, c_idx], 'b-', lw=1.2, alpha=0.7, label=f'Classical feat {c_idx}')
ax.plot(q_feats[:100, q_idx], 'r-', lw=1.2, alpha=0.7, label=f'Quantum VQC feat {q_idx}')
ax.set_title("Sample Feature Activation\n(along x at t=0.25)"); ax.set_xlabel("x index")
ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{out_dir}/xai_fourier_spectrum.png", dpi=150, bbox_inches='tight')
plt.close()
print("  Saved xai_fourier_spectrum.png")

# ----- FIGURE 2: PDE Residual & Sensitivity Maps -----
fig, axes = plt.subplots(3, 3, figsize=(16, 12))
fig.suptitle("PDE Residual & Sensitivity Maps: Classical PINN vs QAPINN", fontsize=13, fontweight='bold')

for row, (label, Xv, Tv, data, cmap) in enumerate([
    ("Classical\n|du/dx|", c_X, c_T, c_ux, 'viridis'),
    ("Classical\n|du/dt|", c_X, c_T, c_ut, 'viridis'),
    ("Classical\nPDE Residual", c_rX, c_rT, c_res, 'hot'),
]):
    ax = axes[row, 0]; im = ax.pcolormesh(Xv, Tv, data, shading='auto', cmap=cmap)
    ax.set_title(label); ax.set_xlabel('x'); ax.set_ylabel('t')
    plt.colorbar(im, ax=ax)

for row, (label, Xv, Tv, data, cmap) in enumerate([
    ("QAPINN\n|du/dx|", q_X, q_T, q_ux, 'viridis'),
    ("QAPINN\n|du/dt|", q_X, q_T, q_ut, 'viridis'),
    ("QAPINN\nPDE Residual", q_rX, q_rT, q_res, 'hot'),
]):
    ax = axes[row, 1]; im = ax.pcolormesh(Xv, Tv, data, shading='auto', cmap=cmap)
    ax.set_title(label); ax.set_xlabel('x'); ax.set_ylabel('t')
    plt.colorbar(im, ax=ax)

for row, (label, cD, qD, xlabel) in enumerate([
    ("|du/dx|", c_ux, q_ux, '|du/dx|'),
    ("|du/dt|", c_ut, q_ut, '|du/dt|'),
]):
    ax = axes[row, 2]
    t_vals = np.linspace(0, T, cD.shape[1])
    ax.plot(t_vals, cD.T, 'b-', lw=0.5, alpha=0.3)
    ax.plot(t_vals, cD.mean(axis=0), 'b-', lw=2.5, label='Classical mean')
    ax.plot(t_vals, qD.T, 'r-', lw=0.5, alpha=0.3)
    ax.plot(t_vals, qD.mean(axis=0), 'r-', lw=2.5, label='QAPINN mean')
    ax.set_title(f"{label}"); ax.set_xlabel('t'); ax.set_ylabel(xlabel)
    ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{out_dir}/xai_sensitivity_residual.png", dpi=150, bbox_inches='tight')
plt.close()
print("  Saved xai_sensitivity_residual.png")

# ----- FIGURE 3: Parameter Efficiency & Training -----
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
fig.suptitle("Parameter Efficiency, Training Dynamics & Gradient Analysis", fontsize=13, fontweight='bold')

ax = axes[0,0]
categories = ['Classical PINN', 'QAPINN']
total = [results['c_params'], results['q_params']]
q_only = [0, results['q_qparams']]
c_only = [results['c_params'], results['q_params'] - results['q_qparams']]
bars = ax.bar(categories, c_only, label='Classical Params', color='steelblue')
bars2 = ax.bar(categories, q_only, bottom=c_only, label='Quantum Params', color='coral')
ax.set_ylabel('Parameter Count'); ax.set_title('Model Size Comparison')
ax.legend(); ax.grid(alpha=0.3, axis='y')
for bar in bars: ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()/2,
    f'{int(bar.get_height())}', ha='center', va='center', color='white', fontsize=9)
for bar in bars2:
    if bar.get_height()>0:
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_y()+bar.get_height()/2,
            f'{int(bar.get_height())}', ha='center', va='center', color='white', fontsize=9)

ax = axes[0,1]
ax.semilogy(c_losses, 'b-', lw=1.5, label='Classical PINN')
ax.semilogy(q_losses, 'r-', lw=1.5, label='QAPINN')
ax.set_xlabel('Iteration'); ax.set_ylabel('Loss')
ax.set_title('Training Loss Convergence')
ax.legend(); ax.grid(alpha=0.3)

ax = axes[0,2]
acc = [results['c_l2']*100, results['q_l2']*100]
bars = ax.bar(categories, acc, color=['steelblue', 'coral'])
ax.set_ylabel('Relative L2 Error (%)'); ax.set_title('Accuracy Comparison')
ax.grid(alpha=0.3, axis='y')
for bar in bars:
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height(), f'{bar.get_height():.2f}%',
        ha='center', va='bottom', fontsize=9)

ax = axes[1,0]
metrics = ['Grad Variance', 'Grad Mean']
c_vals = [c_gvar, c_gmean]; q_vals = [q_gvar, q_gmean]
x = np.arange(len(metrics)); w = 0.35
ax.bar(x-w/2, c_vals, w, label='Classical', color='steelblue')
ax.bar(x+w/2, q_vals, w, label='QAPINN', color='coral')
ax.set_xticks(x); ax.set_xticklabels(metrics)
ax.set_ylabel('Magnitude'); ax.set_title('Gradient Statistics (Barren Plateau)')
ax.legend(); ax.grid(alpha=0.3, axis='y')

ax = axes[1,1]
x_g = np.linspace(0, L, 200)
for t_val in [0.0, 0.1, 0.25, 0.5]:
    with torch.no_grad():
        x_t = torch.linspace(0, L, 200, device=device).reshape(-1,1)
        t_t = torch.full_like(x_t, t_val)
        u_pr = q_model(x_t, t_t).cpu().numpy()
        u_ex = analytical(x_t, t_t).cpu().numpy()
        ax.plot(x_g, np.abs(u_pr-u_ex), '--', lw=1.5, label=f't={t_val:.2f}')
ax.set_xlabel('x'); ax.set_ylabel('|Prediction - Exact|')
ax.set_title('QAPINN Error Profile'); ax.legend(); ax.grid(alpha=0.3)

ax = axes[1,2]
ax.hist(c_feats.flatten(), bins=50, alpha=0.5, label='Classical Layer1 (tanh)', color='steelblue')
ax.hist(q_out.flatten(), bins=20, alpha=0.7, label='Quantum VQC Output', color='coral')
ax.set_xlabel('Activation Value'); ax.set_ylabel('Count')
ax.set_title('Feature Distribution Comparison')
ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{out_dir}/xai_efficiency_dynamics.png", dpi=150, bbox_inches='tight')
plt.close()
print("  Saved xai_efficiency_dynamics.png")

# ----- FIGURE 4: Quantum-specific analysis -----
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
fig.suptitle("Quantum VQC Feature Analysis", fontsize=13, fontweight='bold')

ax = axes[0]; im = ax.imshow(q_corr, vmin=-1, vmax=1, cmap='RdBu')
ax.set_xticks(range(3)); ax.set_yticks(range(3))
ax.set_xticklabels([f'Qubit {i}' for i in range(3)])
ax.set_yticklabels([f'Qubit {i}' for i in range(3)])
ax.set_title("VQC Output Correlation Matrix")
plt.colorbar(im, ax=ax)

ax = axes[1]
for qi in range(3):
    ax.hist(q_out[:, qi], bins=20, alpha=0.5, label=f'Qubit {qi}')
ax.set_xlabel('Pauli-Z Expectation'); ax.set_ylabel('Frequency')
ax.set_title('VQC Output Distribution per Qubit')
ax.legend(); ax.grid(alpha=0.3)

ax = axes[2]
cf = c_feats.flatten()
qf = q_out.flatten()
ax.hist(np.abs(cf[np.abs(cf)>1e-6]), bins=30, alpha=0.5, label='Classical (40 feats)', color='steelblue', density=True)
ax.hist(np.abs(qf[np.abs(qf)>1e-6]), bins=15, alpha=0.7, label='Quantum VQC (3 feats)', color='coral', density=True)
ax.set_xlabel('|Activation|'); ax.set_ylabel('Density')
ax.set_title('Activation Magnitude Distribution')
ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{out_dir}/xai_quantum_features.png", dpi=150, bbox_inches='tight')
plt.close()
print("  Saved xai_quantum_features.png")

# ===================== SUMMARY TABLE =====================
print("\n" + "="*70)
print("XAI ANALYSIS SUMMARY")
print("="*70)
print(f"{'Metric':<35} {'Classical PINN':<18} {'QAPINN':<18}")
print("-"*70)
print(f"{'Relative L2 Error (%)':<35} {results['c_l2']*100:<18.4f} {results['q_l2']*100:<18.4f}")
print(f"{'Total Parameters':<35} {results['c_params']:<18} {results['q_params']:<18}")
print(f"{'Quantum Parameters':<35} {'N/A':<18} {results['q_qparams']:<18}")
print(f"{'Parameter Reduction (%)':<35} {'-':<18} {(1-results['q_params']/results['c_params'])*100:<18.1f}")
print(f"{'Gradient Variance':<35} {c_gvar:<18.3e} {q_gvar:<18.3e}")
print(f"{'Gradient Mean':<35} {c_gmean:<18.3e} {q_gmean:<18.3e}")
print(f"{'Training Time (s)':<35} {c_time:<18.1f} {q_time:<18.1f}")
print(f"{'Freq Peak (first 10 bins)':<35} {c_spec[:10].argmax():<18} {q_spec[:10].argmax():<18}")

# Print quantum feature stats
print(f"\nQuantum VQC Analysis:")
for qi in range(3):
    print(f"  Qubit {qi}: mean={q_means[qi]:.4f}, std={q_stds[qi]:.4f}")
print(f"  Correlation matrix:\n{q_corr}")
print("="*70)
print("All XAI plots saved.")
print("Files generated:")
print(f"  {out_dir}/xai_fourier_spectrum.png")
print(f"  {out_dir}/xai_sensitivity_residual.png")
print(f"  {out_dir}/xai_efficiency_dynamics.png")
print(f"  {out_dir}/xai_quantum_features.png")
