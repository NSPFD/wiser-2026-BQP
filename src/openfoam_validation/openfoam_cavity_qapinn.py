import torch, torch.nn as nn, numpy as np
import pennylane as qml
import matplotlib.pyplot as plt, matplotlib.gridspec as gridspec
import time, sys
from pathlib import Path

np.random.seed(42); torch.manual_seed(42)

_ROOT = Path(__file__).resolve().parents[2]
CASE_DIR = str(_ROOT / "exp_and_results" / "openfoam_cavity_case")
OUT = str(_ROOT / "exp_and_results" / "openfoam_cavity")
Path(OUT).mkdir(parents=True, exist_ok=True)
NU = 0.01; L_DOMAIN = 0.1; N_CELLS = 20; TIME_STEPS = [0.1, 0.2, 0.3, 0.4, 0.5]

def log(msg): print(msg, flush=True)

def parse_of_field(filepath, ftype):
    with open(filepath) as f:
        lines = f.readlines()
    data, depth, found_open = [], 0, False
    for line in lines:
        if 'internalField' in line and 'nonuniform' in line:
            depth = 1; continue
        if depth == 0: continue
        s = line.strip()
        if s == '(': depth += 1; found_open = True; continue
        if s.startswith(')'):
            depth -= 1
            if depth == 0: break
            continue
        if not found_open: continue
        parts = s.strip('();').split()
        if not parts: continue
        try:
            if ftype == 'v': data.append([float(parts[0]), float(parts[1])])
            else: data.append(float(parts[0]))
        except: continue
    return np.array(data) if data else None

def load_data():
    dx = L_DOMAIN / N_CELLS
    cx, cy = np.meshgrid(np.arange(dx/2,L_DOMAIN,dx), np.arange(dx/2,L_DOMAIN,dx), indexing='ij')
    cx, cy = cx.ravel(), cy.ravel(); n = len(cx)
    X,Y,T,U,V,P = [],[],[],[],[],[]
    for t in TIME_STEPS:
        Uv = parse_of_field(f'{CASE_DIR}/{t}/U','v')
        ps = parse_of_field(f'{CASE_DIR}/{t}/p','s')
        log(f"  t={t}: U={Uv.shape} p={ps.shape}")
        X.append(cx[:n]); Y.append(cy[:n]); T.append(np.full(n,t))
        U.append(Uv[:n,0]); V.append(Uv[:n,1]); P.append(ps[:n])
    return [np.concatenate(a) for a in (X,Y,T,U,V,P)]

class QAPINN(nn.Module):
    def __init__(self, n_qubits=3, n_layers=2):
        super().__init__()
        self.n_qubits = n_qubits
        dev = qml.device('default.qubit', wires=n_qubits)

        @qml.qnode(dev, interface='torch', diff_method='backprop')
        def qnode(inputs, weights):
            qml.AngleEmbedding(inputs, wires=range(n_qubits))
            for l in range(n_layers):
                for q in range(n_qubits):
                    qml.RY(weights[l, q, 0], wires=q)
                    qml.RZ(weights[l, q, 1], wires=q)
                qml.CNOT(wires=[0, 1])
                qml.CNOT(wires=[1, 2])
            return [qml.expval(qml.PauliZ(q)) for q in range(n_qubits)]

        self.qnode = qnode
        self.weight_shapes = {"weights": (n_layers, n_qubits, 2)}
        self.qlayer = qml.qnn.TorchLayer(qnode, self.weight_shapes)
        self.pre = nn.Linear(3, n_qubits)
        self.post = nn.Linear(n_qubits, 3)
        self.act = nn.Tanh()

        for m in [self.pre, self.post]:
            nn.init.xavier_normal_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, xytn):
        h = self.act(self.pre(xytn))
        q_out = self.qlayer(h)
        if isinstance(q_out, list):
            q_out = torch.stack(q_out, dim=-1)
        return self.post(q_out)

def mets(a, b):
    rmse = np.sqrt(np.mean((a-b)**2))
    l2r = rmse / (np.sqrt(np.mean(a**2)) + 1e-12) * 100
    return rmse, l2r

def to_grid(X, Y, V, n=N_CELLS):
    gx = np.linspace(X.min(),X.max(),n)
    gy = np.linspace(Y.min(),Y.max(),n)
    Gx,Gy = np.meshgrid(gx,gy)
    Gv = np.zeros_like(Gx)
    ix = np.clip(((X-X.min())/(X.max()-X.min()+1e-12)*(n-1)).astype(int),0,n-1)
    iy = np.clip(((Y-Y.min())/(Y.max()-Y.min()+1e-12)*(n-1)).astype(int),0,n-1)
    Gv[iy,ix] = V
    return Gx, Gy, Gv

def sc_field(X,Y,V,title,cb,cmap='RdBu_r',ax=None):
    if ax is None: fig,ax = plt.subplots(figsize=(5,4.5))
    s_ = ax.scatter(X,Y,c=V,cmap=cmap,s=15,edgecolors='none')
    ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_title(title,fontsize=11)
    ax.set_aspect('equal'); plt.colorbar(s_,ax=ax,shrink=.8,label=cb)
    return ax

if __name__ == '__main__':
    log("="*70)
    log("OpenFOAM Cavity — QAPINN Training (PennyLane)")
    log(f"  3 qubits, 2 layers, chain: RY-RZ-CNOT")
    log("="*70)

    log("\n[1/5] Loading OpenFOAM data...")
    X,Y,T,U,V,P = load_data()
    log(f"  {len(X)} points")

    xn = (X - X.min()) / (X.max() - X.min() + 1e-12)
    yn = (Y - Y.min()) / (Y.max() - Y.min() + 1e-12)
    tn = (T - T.min()) / (T.max() - T.min() + 1e-12)
    u_mean, u_std = U.mean(), U.std() + 1e-12
    v_mean, v_std = V.mean(), V.std() + 1e-12
    p_mean, p_std = P.mean(), P.std() + 1e-12
    un = (U - u_mean) / u_std
    vn = (V - v_mean) / v_std
    pn = (P - p_mean) / p_std

    xd = torch.tensor(xn, dtype=torch.float32)
    yd = torch.tensor(yn, dtype=torch.float32)
    td = torch.tensor(tn, dtype=torch.float32)
    ud = torch.tensor(un, dtype=torch.float32)
    vd = torch.tensor(vn, dtype=torch.float32)
    pd = torch.tensor(pn, dtype=torch.float32)
    inp = torch.stack([xd,yd,td],dim=-1)
    target = torch.stack([ud,vd,pd],dim=-1)

    log("\n[2/5] Building QAPINN...")
    qapinn = QAPINN(n_qubits=3, n_layers=2)
    n_classical = sum(p.numel() for p in qapinn.pre.parameters()) + sum(p.numel() for p in qapinn.post.parameters())
    n_quantum = 3 * 2 * 2  # 2 layers × 3 qubits × 2 params
    n_total = sum(p.numel() for p in qapinn.parameters())
    log(f"  Classical params: {n_classical}")
    log(f"  Quantum params: {n_quantum}")
    log(f"  Total params: {n_total}")

    log("\n[3/5] Training QAPINN (2000 epochs)...")
    opt = torch.optim.Adam(qapinn.parameters(), lr=5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=2000)

    t0 = time.time()
    hist = []
    for ep in range(1, 2001):
        qapinn.train(); opt.zero_grad()
        pred = qapinn(inp)
        loss = torch.mean((pred - target)**2)
        loss.backward(); opt.step(); sched.step()
        hist.append(loss.item())
        if ep % 500 == 0:
            log(f"  Ep {ep}: loss={loss.item():.8f} ({time.time()-t0:.0f}s")

    tt = time.time() - t0
    log(f"  Training done: {tt:.0f}s")

    log("\n[4/5] Evaluating...")
    qapinn.eval()
    with torch.no_grad():
        pred = qapinn(inp).numpy()
    Up = pred[:,0]*u_std + u_mean
    Vp = pred[:,1]*v_std + v_mean
    Pp = pred[:,2]*p_std + p_mean

    ru,lu = mets(U,Up); rv,lv = mets(V,Vp); rp,lp = mets(P,Pp)
    log(f"  u: RMSE={ru:.6f} L2={lu:.2f}%")
    log(f"  v: RMSE={rv:.6f} L2={lv:.2f}%")
    log(f"  p: RMSE={rp:.6f} L2={lp:.2f}%")
    for t in TIME_STEPS:
        m = T==t
        _,lu_ = mets(U[m],Up[m]); _,lv_ = mets(V[m],Vp[m]); _,lp_ = mets(P[m],Pp[m])
        log(f"  t={t}: u={lu_:.2f}%  v={lv_:.2f}%  p={lp_:.2f}%")

    log("\n[5/5] Generating plots...")
    mf = T==TIME_STEPS[-1]

    # Load classical PINN results for comparison
    ckpt = torch.load(f'{OUT}/pinn_cavity.pt', weights_only=False)
    np_ = ckpt['norm']
    from openfoam_cavity_pinn import PINN as CPINN, predict as cpredict
    cmodel = CPINN()
    cmodel.load_state_dict(ckpt['model'])
    Uc,Vc,Pc = cpredict(cmodel, X, Y, T, np_)

    # Side-by-side comparison
    fig, ax = plt.subplots(4, 5, figsize=(22, 16))
    for i, t in enumerate(TIME_STEPS):
        m = T==t
        sc_field(X[m],Y[m],Uc[m],f'PINN u t={t}','u',ax=ax[0,i])
        sc_field(X[m],Y[m],Up[m],f'QAPINN u t={t}','u',ax=ax[1,i])
        sc_field(X[m],Y[m],U[m],f'OF u t={t}','u',ax=ax[2,i])
        sc_field(X[m],Y[m],np.abs(U[m]-Up[m]),f'|Δu| t={t}','err',cmap='Reds',ax=ax[3,i])
    fig.suptitle('PINN vs QAPINN vs OpenFOAM (u-velocity)',fontsize=14,weight='bold')
    plt.tight_layout(); plt.savefig(f'{OUT}/qapinn_vs_pinn.png',dpi=150,bbox_inches='tight'); plt.close()
    log("  Saved qapinn_vs_pinn.png")

    # Centerline comparison
    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    cols = plt.cm.tab10(np.linspace(0,1,len(TIME_STEPS)))
    for i, t in enumerate(TIME_STEPS):
        m = T==t; s = np.argsort(X[m])
        ax[0].plot(X[m][s],U[m][s],'o-',ms=3,color=cols[i],label=f't={t}')
        ax[0].plot(X[m][s],Uc[m][s],'--',ms=2,color=cols[i],alpha=.5)
        ax[0].plot(X[m][s],Up[m][s],':',ms=2,color=cols[i],alpha=.5)
        s2=np.argsort(Y[m])
        ax[1].plot(Y[m][s2],V[m][s2],'o-',ms=3,color=cols[i],label=f't={t}')
        ax[1].plot(Y[m][s2],Vc[m][s2],'--',ms=2,color=cols[i],alpha=.5)
        ax[1].plot(Y[m][s2],Vp[m][s2],':',ms=2,color=cols[i],alpha=.5)
        ax[2].plot(X[m][s],P[m][s],'o-',ms=3,color=cols[i],label=f't={t}')
        ax[2].plot(X[m][s],Pc[m][s],'--',ms=2,color=cols[i],alpha=.5)
        ax[2].plot(X[m][s],Pp[m][s],':',ms=2,color=cols[i],alpha=.5)
    for a,l in zip(ax,['u @ y=0.05','v @ x=0.05','p @ y=0.05']):
        a.set_title(l); a.legend(fontsize=7); a.grid(True,alpha=.3)
    solid = plt.Line2D([],[],color='k',ls='-',marker='o',label='OpenFOAM')
    dash = plt.Line2D([],[],color='k',ls='--',label='PINN')
    dot = plt.Line2D([],[],color='k',ls=':',label='QAPINN')
    fig.legend(handles=[solid,dash,dot],loc='upper center',ncol=3,fontsize=11)
    fig.suptitle('Centerline: PINN vs QAPINN vs OpenFOAM',fontsize=13,weight='bold')
    plt.tight_layout(); plt.savefig(f'{OUT}/qapinn_centerlines.png',dpi=150,bbox_inches='tight'); plt.close()
    log("  Saved qapinn_centerlines.png")

    # Loss comparison
    fig, ax = plt.subplots(figsize=(7,5))
    ax.semilogy(hist, label='QAPINN')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Loss'); ax.legend(); ax.grid(True,alpha=.3)
    ax.set_title('QAPINN Training Loss')
    plt.tight_layout(); plt.savefig(f'{OUT}/qapinn_losses.png',dpi=150,bbox_inches='tight'); plt.close()
    log("  Saved qapinn_losses.png")

    # Error comparison table
    _,lu_c = mets(U,Uc); _,lv_c = mets(V,Vc); _,lp_c = mets(P,Pc)
    _,lu_q = mets(U,Up); _,lv_q = mets(V,Vp); _,lp_q = mets(P,Pp)
    log("\n" + "="*70)
    log("COMPARISON: Classical PINN vs QAPINN vs OpenFOAM")
    log("="*70)
    log(f"{'':>20s} {'u L2%':>10s} {'v L2%':>10s} {'p L2%':>10s} {'Params':>10s}")
    log(f"{'Classical PINN':>20s} {lu_c:>10.2f} {lv_c:>10.2f} {lp_c:>10.2f} {sum(p.numel() for p in cmodel.parameters()):>10d}")
    log(f"{'QAPINN':>20s} {lu_q:>10.2f} {lv_q:>10.2f} {lp_q:>10.2f} {n_total:>10d}")
    log(f"{'Quantum reduction':>20s} {(1-n_total/sum(p.numel() for p in cmodel.parameters()))*100:>9.1f}%")
    log("="*70)
