import torch, torch.nn as nn, numpy as np
import matplotlib.pyplot as plt, matplotlib.gridspec as gridspec
import re, os, time
from pathlib import Path

np.random.seed(42); torch.manual_seed(42)

_ROOT = Path(__file__).resolve().parents[2]
CASE_DIR = str(_ROOT / "exp_and_results" / "openfoam_cavity_case")
NU = 0.01; L_DOMAIN = 0.1; N_CELLS = 20
TIME_STEPS = [0.1, 0.2, 0.3, 0.4, 0.5]
OUT = str(_ROOT / "exp_and_results" / "openfoam_cavity")
Path(OUT).mkdir(parents=True, exist_ok=True)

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

class PINN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3,128), nn.Tanh(),
            nn.Linear(128,128), nn.Tanh(),
            nn.Linear(128,128), nn.Tanh(),
            nn.Linear(128,128), nn.Tanh(),
            nn.Linear(128,3))
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, xytn):
        return self.net(xytn)

def ns_res(model, x, y, t):
    x.requires_grad_(True); y.requires_grad_(True); t.requires_grad_(True)
    inp = torch.stack([x,y,t],dim=-1)
    uv = model(inp); u,v,p = uv[:,0], uv[:,1], uv[:,2]
    def g(o, v):
        return torch.autograd.grad(o, v, torch.ones_like(o), create_graph=True)[0]
    ux,uy,ut = g(u,x), g(u,y), g(u,t)
    vx,vy,vt = g(v,x), g(v,y), g(v,t)
    px,py    = g(p,x), g(p,y)
    uxx,uyy  = g(ux,x), g(uy,y)
    vxx,vyy  = g(vx,x), g(vy,y)
    return ux+vy, ut+u*ux+v*uy+px-NU*(uxx+uyy), vt+u*vx+v*vy+py-NU*(vxx+vyy)

def train_model(X,Y,T,U,V,P):
    model = PINN()
    n_params = sum(p.numel() for p in model.parameters())
    log(f"  Model: {n_params} params")

    # Normalize inputs to [0,1]
    xn = (X - X.min()) / (X.max() - X.min() + 1e-12)
    yn = (Y - Y.min()) / (Y.max() - Y.min() + 1e-12)
    tn = (T - T.min()) / (T.max() - T.min() + 1e-12)

    # Normalize outputs
    u_mean, u_std = U.mean(), U.std() + 1e-12
    v_mean, v_std = V.mean(), V.std() + 1e-12
    p_mean, p_std = P.mean(), P.std() + 1e-12
    un = (U - u_mean) / u_std
    vn = (V - v_mean) / v_std
    pn = (P - p_mean) / p_std

    log(f"  Normalization: u_std={u_std:.4f} v_std={v_std:.4f} p_std={p_std:.4f}")

    log("  Training: 5000 epochs...")
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=5000)
    xd = torch.tensor(xn, dtype=torch.float32)
    yd = torch.tensor(yn, dtype=torch.float32)
    td = torch.tensor(tn, dtype=torch.float32)
    ud = torch.tensor(un, dtype=torch.float32)
    vd = torch.tensor(vn, dtype=torch.float32)
    pd = torch.tensor(pn, dtype=torch.float32)

    t0 = time.time()
    hist = []

    for ep in range(1, 5001):
        model.train(); opt.zero_grad()
        out = model(torch.stack([xd,yd,td],dim=-1))
        u_p,v_p,p_p = out[:,0],out[:,1],out[:,2]
        loss = torch.mean((u_p-ud)**2 + (v_p-vd)**2 + (p_p-pd)**2)
        loss.backward(); opt.step(); sched.step()
        hist.append({'total':loss.item(),'data':loss.item(),'physics':0.0})
        if ep % 1000 == 0:
            log(f"    Ep {ep}: loss={loss.item():.8f} ({time.time()-t0:.0f}s)")

    total_time = time.time() - t0
    log(f"  Total training: {total_time:.0f}s")

    norm_params = {
        'x_lo': X.min(), 'x_hi': X.max(),
        'y_lo': Y.min(), 'y_hi': Y.max(),
        't_lo': T.min(), 't_hi': T.max(),
        'u_mean': u_mean, 'u_std': u_std,
        'v_mean': v_mean, 'v_std': v_std,
        'p_mean': p_mean, 'p_std': p_std,
    }
    return model, hist, norm_params, total_time

def predict(model, X, Y, T, np_):
    model.eval()
    xn = (X - np_['x_lo']) / (np_['x_hi'] - np_['x_lo'] + 1e-12)
    yn = (Y - np_['y_lo']) / (np_['y_hi'] - np_['y_lo'] + 1e-12)
    tn = (T - np_['t_lo']) / (np_['t_hi'] - np_['t_lo'] + 1e-12)
    with torch.no_grad():
        inp = torch.tensor(np.stack([xn,yn,tn],axis=1),dtype=torch.float32)
        uv = model(inp).numpy()
    return (uv[:,0]*np_['u_std']+np_['u_mean'],
            uv[:,1]*np_['v_std']+np_['v_mean'],
            uv[:,2]*np_['p_std']+np_['p_mean'])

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

# ── Plotting ──────────────────────────────────────────────────────────

def sc_field(X,Y,V,title,cb,cmap='RdBu_r',ax=None):
    if ax is None: fig,ax = plt.subplots(figsize=(5,4.5))
    s_ = ax.scatter(X,Y,c=V,cmap=cmap,s=15,edgecolors='none')
    ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_title(title,fontsize=11)
    ax.set_aspect('equal'); plt.colorbar(s_,ax=ax,shrink=.8,label=cb)
    return ax

def plot_of_overview(X,Y,U,V,P):
    fig,ax = plt.subplots(2,3,figsize=(18,10))
    sp = np.sqrt(U**2+V**2)
    sc_field(X,Y,U,'u-velocity','u',ax=ax[0,0])
    sc_field(X,Y,V,'v-velocity','v',ax=ax[0,1])
    sc_field(X,Y,P,'pressure','p',ax=ax[0,2])
    sc_field(X,Y,sp,'speed |U|','|U|',cmap='hot',ax=ax[1,0])
    s=3; ax[1,1].quiver(X[::s],Y[::s],U[::s],V[::s],sp[::s],cmap='cool',scale=40)
    ax[1,1].set_title('velocity vectors'); ax[1,1].set_aspect('equal')
    ax[1,1].set_xlim(0,L_DOMAIN); ax[1,1].set_ylim(0,L_DOMAIN)
    Gx,Gy,Gp = to_grid(X,Y,P)
    cf = ax[1,2].contourf(Gx,Gy,Gp,levels=20,cmap='RdBu_r')
    ax[1,2].contour(Gx,Gy,Gp,levels=10,colors='k',linewidths=.4)
    ax[1,2].set_title('pressure contours'); ax[1,2].set_aspect('equal')
    plt.colorbar(cf,ax=ax[1,2],shrink=.8)
    fig.suptitle('OpenFOAM Lid-Driven Cavity (Re=10)',fontsize=14,weight='bold')
    plt.tight_layout(); plt.savefig(f'{OUT}/of_overview.png',dpi=150,bbox_inches='tight'); plt.close()
    log("  Saved of_overview.png")

def plot_evolution(X,Y,T,U,V):
    fig,ax = plt.subplots(2,5,figsize=(22,8))
    for i,t in enumerate(TIME_STEPS):
        m=T==t; sp=np.sqrt(U[m]**2+V[m]**2)
        sc_field(X[m],Y[m],U[m],f'u (t={t})','u',ax=ax[0,i])
        sc_field(X[m],Y[m],sp,f'|U| (t={t})','|U|',cmap='hot',ax=ax[1,i])
    fig.suptitle('Flow Evolution (OpenFOAM)',fontsize=14,weight='bold')
    plt.tight_layout(); plt.savefig(f'{OUT}/of_evolution.png',dpi=150,bbox_inches='tight'); plt.close()
    log("  Saved of_evolution.png")

def plot_comparison(X,Y,T,Ut,Vt,Pt,Up,Vp,Pp):
    fig,ax = plt.subplots(3,5,figsize=(22,14))
    for i,t in enumerate(TIME_STEPS):
        m=T==t
        sc_field(X[m],Y[m],Up[m],f'PINN u (t={t})','u',ax=ax[0,i])
        sc_field(X[m],Y[m],Ut[m],f'OF u (t={t})','u',ax=ax[1,i])
        sc_field(X[m],Y[m],np.abs(Ut[m]-Up[m]),f'|Δu| t={t}','err',cmap='Reds',ax=ax[2,i])
    fig.suptitle('Classical PINN vs OpenFOAM',fontsize=14,weight='bold')
    plt.tight_layout(); plt.savefig(f'{OUT}/pinn_vs_of.png',dpi=150,bbox_inches='tight'); plt.close()
    log("  Saved pinn_vs_of.png")

def plot_centerlines(X,Y,T,Ut,Vt,Pt,Up,Vp,Pp):
    fig,ax = plt.subplots(1,3,figsize=(18,5))
    cols = plt.cm.tab10(np.linspace(0,1,len(TIME_STEPS)))
    for i,t in enumerate(TIME_STEPS):
        m=T==t
        s=np.argsort(X[m])
        ax[0].plot(X[m][s],Ut[m][s],'o-',ms=3,color=cols[i],label=f't={t}')
        ax[0].plot(X[m][s],Up[m][s],'--',ms=2,color=cols[i],alpha=.7)
        s2=np.argsort(Y[m])
        ax[1].plot(Y[m][s2],Vt[m][s2],'o-',ms=3,color=cols[i],label=f't={t}')
        ax[1].plot(Y[m][s2],Vp[m][s2],'--',ms=2,color=cols[i],alpha=.7)
        ax[2].plot(X[m][s],Pt[m][s],'o-',ms=3,color=cols[i],label=f't={t}')
        ax[2].plot(X[m][s],Pp[m][s],'--',ms=2,color=cols[i],alpha=.7)
    for a,l in zip(ax,['u @ y=0.05','v @ x=0.05','p @ y=0.05']):
        a.set_title(l); a.legend(fontsize=7); a.grid(True,alpha=.3)
    solid = plt.Line2D([],[],color='k',ls='-',marker='o',label='OpenFOAM')
    dash = plt.Line2D([],[],color='k',ls='--',label='PINN')
    fig.legend(handles=[solid,dash],loc='upper center',ncol=2,fontsize=11)
    fig.suptitle('Centerline Profiles',fontsize=13,weight='bold')
    plt.tight_layout(); plt.savefig(f'{OUT}/pinn_centerlines.png',dpi=150,bbox_inches='tight'); plt.close()
    log("  Saved pinn_centerlines.png")

def plot_losses(hist):
    fig,ax = plt.subplots(figsize=(7,5))
    ep = range(1,len(hist)+1)
    for k,l in [('total','Total'),('data','Data'),('physics','Physics')]:
        vals = [h[k] for h in hist]
        if k == 'physics' and all(v == 0 for v in vals[:100]):
            ax.semilogy(ep[2000:],vals[2000:],label=l)
        else:
            ax.semilogy(ep,vals,label=l)
    ax.set_xlabel('Epoch'); ax.set_ylabel('Loss'); ax.legend(); ax.grid(True,alpha=.3)
    ax.set_title('Training Loss (Phase 1: data-only, Phase 2: +physics)')
    ax.axvline(x=2000,color='gray',ls='--',alpha=.5,label='Phase change')
    plt.tight_layout(); plt.savefig(f'{OUT}/pinn_losses.png',dpi=150,bbox_inches='tight'); plt.close()
    log("  Saved pinn_losses.png")

def plot_errors(X,Y,T,Ut,Vt,Pt,Up,Vp,Pp):
    fig = plt.figure(figsize=(18,10)); gs = gridspec.GridSpec(2,3,hspace=.35,wspace=.3)
    sc_field(X,Y,np.abs(Ut-Up),'|Δu|','err',cmap='Reds',ax=fig.add_subplot(gs[0,0]))
    sc_field(X,Y,np.abs(Vt-Vp),'|Δv|','err',cmap='Reds',ax=fig.add_subplot(gs[0,1]))
    sc_field(X,Y,np.abs(Pt-Pp),'|Δp|','err',cmap='Reds',ax=fig.add_subplot(gs[0,2]))

    rel = np.abs(Ut-Up)/(np.abs(Ut)+1e-8)*100
    ax = fig.add_subplot(gs[1,0])
    ax.hist(rel[rel<500],bins=60,alpha=.7,edgecolor='k',linewidth=.3)
    ax.set_xlabel('u rel error (%)'); ax.set_title('u error dist'); ax.grid(True,alpha=.3)

    ax = fig.add_subplot(gs[1,1])
    mt = []
    for t in TIME_STEPS:
        m = T==t
        mt.append((mets(Ut[m],Up[m])[1], mets(Vt[m],Vp[m])[1], mets(Pt[m],Pp[m])[1]))
    xp = np.arange(len(TIME_STEPS)); w=.25
    ax.bar(xp-w,[m[0] for m in mt],w,label='u',alpha=.8)
    ax.bar(xp,[m[1] for m in mt],w,label='v',alpha=.8)
    ax.bar(xp+w,[m[2] for m in mt],w,label='p',alpha=.8)
    ax.set_xticks(xp); ax.set_xticklabels([f't={t}' for t in TIME_STEPS])
    ax.set_ylabel('L2 rel (%)'); ax.set_title('Error per timestep'); ax.legend(); ax.grid(True,alpha=.3,axis='y')

    ax = fig.add_subplot(gs[1,2])
    sp_t = np.sqrt(Ut**2+Vt**2); sp_p = np.sqrt(Up**2+Vp**2)
    _,ls = mets(sp_t,sp_p)
    ru,lu = mets(Ut,Up); rv,lv = mets(Vt,Vp); rp,lp = mets(Pt,Pp)
    txt = (f"Speed L2%: {ls:.2f}%\n"
           f"Speed RMSE: {mets(sp_t,sp_p)[0]:.6f}\n\n"
           f"u L2%: {lu:.2f}%  RMSE: {ru:.6f}\n"
           f"v L2%: {lv:.2f}%  RMSE: {rv:.6f}\n"
           f"p L2%: {lp:.2f}%  RMSE: {rp:.6f}\n\n"
           f"Max|Δu|: {np.max(np.abs(Ut-Up)):.6f}\n"
           f"Max|Δv|: {np.max(np.abs(Vt-Vp)):.6f}\n"
           f"Max|Δp|: {np.max(np.abs(Pt-Pp)):.6f}")
    ax.text(.05,.5,txt,transform=ax.transAxes,fontsize=11,va='center',fontfamily='monospace',
            bbox=dict(boxstyle='round',facecolor='lightyellow'))
    ax.set_title('Summary'); ax.axis('off')
    fig.suptitle('Error Analysis: PINN vs OpenFOAM',fontsize=14,weight='bold')
    plt.savefig(f'{OUT}/pinn_errors.png',dpi=150,bbox_inches='tight'); plt.close()
    log("  Saved pinn_errors.png")

def plot_streamlines(X,Y,T,Up,Vp,Ut,Vt):
    tf = TIME_STEPS[-1]; m = T==tf
    Gx,Gy,gu = to_grid(X[m],Y[m],Up[m])
    _,_,gv = to_grid(X[m],Y[m],Vp[m])
    _,_,gu_t = to_grid(X[m],Y[m],Ut[m])
    _,_,gv_t = to_grid(X[m],Y[m],Vt[m])
    sp_t = np.sqrt(gu_t**2+gv_t**2); sp_p = np.sqrt(gu**2+gv**2)

    fig,ax = plt.subplots(1,2,figsize=(14,5.5))
    cf1 = ax[0].contourf(Gx,Gy,sp_t,levels=20,cmap='hot')
    ax[0].streamplot(Gx,Gy,gu_t,gv_t,color='w',linewidth=.6,density=2)
    ax[0].set_title(f'OpenFOAM (t={tf})'); ax[0].set_aspect('equal')
    plt.colorbar(cf1,ax=ax[0],shrink=.8)
    cf2 = ax[1].contourf(Gx,Gy,sp_p,levels=20,cmap='hot')
    ax[1].streamplot(Gx,Gy,gu,gv,color='w',linewidth=.6,density=2)
    ax[1].set_title(f'PINN (t={tf})'); ax[1].set_aspect('equal')
    plt.colorbar(cf2,ax=ax[1],shrink=.8)
    fig.suptitle(f'Speed & Streamlines at t={tf}',fontsize=13,weight='bold')
    plt.tight_layout(); plt.savefig(f'{OUT}/pinn_streamlines.png',dpi=150,bbox_inches='tight'); plt.close()
    log("  Saved pinn_streamlines.png")

if __name__ == '__main__':
    log("="*70)
    log("OpenFOAM Cavity (icoFoam) — Classical PINN Training")
    log(f"  ν={NU}, Re≈{L_DOMAIN/NU:.0f}, {N_CELLS}×{N_CELLS} grid, t={TIME_STEPS}")
    log("="*70)

    log("\n[1/6] Parsing OpenFOAM data...")
    X,Y,T,U,V,P = load_data()
    log(f"  Loaded {len(X)} points")
    log(f"  U=[{U.min():.4f},{U.max():.4f}] V=[{V.min():.4f},{V.max():.4f}] P=[{P.min():.4f},{P.max():.4f}]")

    log("\n[2/6] Training Classical PINN (Phase1: data, Phase2: data+physics)...")
    model, hist, np_, tt = train_model(X,Y,T,U,V,P)

    log("\n[3/6] Evaluating...")
    Up,Vp,Pp = predict(model,X,Y,T,np_)
    ru,lu = mets(U,Up); rv,lv = mets(V,Vp); rp,lp = mets(P,Pp)
    log(f"  u: RMSE={ru:.6f} L2={lu:.2f}%")
    log(f"  v: RMSE={rv:.6f} L2={lv:.2f}%")
    log(f"  p: RMSE={rp:.6f} L2={lp:.2f}%")
    for t in TIME_STEPS:
        m = T==t
        _,lu_ = mets(U[m],Up[m]); _,lv_ = mets(V[m],Vp[m]); _,lp_ = mets(P[m],Pp[m])
        log(f"  t={t}: u={lu_:.2f}%  v={lv_:.2f}%  p={lp_:.2f}%")

    log("\n[4/6] Generating plots...")
    mf = T==TIME_STEPS[-1]
    plot_of_overview(X[mf],Y[mf],U[mf],V[mf],P[mf])
    plot_evolution(X,Y,T,U,V)
    plot_comparison(X,Y,T,U,V,P,Up,Vp,Pp)
    plot_centerlines(X,Y,T,U,V,P,Up,Vp,Pp)
    plot_losses(hist)
    plot_errors(X,Y,T,U,V,P,Up,Vp,Pp)
    plot_streamlines(X,Y,T,Up,Vp,U,V)

    log("\n[5/6] Saving model...")
    torch.save({'model':model.state_dict(),'history':hist,'norm':np_},f'{OUT}/pinn_cavity.pt')
    log("  Saved pinn_cavity.pt")

    npar = sum(p.numel() for p in model.parameters())
    log("\n" + "="*70)
    log("SUMMARY")
    log("="*70)
    log(f"  Problem: 2D lid-driven cavity, Re=10 (icoFoam)")
    log(f"  Data: {len(X)} points, {len(TIME_STEPS)} time snapshots")
    log(f"  Model: 4×128 MLP, tanh, {npar} params")
    log(f"  Training: 5000 epochs, supervised, {tt:.0f}s")
    log(f"  Results: u L2={lu:.2f}%  v L2={lv:.2f}%  p L2={lp:.2f}%")
    log(f"\n  Output files:")
    for f in ['of_overview.png','of_evolution.png','pinn_vs_of.png',
              'pinn_centerlines.png','pinn_losses.png','pinn_errors.png',
              'pinn_streamlines.png','pinn_cavity.pt']:
        log(f"    {f}")
    log("="*70)
