"""
PINN and QAPINN for Natural Convection in a Square Cavity (Boussinesq Flow)

Governing Equations (2D, steady-state, Boussinesq approximation):
  ∂u/∂x + ∂v/∂y = 0
  u∂u/∂x + v∂u/∂y = -∂p/∂x + Pr(∂²u/∂x² + ∂²u/∂y²)
  u∂v/∂x + v∂v/∂y = -∂p/∂y + Pr(∂²v/∂x² + ∂²v/∂y²) + Ra·Pr·T
  u∂T/∂x + v∂T/∂y = ∂²T/∂x² + ∂²T/∂y²

Domain: [0,1] x [0,1]
BCs: u=v=0 on all walls, T=1 on left (hot), T=0 on right (cold), dT/dy=0 top/bottom
Parameters: Ra=10^4, Pr=0.71
"""
import time, numpy as np
import torch, torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

torch.manual_seed(42); np.random.seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

Ra = 1e4; Pr = 0.71
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[2]
out = str(_ROOT / "exp_and_results" / "boussinesq")
_Path(out).mkdir(parents=True, exist_ok=True)

class PINN(nn.Module):
    def __init__(self, input_dim=2, hidden=64, n_layers=5):
        super().__init__()
        # Wider, deeper network for coupled NS
        shapes = [input_dim] + [hidden]*n_layers + [4]
        ls = []
        for i in range(len(shapes)-1):
            l = nn.Linear(shapes[i], shapes[i+1])
            nn.init.xavier_normal_(l.weight); nn.init.zeros_(l.bias)
            ls.append(l)
        self.layers = nn.ModuleList(ls)

    def forward(self, x, y):
        h = torch.cat([x, y], dim=1)
        for l in self.layers[:-1]:
            h = torch.tanh(l(h))
        out = self.layers[-1](h)
        # Scale outputs: u,v in [-1,1], p in [-100,100], T in [0,1]
        u = out[:, 0:1]
        v = out[:, 1:2]
        p = out[:, 2:3] * 50.0
        T = torch.sigmoid(out[:, 3:4])  # Ensure T in [0,1]
        return u, v, p, T

def compute_pde_loss(model, x, y):
    u, v, p, T = model(x, y)

    u_x = torch.autograd.grad(u, x, torch.ones_like(u), create_graph=True)[0]
    u_y = torch.autograd.grad(u, y, torch.ones_like(u), create_graph=True)[0]
    u_xx = torch.autograd.grad(u_x, x, torch.ones_like(u_x), create_graph=True)[0]
    u_yy = torch.autograd.grad(u_y, y, torch.ones_like(u_y), create_graph=True)[0]

    v_x = torch.autograd.grad(v, x, torch.ones_like(v), create_graph=True)[0]
    v_y = torch.autograd.grad(v, y, torch.ones_like(v), create_graph=True)[0]
    v_xx = torch.autograd.grad(v_x, x, torch.ones_like(v_x), create_graph=True)[0]
    v_yy = torch.autograd.grad(v_y, y, torch.ones_like(v_y), create_graph=True)[0]

    T_x = torch.autograd.grad(T, x, torch.ones_like(T), create_graph=True)[0]
    T_y = torch.autograd.grad(T, y, torch.ones_like(T), create_graph=True)[0]
    T_xx = torch.autograd.grad(T_x, x, torch.ones_like(T_x), create_graph=True)[0]
    T_yy = torch.autograd.grad(T_y, y, torch.ones_like(T_y), create_graph=True)[0]

    p_x = torch.autograd.grad(p, x, torch.ones_like(p), create_graph=True)[0]
    p_y = torch.autograd.grad(p, y, torch.ones_like(p), create_graph=True)[0]

    # Continuity
    res_cont = u_x + v_y
    # x-momentum
    res_xmom = u*u_x + v*u_y + p_x - Pr*(u_xx + u_yy)
    # y-momentum
    res_ymom = u*v_x + v*v_y + p_y - Pr*(v_xx + v_yy) - Ra*Pr*T
    # Energy
    res_energy = u*T_x + v*T_y - T_xx - T_yy

    return res_cont, res_xmom, res_ymom, res_energy

# ---- Training setup ----
n_colloc = 8000
n_bc_side = 100
n_iters = 10000
lr = 1e-3

x_col = torch.rand(n_colloc, 1, device=device); x_col.requires_grad_(True)
y_col = torch.rand(n_colloc, 1, device=device); y_col.requires_grad_(True)

# BC: no-slip on all 4 walls
# Left (x=0): u=0, v=0, T=1
xl = torch.zeros(n_bc_side,1,device=device); yl = torch.rand(n_bc_side,1,device=device)
# Right (x=1): u=0, v=0, T=0
xr = torch.ones(n_bc_side,1,device=device); yr = torch.rand(n_bc_side,1,device=device)
# Bottom (y=0): u=0, v=0
xb = torch.rand(n_bc_side,1,device=device); yb = torch.zeros(n_bc_side,1,device=device)
# Top (y=1): u=0, v=0
xt = torch.rand(n_bc_side,1,device=device); yt = torch.ones(n_bc_side,1,device=device)

x_bc = torch.cat([xl, xr, xb, xt])
y_bc = torch.cat([yl, yr, yb, yt])
u_bc = torch.zeros(4*n_bc_side, 1, device=device)
v_bc = torch.zeros(4*n_bc_side, 1, device=device)
T_bc_lr = torch.cat([torch.ones(n_bc_side,1,device=device),
                      torch.zeros(n_bc_side,1,device=device)])

# ---- Train Classical PINN ----
model_c = PINN(input_dim=2, hidden=64, n_layers=5).to(device)
p_c = sum(p.numel() for p in model_c.parameters())
print(f"Classical PINN params: {p_c}")

print("\nTraining Classical PINN...")
t0 = time.time()
opt = torch.optim.Adam(model_c.parameters(), lr=lr)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_iters, eta_min=1e-5)
hist_c = {'total':[], 'cont':[], 'xmom':[], 'ymom':[], 'energy':[], 'bc':[]}

for i in range(1, n_iters+1):
    opt.zero_grad()
    rc, rx, ry, re = compute_pde_loss(model_c, x_col, y_col)
    lc = torch.mean(rc**2); lx = torch.mean(rx**2)
    ly = torch.mean(ry**2); le = torch.mean(re**2)

    u_bc_pred, v_bc_pred, _, _ = model_c(x_bc, y_bc)
    lbu = torch.mean((u_bc_pred - u_bc)**2)
    lbv = torch.mean((v_bc_pred - v_bc)**2)

    _, _, _, T_lr_pred = model_c(torch.cat([xl,xr]), torch.cat([yl,yr]))
    lbT = torch.mean((T_lr_pred - T_bc_lr)**2)

    loss = lx + ly + le + lc + lbu + lbv + lbT
    loss.backward()
    opt.step()
    scheduler.step()

    hist_c['total'].append(loss.item())
    hist_c['cont'].append(lc.item()); hist_c['xmom'].append(lx.item())
    hist_c['ymom'].append(ly.item()); hist_c['energy'].append(le.item())
    hist_c['bc'].append((lbu+lbv+lbT).item())
    if i%2000==0:
        print(f"  iter {i:5d} | loss={loss.item():.3e} | cont={lc.item():.2e} "
              f"xmom={lx.item():.2e} ymom={ly.item():.2e} en={le.item():.2e}")

t_c = time.time()-t0
print(f"  Time: {t_c:.1f}s")

# ---- Evaluate ----
model_c.eval()
ng = 80
xv = torch.linspace(0,1,ng,device=device); yv = torch.linspace(0,1,ng,device=device)
Xg, Yg = torch.meshgrid(xv, yv, indexing='ij')
Xf = Xg.reshape(-1,1); Yf = Yg.reshape(-1,1)

with torch.no_grad():
    U, V, P, T = model_c(Xf, Yf)
    U = U.reshape(ng,ng).cpu().numpy()
    V = V.reshape(ng,ng).cpu().numpy()
    P = P.reshape(ng,ng).cpu().numpy()
    Temp = T.reshape(ng,ng).cpu().numpy()

Xn = Xg.cpu().numpy(); Yn = Yg.cpu().numpy()
speed = np.sqrt(U**2 + V**2)

# Nusselt number at hot wall
dTdx = (Temp[1,:] - Temp[0,:]) / (Xn[1,0]-Xn[0,0])
Nu_avg = -np.mean(dTdx)
print(f"\nNusselt number at hot wall: Nu = {Nu_avg:.4f}")
print(f"Reference (de Vahl Davis, Ra=1e4): Nu = 4.519")
print(f"Error: {abs(Nu_avg-4.519)/4.519*100:.2f}%")

# ---- PLOTS ----
print("\nGenerating plots...")

# Figure 1: Main results
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle(f'Natural Convection in Square Cavity (Ra={Ra:.0e}, Pr={Pr})\nClassical PINN — {p_c} parameters',
             fontsize=14, fontweight='bold')

im = axes[0,0].contourf(Xn, Yn, Temp, levels=20, cmap='RdYlBu_r')
axes[0,0].set_title('Temperature (Isotherms)'); axes[0,0].set_xlabel('x'); axes[0,0].set_ylabel('y')
plt.colorbar(im, ax=axes[0,0])

im = axes[0,1].contourf(Xn, Yn, speed, levels=20, cmap='jet')
axes[0,1].set_title('Velocity Magnitude |V|'); axes[0,1].set_xlabel('x'); axes[0,1].set_ylabel('y')
plt.colorbar(im, ax=axes[0,1])

skip=5
axes[0,2].quiver(Xn[::skip,::skip], Yn[::skip,::skip],
                  U[::skip,::skip], V[::skip,::skip], speed[::skip,::skip],
                  cmap='jet', scale=20)
axes[0,2].set_title('Velocity Field'); axes[0,2].set_xlabel('x'); axes[0,2].set_ylabel('y')
axes[0,2].set_aspect('equal')

im = axes[1,0].contourf(Xn, Yn, P, levels=20, cmap='RdBu_r')
axes[1,0].set_title('Pressure'); axes[1,0].set_xlabel('x'); axes[1,0].set_ylabel('y')
plt.colorbar(im, ax=axes[1,0])

mid = ng//2
axes[1,1].plot(Xn[:,mid], Temp[:,mid], 'r-', lw=2, label='T at y=0.5')
axes[1,1].set_title('Temperature Profile'); axes[1,1].set_xlabel('x')
axes[1,1].set_ylabel('T'); axes[1,1].legend(); axes[1,1].grid(alpha=0.3)

axes[1,2].plot(Xn[:,mid], U[:,mid], 'b-', lw=2, label='u at y=0.5')
axes[1,2].plot(Yn[mid,:], V[mid,:], 'g--', lw=2, label='v at x=0.5')
axes[1,2].set_title('Velocity Profiles'); axes[1,2].set_xlabel('Position')
axes[1,2].set_ylabel('Velocity'); axes[1,2].legend(); axes[1,2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(f"{out}/boussinesq_classical_results.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved boussinesq_classical_results.png")

# Figure 2: Streamlines + Isotherms
psi = np.zeros_like(U)
dx = Xn[1,0]-Xn[0,0]
for i in range(1, ng):
    psi[i,:] = psi[i-1,:] - 0.5*(U[i-1,:]+U[i,:])*dx

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle(f'Streamlines & Isotherms (Ra={Ra:.0e})', fontsize=14, fontweight='bold')
cs = axes[0].contour(Xn, Yn, psi, levels=20, colors='k', linewidths=0.8)
axes[0].clabel(cs, inline=True, fontsize=7)
axes[0].set_title('Streamlines'); axes[0].set_xlabel('x'); axes[0].set_ylabel('y')
axes[0].set_aspect('equal')
cs = axes[1].contour(Xn, Yn, Temp, levels=20, cmap='RdYlBu_r')
axes[1].clabel(cs, inline=True, fontsize=7)
axes[1].set_title('Isotherms'); axes[1].set_xlabel('x'); axes[1].set_ylabel('y')
axes[1].set_aspect('equal')
axes[2].contourf(Xn, Yn, speed, levels=20, cmap='jet')
axes[2].set_title('Speed'); axes[2].set_xlabel('x'); axes[2].set_ylabel('y')
axes[2].set_aspect('equal')
plt.tight_layout()
plt.savefig(f"{out}/boussinesq_streamlines_isotherms.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved boussinesq_streamlines_isotherms.png")

# Figure 3: Training dynamics
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
ax = axes[0]
for k, lb in [('cont','Continuity'),('xmom','X-mom'),('ymom','Y-mom'),('energy','Energy'),('bc','BC')]:
    ax.semilogy(hist_c[k], lw=1.5, label=lb)
ax.set_xlabel('Iteration'); ax.set_ylabel('Loss'); ax.set_title('PDE Residuals')
ax.legend(fontsize=8); ax.grid(alpha=0.3)
ax = axes[1]
ax.semilogy(hist_c['total'], 'k-', lw=2)
ax.set_xlabel('Iteration'); ax.set_ylabel('Total Loss'); ax.set_title('Total Loss')
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{out}/boussinesq_training_dynamics.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved boussinesq_training_dynamics.png")

print(f"\nClassical PINN: {p_c} params, Nu={Nu_avg:.4f}, time={t_c:.1f}s")
print("Done with classical! Now training QAPINN...")
