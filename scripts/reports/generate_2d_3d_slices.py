"""Generate standalone 2D and 3D slice PNGs from trained PINN models"""
import numpy as np
from pathlib import Path
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

torch.manual_seed(42)
np.random.seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

_ROOT = Path(__file__).resolve().parents[2]
_OUT = _ROOT / "exp_and_results" / "heat_equation"
_OUT.mkdir(parents=True, exist_ok=True)

alpha = 0.1; L = 1.0; T = 0.5; n_neurons = 40; n_hidden = 4

class PINN(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        layers = []
        shapes = [input_dim] + [n_neurons] * n_hidden + [1]
        for i in range(len(shapes) - 1):
            layer = nn.Linear(shapes[i], shapes[i+1])
            nn.init.xavier_normal_(layer.weight); nn.init.zeros_(layer.bias)
            layers.append(layer)
        self.layers = nn.ModuleList(layers)
    def forward(self, *args):
        h = torch.cat(args, dim=1)
        for l in self.layers[:-1]: h = torch.tanh(l(h))
        return self.layers[-1](h)

# ========== 2D Slice ==========
print("Training 2D PINN...")
model_2d = PINN(3).to(device)

def analytical_2d(x, y, t):
    return torch.sin(np.pi*x)*torch.sin(np.pi*y)*torch.exp(-2*alpha*np.pi**2*t)

n_ic=200; n_bc=200; n_col=8000; n_it=8000; lr=1e-3

x_ic=torch.rand(n_ic,1,device=device)*L; y_ic=torch.rand(n_ic,1,device=device)*L
t_ic=torch.zeros(n_ic,1,device=device); u_ic=analytical_2d(x_ic,y_ic,t_ic)

n_side=n_bc//4
xb=[torch.zeros(n_side,1,device=device), torch.ones(n_side,1,device=device),
    torch.rand(n_side,1,device=device)*L, torch.rand(n_side,1,device=device)*L]
yb=[torch.rand(n_side,1,device=device)*L, torch.rand(n_side,1,device=device)*L,
    torch.zeros(n_side,1,device=device), torch.ones(n_side,1,device=device)]
x_bc=torch.cat(xb); y_bc=torch.cat(yb); t_bc=torch.rand(n_bc,1,device=device)*T
u_bc=torch.zeros(n_bc,1,device=device)

xc=torch.rand(n_col,1,device=device)*L; xc.requires_grad_(True)
yc=torch.rand(n_col,1,device=device)*L; yc.requires_grad_(True)
tc=torch.rand(n_col,1,device=device)*T; tc.requires_grad_(True)

opt=torch.optim.Adam(model_2d.parameters(),lr=lr)
for i in range(1,n_it+1):
    opt.zero_grad()
    lic=torch.mean((model_2d(x_ic,y_ic,t_ic)-u_ic)**2)
    lbc=torch.mean((model_2d(x_bc,y_bc,t_bc)-u_bc)**2)
    up=model_2d(xc,yc,tc)
    g=torch.autograd.grad(up,[xc,yc,tc],torch.ones_like(up),create_graph=True)
    ux,uy,ut=g[0],g[1],g[2]
    uxx=torch.autograd.grad(ux,xc,torch.ones_like(ux),create_graph=True)[0]
    uyy=torch.autograd.grad(uy,yc,torch.ones_like(uy),create_graph=True)[0]
    lpde=torch.mean((ut-alpha*(uxx+uyy))**2)
    l=lic+lbc+lpde; l.backward(); opt.step()
    if i%2000==0: print(f"  2D iter {i:5d} loss={l.item():.2e}")

# 2D slices
model_2d.eval()
ng=100
xv=torch.linspace(0,L,ng,device=device)
yv=torch.linspace(0,L,ng,device=device)
Xg,Yg=torch.meshgrid(xv,yv,indexing='ij')
Xf=Xg.reshape(-1,1); Yf=Yg.reshape(-1,1)

fig,axes=plt.subplots(2,3,figsize=(16,9))
t_vals=[0.0,0.1,0.25,0.35,0.5]
axes_flat=[axes[0,0],axes[0,1],axes[0,2],axes[1,0],axes[1,1]]
for idx,t_val in enumerate(t_vals):
    ax=axes_flat[idx]
    tt=torch.full((ng*ng,1),t_val,device=device)
    with torch.no_grad():
        Ue=analytical_2d(Xf,Yf,tt).reshape(ng,ng).cpu()
        Up=model_2d(Xf,Yf,tt).reshape(ng,ng).detach().cpu()
    c=ax.contourf(Xg.cpu(),Yg.cpu(),Up,levels=20,cmap='jet')
    ax.set_title(f'2D PINN t={t_val:.2f}'); ax.set_xlabel('x'); ax.set_ylabel('y')
    plt.colorbar(c,ax=ax)
axes[1,2].axis('off')
plt.tight_layout()
plt.savefig(str(_OUT / 'pinn_heat_2d_slices.png'),dpi=150)
plt.close()
print("Saved pinn_heat_2d_slices.png")

# ========== 3D Slices ==========
print("Training 3D PINN...")
model_3d = PINN(4).to(device)

def analytical_3d(x,y,z,t):
    return torch.sin(np.pi*x)*torch.sin(np.pi*y)*torch.sin(np.pi*z)*torch.exp(-3*alpha*np.pi**2*t)

n_ic3=300; n_bc3=600; n_col3=10000; n_it3=6000

x_ic=torch.rand(n_ic3,1,device=device)*L; y_ic=torch.rand(n_ic3,1,device=device)*L
z_ic=torch.rand(n_ic3,1,device=device)*L; t_ic=torch.zeros(n_ic3,1,device=device)
u_ic=analytical_3d(x_ic,y_ic,z_ic,t_ic)

n_bf=n_bc3//6
def sf(axis,val):
    p=torch.rand(n_bf,3,device=device)*L; p[:,axis]=val
    return p[:,0:1],p[:,1:2],p[:,2:3]
axs,ays,azs=[],[],[]
for ax,val in [(0,0),(0,1),(1,0),(1,1),(2,0),(2,1)]:
    xs,ys,zs=sf(ax,val); axs.append(xs); ays.append(ys); azs.append(zs)
x_bc=torch.cat(axs); y_bc=torch.cat(ays); z_bc=torch.cat(azs)
t_bc=torch.rand(n_bc3,1,device=device)*T; u_bc=torch.zeros(n_bc3,1,device=device)

xc=torch.rand(n_col3,1,device=device)*L; xc.requires_grad_(True)
yc=torch.rand(n_col3,1,device=device)*L; yc.requires_grad_(True)
zc=torch.rand(n_col3,1,device=device)*L; zc.requires_grad_(True)
tc=torch.rand(n_col3,1,device=device)*T; tc.requires_grad_(True)

opt=torch.optim.Adam(model_3d.parameters(),lr=lr)
for i in range(1,n_it3+1):
    opt.zero_grad()
    lic=torch.mean((model_3d(x_ic,y_ic,z_ic,t_ic)-u_ic)**2)
    lbc=torch.mean((model_3d(x_bc,y_bc,z_bc,t_bc)-u_bc)**2)
    up=model_3d(xc,yc,zc,tc)
    g=torch.autograd.grad(up,[xc,yc,zc,tc],torch.ones_like(up),create_graph=True)
    ux,uy,uz,ut=g[0],g[1],g[2],g[3]
    uxx=torch.autograd.grad(ux,xc,torch.ones_like(ux),create_graph=True)[0]
    uyy=torch.autograd.grad(uy,yc,torch.ones_like(uy),create_graph=True)[0]
    uzz=torch.autograd.grad(uz,zc,torch.ones_like(uz),create_graph=True)[0]
    lpde=torch.mean((ut-alpha*(uxx+uyy+uzz))**2)
    l=lic+lbc+lpde; l.backward(); opt.step()
    if i%2000==0: print(f"  3D iter {i:5d} loss={l.item():.2e}")

model_3d.eval()
ng3=60
xv=torch.linspace(0,L,ng3,device=device)
yv=torch.linspace(0,L,ng3,device=device)
zv=torch.linspace(0,L,ng3,device=device)
Xg,Yg=torch.meshgrid(xv,yv,indexing='ij')
Xf=Xg.reshape(-1,1); Yf=Yg.reshape(-1,1)

t_val=0.1
z_slices=[0.25,0.5,0.75]
fig,axes=plt.subplots(3,3,figsize=(15,13))
for row,z_val in enumerate(z_slices):
    zf=torch.full((ng3*ng3,1),z_val,device=device)
    tt=torch.full((ng3*ng3,1),t_val,device=device)
    with torch.no_grad():
        Ue=analytical_3d(Xf,Yf,zf,tt).reshape(ng3,ng3).cpu()
        Up=model_3d(Xf,Yf,zf,tt).reshape(ng3,ng3).detach().cpu()
    err=torch.abs(Ue-Up)

    c0=axes[row,0].contourf(Xg.cpu(),Yg.cpu(),Ue,levels=20,cmap='jet')
    axes[row,0].set_title(f'Analytical z={z_val}'); axes[row,0].set_xlabel('x'); axes[row,0].set_ylabel('y')
    plt.colorbar(c0,ax=axes[row,0])

    c1=axes[row,1].contourf(Xg.cpu(),Yg.cpu(),Up,levels=20,cmap='jet')
    axes[row,1].set_title(f'PINN z={z_val}'); axes[row,1].set_xlabel('x'); axes[row,1].set_ylabel('y')
    plt.colorbar(c1,ax=axes[row,1])

    c2=axes[row,2].contourf(Xg.cpu(),Yg.cpu(),err,levels=20,cmap='hot')
    axes[row,2].set_title(f'|Error| z={z_val}'); axes[row,2].set_xlabel('x'); axes[row,2].set_ylabel('y')
    plt.colorbar(c2,ax=axes[row,2])

plt.tight_layout()
plt.savefig(str(_OUT / 'pinn_heat_3d_slices.png'),dpi=150)
plt.close()
print("Saved pinn_heat_3d_slices.png")

print("\nDone! Generated:")
print("  pinn_heat_2d_slices.png  (contour slices at t=0, 0.1, 0.25, 0.35, 0.5)")
print("  pinn_heat_3d_slices.png  (slices at z=0.25, 0.5, 0.75, t=0.1)")
