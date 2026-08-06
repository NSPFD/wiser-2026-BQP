"""
Natural Convection (Boussinesq) — Classical PINN only
Minimal settings for fast convergence
"""
import time, numpy as np
import torch, torch.nn as nn
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

torch.manual_seed(42); np.random.seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

Ra=1e4; Pr=0.71
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[2]
out = str(_ROOT / "exp_and_results" / "boussinesq")
_Path(out).mkdir(parents=True, exist_ok=True)

class PINN(nn.Module):
    def __init__(self):
        super().__init__()
        ls=[]
        for i,size in enumerate([2,40,40,40,4]):
            if i==0: l=nn.Linear(2,size)
            else: l=nn.Linear([2,40,40,40][i-1],size)
            nn.init.xavier_normal_(l.weight); nn.init.zeros_(l.bias); ls.append(l)
        self.layers=nn.ModuleList(ls)
    def forward(self,x,y):
        h=torch.cat([x,y],dim=1)
        for l in self.layers[:-1]: h=torch.tanh(l(h))
        o=self.layers[-1](h)
        return o[:,0:1],o[:,1:2],o[:,2:3],torch.sigmoid(o[:,3:4])

n_col=2000; n_bc=50; n_it=2000; lr=5e-4

x_c=torch.rand(n_col,1,device=device); x_c.requires_grad_(True)
y_c=torch.rand(n_col,1,device=device); y_c.requires_grad_(True)
xl=torch.zeros(n_bc,1,device=device); yl=torch.rand(n_bc,1,device=device)
xr=torch.ones(n_bc,1,device=device); yr=torch.rand(n_bc,1,device=device)
xb=torch.rand(n_bc,1,device=device); yb=torch.zeros(n_bc,1,device=device)
xt=torch.rand(n_bc,1,device=device); yt=torch.ones(n_bc,1,device=device)
xbc=torch.cat([xl,xr,xb,xt]); ybc=torch.cat([yl,yr,yb,yt])
ubc=torch.zeros(4*n_bc,1,device=device); vbc=ubc.clone()
Tlr=torch.cat([torch.ones(n_bc,1,device=device),torch.zeros(n_bc,1,device=device)])

model=PINN().to(device)
np_=sum(p.numel() for p in model.parameters())
print(f"Params: {np_}")

def loss_fn(model):
    u,v,p,T=model(x_c,y_c)
    u_x=torch.autograd.grad(u,x_c,torch.ones_like(u),create_graph=True)[0]
    u_y=torch.autograd.grad(u,y_c,torch.ones_like(u),create_graph=True)[0]
    u_xx=torch.autograd.grad(u_x,x_c,torch.ones_like(u_x),create_graph=True)[0]
    u_yy=torch.autograd.grad(u_y,y_c,torch.ones_like(u_y),create_graph=True)[0]
    v_x=torch.autograd.grad(v,x_c,torch.ones_like(v),create_graph=True)[0]
    v_y=torch.autograd.grad(v,y_c,torch.ones_like(v),create_graph=True)[0]
    v_xx=torch.autograd.grad(v_x,x_c,torch.ones_like(v_x),create_graph=True)[0]
    v_yy=torch.autograd.grad(v_y,y_c,torch.ones_like(v_y),create_graph=True)[0]
    T_x=torch.autograd.grad(T,x_c,torch.ones_like(T),create_graph=True)[0]
    T_y=torch.autograd.grad(T,y_c,torch.ones_like(T),create_graph=True)[0]
    T_xx=torch.autograd.grad(T_x,x_c,torch.ones_like(T_x),create_graph=True)[0]
    T_yy=torch.autograd.grad(T_y,y_c,torch.ones_like(T_y),create_graph=True)[0]
    p_x=torch.autograd.grad(p,x_c,torch.ones_like(p),create_graph=True)[0]
    p_y=torch.autograd.grad(p,y_c,torch.ones_like(p),create_graph=True)[0]
    lc=torch.mean((u_x+v_y)**2)
    lx=torch.mean((u*u_x+v*u_y+p_x-Pr*(u_xx+u_yy))**2)
    ly=torch.mean((u*v_x+v*v_y+p_y-Pr*(v_xx+v_yy)-Ra*Pr*T)**2)
    le=torch.mean((u*T_x+v*T_y-T_xx-T_yy)**2)
    up,vp,_,_=model(xbc,ybc)
    lbu=torch.mean((up-ubc)**2); lbv=torch.mean((vp-vbc)**2)
    _,_,_,Tlr_p=model(torch.cat([xl,xr]),torch.cat([yl,yr]))
    lbT=torch.mean((Tlr_p-Tlr)**2)
    return lx+ly+10*le+lc+lbu+lbv+lbT

opt=torch.optim.Adam(model.parameters(),lr=lr)
t0=time.time()
for i in range(1,n_it+1):
    opt.zero_grad()
    l=loss_fn(model); l.backward(); opt.step()
    if i%500==0: print(f"  iter {i:4d} loss={l.item():.3e}")
t_train=time.time()-t0
print(f"Training: {t_train:.1f}s")

model.eval(); ng=60
xv=torch.linspace(0,1,ng,device=device); yv=torch.linspace(0,1,ng,device=device)
Xg,Yg=torch.meshgrid(xv,yv,indexing='ij'); Xf=Xg.reshape(-1,1); Yf=Yg.reshape(-1,1)
with torch.no_grad():
    U,V,P,T=model(Xf,Yf)
    U=U.reshape(ng,ng).cpu().numpy(); V=V.reshape(ng,ng).cpu().numpy()
    P=P.reshape(ng,ng).cpu().numpy(); Temp=T.reshape(ng,ng).cpu().numpy()
Xn=Xg.cpu().numpy(); Yn=Yg.cpu().numpy()
speed=np.sqrt(U**2+V**2)
dTdx=(Temp[1,:]-Temp[0,:])/(Xn[1,0]-Xn[0,0])
Nu=-np.mean(dTdx)
print(f"Nu={Nu:.4f} (ref=4.519)")

# Plots
fig,axes=plt.subplots(2,3,figsize=(16,10))
fig.suptitle(f'Natural Convection (Ra={Ra:.0e}, Pr={Pr})\nClassical PINN — {np_} params, Nu={Nu:.3f}',fontsize=14,fontweight='bold')
im=axes[0,0].contourf(Xn,Yn,Temp,levels=20,cmap='RdYlBu_r'); axes[0,0].set_title('Isotherms'); plt.colorbar(im,ax=axes[0,0])
im=axes[0,1].contourf(Xn,Yn,speed,levels=20,cmap='jet'); axes[0,1].set_title('Speed |V|'); plt.colorbar(im,ax=axes[0,1])
skip=4
axes[0,2].quiver(Xn[::skip,::skip],Yn[::skip,::skip],U[::skip,::skip],V[::skip,::skip],speed[::skip,::skip],cmap='jet',scale=20)
axes[0,2].set_title('Velocity'); axes[0,2].set_aspect('equal')
im=axes[1,0].contourf(Xn,Yn,P,levels=20,cmap='RdBu_r'); axes[1,0].set_title('Pressure'); plt.colorbar(im,ax=axes[1,0])
mid=ng//2
axes[1,1].plot(Xn[:,mid],Temp[:,mid],'r-',lw=2); axes[1,1].set_title('T at y=0.5'); axes[1,1].grid(alpha=0.3)
axes[1,2].plot(Xn[:,mid],U[:,mid],'b-',lw=2,label='u at y=0.5'); axes[1,2].plot(Yn[mid,:],V[mid,:],'g--',lw=2,label='v at x=0.5')
axes[1,2].legend(); axes[1,2].set_title('Velocity'); axes[1,2].grid(alpha=0.3)
plt.tight_layout(); plt.savefig(f"{out}/boussinesq_classical_results.png",dpi=150,bbox_inches='tight'); plt.close()
print("Saved boussinesq_classical_results.png")

psi=np.zeros_like(U); dx=Xn[1,0]-Xn[0,0]
for i in range(1,ng): psi[i,:]=psi[i-1,:]-0.5*(U[i-1,:]+U[i,:])*dx
fig,axes=plt.subplots(1,3,figsize=(15,5))
fig.suptitle(f'Streamlines & Isotherms (Ra={Ra:.0e})',fontsize=14,fontweight='bold')
cs=axes[0].contour(Xn,Yn,psi,levels=20,colors='k',linewidths=0.8); axes[0].clabel(cs,inline=True,fontsize=7)
axes[0].set_title('Streamlines'); axes[0].set_aspect('equal')
cs=axes[1].contour(Xn,Yn,Temp,levels=20,cmap='RdYlBu_r'); axes[1].clabel(cs,inline=True,fontsize=7)
axes[1].set_title('Isotherms'); axes[1].set_aspect('equal')
axes[2].contourf(Xn,Yn,speed,levels=20,cmap='jet'); axes[2].set_title('Speed'); axes[2].set_aspect('equal')
plt.tight_layout(); plt.savefig(f"{out}/boussinesq_streamlines_isotherms.png",dpi=150,bbox_inches='tight'); plt.close()
print("Saved boussinesq_streamlines_isotherms.png")
print(f"Done: {np_} params, Nu={Nu:.4f}, time={t_train:.1f}s")
