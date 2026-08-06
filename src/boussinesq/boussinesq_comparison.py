"""
Natural Convection (Boussinesq): Classical PINN
Reduced settings for reasonable runtime
"""
import time, numpy as np
import torch, torch.nn as nn
import matplotlib
matplotlib.use('Agg')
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
    def __init__(self, input_dim=2, hidden=40, n_layers=3):
        super().__init__()
        shapes = [input_dim]+[hidden]*n_layers+[4]
        ls=[]
        for i in range(len(shapes)-1):
            l=nn.Linear(shapes[i],shapes[i+1])
            nn.init.xavier_normal_(l.weight); nn.init.zeros_(l.bias); ls.append(l)
        self.layers=nn.ModuleList(ls)
    def forward(self,x,y):
        h=torch.cat([x,y],dim=1)
        for l in self.layers[:-1]: h=torch.tanh(l(h))
        o=self.layers[-1](h)
        return o[:,0:1], o[:,1:2], o[:,2:3], torch.sigmoid(o[:,3:4])

def pde_loss(model,x,y):
    u,v,p,T=model(x,y)
    u_x=torch.autograd.grad(u,x,torch.ones_like(u),create_graph=True)[0]
    u_y=torch.autograd.grad(u,y,torch.ones_like(u),create_graph=True)[0]
    u_xx=torch.autograd.grad(u_x,x,torch.ones_like(u_x),create_graph=True)[0]
    u_yy=torch.autograd.grad(u_y,y,torch.ones_like(u_y),create_graph=True)[0]
    v_x=torch.autograd.grad(v,x,torch.ones_like(v),create_graph=True)[0]
    v_y=torch.autograd.grad(v,y,torch.ones_like(v),create_graph=True)[0]
    v_xx=torch.autograd.grad(v_x,x,torch.ones_like(v_x),create_graph=True)[0]
    v_yy=torch.autograd.grad(v_y,y,torch.ones_like(v_y),create_graph=True)[0]
    T_x=torch.autograd.grad(T,x,torch.ones_like(T),create_graph=True)[0]
    T_y=torch.autograd.grad(T,y,torch.ones_like(T),create_graph=True)[0]
    T_xx=torch.autograd.grad(T_x,x,torch.ones_like(T_x),create_graph=True)[0]
    T_yy=torch.autograd.grad(T_y,y,torch.ones_like(T_y),create_graph=True)[0]
    p_x=torch.autograd.grad(p,x,torch.ones_like(p),create_graph=True)[0]
    p_y=torch.autograd.grad(p,y,torch.ones_like(p),create_graph=True)[0]
    rc=u_x+v_y; rx=u*u_x+v*u_y+p_x-Pr*(u_xx+u_yy)
    ry=u*v_x+v*v_y+p_y-Pr*(v_xx+v_yy)-Ra*Pr*T; re=u*T_x+v*T_y-T_xx-T_yy
    return rc,rx,ry,re

n_c=3000; n_bc=60; n_it=3000; lr=5e-4
x_c=torch.rand(n_c,1,device=device); x_c.requires_grad_(True)
y_c=torch.rand(n_c,1,device=device); y_c.requires_grad_(True)
xl=torch.zeros(n_bc,1,device=device); yl=torch.rand(n_bc,1,device=device)
xr=torch.ones(n_bc,1,device=device); yr=torch.rand(n_bc,1,device=device)
xb=torch.rand(n_bc,1,device=device); yb=torch.zeros(n_bc,1,device=device)
xt=torch.rand(n_bc,1,device=device); yt=torch.ones(n_bc,1,device=device)
xbc=torch.cat([xl,xr,xb,xt]); ybc=torch.cat([yl,yr,yb,yt])
ubc=torch.zeros(4*n_bc,1,device=device); vbc=ubc.clone()
Tlr=torch.cat([torch.ones(n_bc,1,device=device),torch.zeros(n_bc,1,device=device)])

model=PINN(input_dim=2,hidden=40,n_layers=3).to(device)
np_=sum(p.numel() for p in model.parameters())
print(f"Params: {np_}")

opt=torch.optim.Adam(model.parameters(),lr=lr)
t0=time.time()
for i in range(1,n_it+1):
    opt.zero_grad()
    rc,rx,ry,re=pde_loss(model,x_c,y_c)
    lc=torch.mean(rc**2); lx=torch.mean(rx**2); ly=torch.mean(ry**2); le=torch.mean(re**2)
    up,vp,_,_=model(xbc,ybc)
    lbu=torch.mean((up-ubc)**2); lbv=torch.mean((vp-vbc)**2)
    _,_,_,Tlr_p=model(torch.cat([xl,xr]),torch.cat([yl,yr]))
    lbT=torch.mean((Tlr_p-Tlr)**2)
    loss=lx+ly+10*le+lc+lbu+lbv+lbT
    loss.backward(); opt.step()
    if i%500==0: print(f"  iter {i:4d} loss={loss.item():.3e}")
t_train=time.time()-t0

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

print(f"\nNu={Nu:.4f} (ref=4.519), params={np_}, time={t_train:.1f}s")

# Plots
fig,axes=plt.subplots(2,3, figsize=(16,10))
fig.suptitle(f'Natural Convection (Ra={Ra:.0e}, Pr={Pr})\nClassical PINN — {np_} params, Nu={Nu:.3f}', fontsize=14, fontweight='bold')
im=axes[0,0].contourf(Xn,Yn,Temp,levels=20,cmap='RdYlBu_r'); axes[0,0].set_title('Isotherms'); plt.colorbar(im,ax=axes[0,0])
im=axes[0,1].contourf(Xn,Yn,speed,levels=20,cmap='jet'); axes[0,1].set_title('Speed |V|'); plt.colorbar(im,ax=axes[0,1])
skip=4
axes[0,2].quiver(Xn[::skip,::skip],Yn[::skip,::skip],U[::skip,::skip],V[::skip,::skip],speed[::skip,::skip],cmap='jet',scale=20)
axes[0,2].set_title('Velocity'); axes[0,2].set_aspect('equal')
im=axes[1,0].contourf(Xn,Yn,P,levels=20,cmap='RdBu_r'); axes[1,0].set_title('Pressure'); plt.colorbar(im,ax=axes[1,0])
mid=ng//2
axes[1,1].plot(Xn[:,mid],Temp[:,mid],'r-',lw=2); axes[1,1].set_title('T at y=0.5'); axes[1,1].grid(alpha=0.3)
axes[1,2].plot(Xn[:,mid],U[:,mid],'b-',lw=2,label='u'); axes[1,2].plot(Yn[mid,:],V[mid,:],'g--',lw=2,label='v')
axes[1,2].legend(); axes[1,2].set_title('Velocity profiles'); axes[1,2].grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{out}/boussinesq_classical_results.png",dpi=150,bbox_inches='tight'); plt.close()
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
plt.tight_layout()
plt.savefig(f"{out}/boussinesq_streamlines_isotherms.png",dpi=150,bbox_inches='tight'); plt.close()
print("Saved boussinesq_streamlines_isotherms.png")

# QAPINN - minimal
print("\n--- QAPINN ---")
import pennylane as qml
nq=2; nql=1
dev=qml.device('default.qubit',wires=nq)
@qml.qnode(dev,interface='torch',diff_method='backprop')
def vqc(inputs,weights):
    xv=inputs[:,0]; yv=inputs[:,1]
    for i in range(nq):
        qml.RY(xv*np.pi,wires=i); qml.RZ(yv*np.pi,wires=i)
    for l in range(nql):
        for i in range(nq):
            qml.RY(weights[l,i,0],wires=i); qml.RZ(weights[l,i,1],wires=i)
        for i in range(nq-1): qml.CNOT(wires=[i,i+1])
    return [qml.expval(qml.PauliZ(i)) for i in range(nq)]

ws={"weights":(nql,nq,2)}
class QAPINN(nn.Module):
    def __init__(self):
        super().__init__()
        self.ql=qml.qnn.TorchLayer(vqc,ws)
        ls=[]
        for i,size in enumerate([nq,20,20,4]):
            if i==0: l=nn.Linear(nq,size)
            else: l=nn.Linear([nq,20,20,4][i-1],size)
            nn.init.xavier_normal_(l.weight); nn.init.zeros_(l.bias); ls.append(l)
        self.cl=nn.ModuleList(ls)
    def forward(self,x,y):
        h=torch.cat([x,y],dim=1)
        h=self.ql(h.cpu()).to(h.device)
        for l in self.cl[:-1]: h=torch.tanh(l(h))
        o=self.cl[-1](h)
        return o[:,0:1],o[:,1:2],o[:,2:3],torch.sigmoid(o[:,3:4])

model_q=QAPINN().to(device)
pq=sum(p.numel() for p in model_q.parameters())
print(f"QAPINN params: {pq}")

opt=torch.optim.Adam(model_q.parameters(),lr=lr)
t0=time.time()
for i in range(1,n_it+1):
    opt.zero_grad()
    rc,rx,ry,re=pde_loss(model_q,x_c,y_c)
    lc=torch.mean(rc**2); lx=torch.mean(rx**2); ly=torch.mean(ry**2); le=torch.mean(re**2)
    up,vp,_,_=model_q(xbc,ybc)
    lbu=torch.mean((up-ubc)**2); lbv=torch.mean((vp-vbc)**2)
    _,_,_,Tlr_p=model_q(torch.cat([xl,xr]),torch.cat([yl,yr]))
    lbT=torch.mean((Tlr_p-Tlr)**2)
    loss=lx+ly+10*le+lc+lbu+lbv+lbT
    loss.backward(); opt.step()
    if i%500==0: print(f"  q iter {i:4d} loss={loss.item():.3e}")
t_q=time.time()-t0

model_q.eval()
with torch.no_grad():
    Uq,Vq,Pq,Tq=model_q(Xf,Yf)
    Uq=Uq.reshape(ng,ng).cpu().numpy(); Vq=Vq.reshape(ng,ng).cpu().numpy()
    Tempq=Tq.reshape(ng,ng).cpu().numpy()
speedq=np.sqrt(Uq**2+Vq**2)
dTdxq=(Tempq[1,:]-Tempq[0,:])/(Xn[1,0]-Xn[0,0])
Nuq=-np.mean(dTdxq)
print(f"QAPINN: Nu={Nuq:.4f}, params={pq}, time={t_q:.1f}s")

# Comparison plot
fig,axes=plt.subplots(2,4,figsize=(20,10))
fig.suptitle(f'Natural Convection: Classical PINN vs QAPINN (Ra={Ra:.0e}, Pr={Pr})',fontsize=14,fontweight='bold')
for row,(Un,Tn,sn,nm,np_) in enumerate([(U,Temp,speed,f'Classical',np_),(Uq,Tempq,speedq,f'QAPINN',pq)]):
    im=axes[row,0].contourf(Xn,Yn,Tn,levels=20,cmap='RdYlBu_r')
    axes[row,0].set_title(f'{nm} ({np_}p)\nIsotherms'); plt.colorbar(im,ax=axes[row,0])
    im=axes[row,1].contourf(Xn,Yn,sn,levels=20,cmap='jet')
    axes[row,1].set_title('Speed'); plt.colorbar(im,ax=axes[row,1])
    cs=axes[row,2].contour(Xn,Yn,Tn,levels=15,cmap='RdYlBu_r')
    axes[row,2].clabel(cs,inline=True,fontsize=7); axes[row,2].set_aspect('equal')
    axes[row,2].set_title('Isotherm lines')
    mid=ng//2
    axes[row,3].plot(Xn[:,mid],Tn[:,mid],'r-',lw=2,label='T at y=0.5')
    axes[row,3].legend(); axes[row,3].grid(alpha=0.3); axes[row,3].set_title('Temperature profile')
plt.tight_layout()
plt.savefig(f"{out}/boussinesq_comparison.png",dpi=150,bbox_inches='tight'); plt.close()
print("Saved boussinesq_comparison.png")

print(f"\n{'='*50}")
print(f"SUMMARY: Classical Nu={Nu:.3f} ({np_}p) vs QAPINN Nu={Nuq:.3f} ({pq}p)")
print(f"Reference: Nu=4.519")
print(f"{'='*50}")
