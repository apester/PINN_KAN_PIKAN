"""Steady Darcy flow -div(k grad p)=0 on (0,2)^2, cell-centred FV, harmonic face averages.
Experiment 1: p=1 on x=0, p=0 on x=2, no flow on y=0,2. Experiment 2: x and y exchanged."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
from scipy.interpolate import RegularGridInterpolator as RGI
L=2.0
def F3(x,y): return 0.3+0.35/(1+np.exp(-(x+0.6*y-1.6)/0.04))
def F4(x,y,th=np.deg2rad(35.0),s1=0.55,s2=0.14):
    xr=(x-1)*np.cos(th)+(y-1)*np.sin(th); yr=-(x-1)*np.sin(th)+(y-1)*np.cos(th)
    return 0.3+0.4*np.exp(-(xr**2/(2*s1**2)+yr**2/(2*s2**2)))
FIELDS={'F3':F3,'F4':F4}
_rs=np.random.default_rng(0); SX,SY=_rs.uniform(0.05,1.95,100),_rs.uniform(0.05,1.95,100)   # same sensors as advection-diffusion

def solve(kfun, N, exp):
    h=L/N; xc=(np.arange(N)+0.5)*h; X,Y=np.meshgrid(xc,xc,indexing='xy')   # K[j,i]: y index j, x index i
    K=kfun(X,Y)
    if exp==2: K=K.T                       # solve experiment 2 as experiment 1 on the transposed field
    hm=lambda a,b: 2*a*b/(a+b)
    idx=np.arange(N*N).reshape(N,N)
    rows,cols,vals=[],[],[]; rhs=np.zeros(N*N); diag=np.zeros((N,N))
    # interior x-faces
    Tx=hm(K[:,:-1],K[:,1:])                # between (j,i) and (j,i+1); factor h/h =1
    Ty=hm(K[:-1,:],K[1:,:])
    for T,a,b in ((Tx,idx[:,:-1],idx[:,1:]),(Ty,idx[:-1,:],idx[1:,:])):
        rows+= [a.ravel(),b.ravel()]; cols+=[b.ravel(),a.ravel()]; vals+=[-T.ravel(),-T.ravel()]
    diag[:,:-1]+=Tx; diag[:,1:]+=Tx; diag[:-1,:]+=Ty; diag[1:,:]+=Ty
    # Dirichlet: left p=1, right p=0, half-cell distance -> transmissibility 2k
    TL=2*K[:,0]; TR=2*K[:,-1]
    diag[:,0]+=TL; diag[:,-1]+=TR; rhs[idx[:,0]]+=TL*1.0
    rows.append(idx.ravel()); cols.append(idx.ravel()); vals.append(diag.ravel())
    A=sp.csr_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(N*N,N*N))
    P=spl.spsolve(A.tocsc(),rhs).reshape(N,N)
    Q=float(np.sum(TR*P[:,-1]))            # outflow through x=2 (per unit depth; h cancels in 2D)
    Qin=float(np.sum(TL*(1-P[:,0])))
    if exp==2: P=P.T
    return xc,P,Q,Qin

def at(xc,P,x,y,method='cubic'):
    # extend to the boundary-free interior interpolation; sensors lie in [0.05,1.95]
    return RGI((xc,xc),P,method=method)(np.c_[y,x])

def grad(xc,P):
    h=xc[1]-xc[0]; gy,gx=np.gradient(P,h,h); return gx,gy
