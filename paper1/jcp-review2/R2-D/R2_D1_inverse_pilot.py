"""Finite-budget fixed-alpha inverse mesh pilot; launched only deliberately.
The module is also embedded in the companion Colab notebook.
"""
import csv, hashlib, json, time, math
from pathlib import Path
import numpy as np
import torch
from scipy.interpolate import RegularGridInterpolator
from reference_solver import *
from torch_solver import TorchADI,regulariser
from R2_D0_forward_preflight import load_anchor,resample,prediction,penalty,clean,lo,hi
PROTOCOL='r2d1-v1-fixed-alpha-common-dt002'
def run_case(field,reg,N,out,run_gpu=False,device='cuda'):
 if not run_gpu:print('Not launched: set RUN_GPU=True explicitly.');return
 assert field in ('F2','F3') and reg in ('H1','TV2') and N in (40,80,160)
 assert torch.cuda.is_available() and device=='cuda'
 out=Path(out);assert out.is_dir(), 'Use a pre-existing persistent archive directory'
 m80,anchor,source=load_anchor(field,reg);a=float(anchor['alpha'])
 sigma=.01*np.sqrt(np.mean(clean[field]**2))
 data=clean[field]+sigma*np.random.default_rng([1,FIELD_NAMES.index(field),100,100]).standard_normal(clean[field].shape)
 data_hash=hashlib.sha256(data.tobytes()).hexdigest()
 dt=.002;dev=torch.device(device);h=L/N
 initial=resample(m80,N)
 adi=TorchADI(N,SX,SY,OBS_T,dev,dt_override=dt)
 target=torch.tensor(data,dtype=torch.float64,device=dev)
 def metrics(m):
  pr=adi.predict(torch.exp(m.clamp(lo,hi)))
  chi=(((pr-target)/sigma)**2).mean()
  R=regulariser(m,reg,h,eps=.01);return chi+a*R,chi,R
 def cpu(m):
  D=np.exp(np.clip(m,lo,hi))
  pr=prediction(N,dt,lambda X,Y:D)
  chi=float(np.mean(((pr-data)/sigma)**2));R=penalty(m,h,reg)
  return chi+a*R,chi,R
 def evaluate(m):
  J,chi,R=metrics(m);g=torch.autograd.grad(J,m)[0]
  assert torch.isfinite(J) and torch.isfinite(g).all()
  vals=tuple(float(v.detach()) for v in (J,chi,R))
  np.testing.assert_allclose(vals,cpu(m.detach().cpu().numpy()),rtol=1e-8,atol=1e-10)
  return vals,float(g.abs().max()),g.detach()
 def common(m):
  x=np.linspace(0,L,N+1)
  return RegularGridInterpolator((x,x),np.exp(np.clip(m,lo,hi)))(np.stack([YE,XE],axis=-1))
 # GPU/CPU parity and an actual-mesh directional derivative check before optimizing.
 m=torch.tensor(initial,dtype=torch.float64,device=dev,requires_grad=True)
 torch.cuda.reset_peak_memory_stats()
 vals,gn,g=evaluate(m)
 rng=np.random.default_rng([N,1,FIELD_NAMES.index(field)])
 v=rng.normal(size=initial.shape);v/=np.linalg.norm(v)
 deriv=float((g*torch.tensor(v,device=dev)).sum())
 errs=[]
 for eps in (1e-3,1e-4,1e-5,1e-6):
  fd=(cpu(initial+eps*v)[0]-cpu(initial-eps*v)[0])/(2*eps)
  errs.append(abs(deriv-fd)/max(abs(deriv),abs(fd),1e-10))
 assert min(errs)<=1e-5, ('directional derivative',errs)
 print('GPU preflight PASS',N,'peak GiB',torch.cuda.max_memory_allocated()/2**30,'FD error',min(errs),flush=True)
 del g,m
 truth=FIELDS[field](XE,YE);previous=initial
 key=dict(protocol=PROTOCOL,field=field,seed=1,reg=reg,N=N,dt=dt,alpha=a,source_sha256=source,data_sha256=data_hash)
 for stage,budget in enumerate((40,120),1):
  if (out/'PAUSE_REQUESTED').exists():print('Paused before stage',stage);return
  dest=out/f'{field}_seed1_{reg}_N{N}_stage{stage}.npz'
  previous_hash=hashlib.sha256(np.ascontiguousarray(previous).tobytes()).hexdigest()
  if dest.exists():
   with np.load(dest,allow_pickle=False) as z:
    rec=json.loads(str(z['record']));current=z['m'].copy()
    assert rec['key']==key and rec['stage']==stage and rec['budget']==budget and rec['previous_sha256']==previous_hash
    assert current.shape==previous.shape and np.isfinite(current).all()
    np.testing.assert_allclose(z['D_common'],common(current),rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(cpu(current),[rec[k] for k in ('J','chi2','R')],rtol=1e-8,atol=1e-10)
   previous=current;print('Validated existing',dest.name,flush=True);continue
  start=time.perf_counter();m=torch.tensor(previous,dtype=torch.float64,device=dev,requires_grad=True)
  val0,g0,_=evaluate(m);D0=common(previous)
  opt=torch.optim.LBFGS([m],lr=1.,max_iter=budget,history_size=20,tolerance_grad=1e-10,tolerance_change=1e-14,line_search_fn='strong_wolfe')
  trace=[]
  def closure():
   opt.zero_grad();J,chi,R=metrics(m);J.backward()
   assert torch.isfinite(J) and torch.isfinite(m.grad).all()
   trace.append([float(x.detach()) for x in (J,chi,R)]);return J
  opt.step(closure)
  vals,gn,_=evaluate(m);j,chi,R=vals
  current=m.detach().cpu().numpy().copy();D=common(current);st=opt.state[m]
  Jchange=(val0[0]-j)/max(abs(val0[0]),1e-12);errchange=rel(D,truth)-rel(D0,truth);gridchange=rel(D,D0)
  assert j<=val0[0]+1e-8 and len(trace)==st['func_evals']
  rec=dict(key=key,stage=stage,budget=budget,previous_sha256=previous_hash,J=j,chi2=chi,R=R,initial_J=val0[0],initial_chi2=val0[1],gradient_inf=gn,initial_gradient_inf=g0,iterations=int(st['n_iter']),closure_evals=len(trace),D_err=rel(D,truth),D_err_inner=rel(D[INNER],truth[INNER]),relative_J_improvement=Jchange,D_err_change=errchange,D_grid_relative_change=gridchange,flag=bool(abs(Jchange)>.01 or abs(errchange)>.01 or gridchange>.02),discrepancy_feasible=bool(chi<=1),clamp_fraction=float(np.mean((current<=lo)|(current>=hi))),gpu=torch.cuda.get_device_name(0),torch_version=str(torch.__version__),seconds=time.perf_counter()-start,peak_GiB=torch.cuda.max_memory_allocated()/2**30,trace=trace)
  tmp=dest.with_suffix('.tmp.npz');np.savez_compressed(tmp,m=current,D_common=D,record=np.asarray(json.dumps(rec)))
  with np.load(tmp,allow_pickle=False) as z:assert np.array_equal(z['m'],current)
  tmp.replace(dest);previous=current
  print(dest.name,{k:v for k,v in rec.items() if k!='trace'},flush=True)
