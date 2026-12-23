import numpy as np, jax, jax.numpy as jnp, sys, json, pickle
from scipy.linalg import expm
import core as C, igrf_sys as G
from t_igrf import ref
iters=int(sys.argv[1]); lbi=int(sys.argv[2]); pdeg=sys.argv[3]; seed=int(sys.argv[4])
T=2*np.pi; n=6; A_np=np.array(G.A)
kw={}
if pdeg in ('param','param2'):
    pr=(0.0,np.radians(30.0)); plist=[0,2,5,10,15,20,25,30]
    if pdeg=='param2': kw=dict(width=128,nfreq=6)
else:
    pr=(np.radians(float(pdeg)),)*2; plist=[float(pdeg)]
net=C.GramianNet(n,T,c=1e4,p_range=pr,mode='psd',**kw)
res=C.make_residual(net,G.Afun,G.Bfun)
ps,hist,tm=C.train(net,res,jax.random.PRNGKey(seed),iters=iters,lbfgs_iters=lbi)
print(tm,flush=True)
phi2=lambda ts: np.array([np.linalg.norm(expm(A_np*(T-s)),2)**2 for s in ts])
rows=[]
for d in plist:
    p=np.radians(d); Wr=ref(p); beta,WT,bh=C.certificate(net,ps,res,phi2,p)
    err=np.linalg.norm(WT-Wr,2); lr=np.linalg.eigvalsh(Wr)[0]; lh=np.linalg.eigvalsh(WT)[0]
    dec,_=C.decide(WT,beta,tau=1.0)
    rows.append([d,lr,lh,err,beta,bh,dec])
    print(f"{d:5.1f} lam_ref {lr:10.3e} lam_hat {lh:10.3e} err {err:9.2e} beta {beta:9.2e} (half {bh:9.2e}) relerr {err/np.linalg.norm(Wr,2):.1e} {dec}",flush=True)
np.save(f"igrf_{pdeg}_{seed}_hist.npy",hist)
json.dump(dict(rows=rows,tm=tm),open(f"igrf_{pdeg}_{seed}.json","w"),default=float)
pickle.dump(jax.tree_util.tree_map(np.array,ps),open(f"igrf_{pdeg}_{seed}_params.pkl","wb"))
