import numpy as np, jax, jax.numpy as jnp, circuit as Ci, time
from scipy.integrate import solve_ivp
jax.config.update("jax_enable_x64", True)
def ref(sys, d, method='DOP853', rtol=1e-11, atol=1e-13):
    n=sys['nd']; T=sys['T']
    @jax.jit
    def f(t,y):
        A,B,_,_=sys['slow'](t,d); W=y.reshape(n,n); return (A@W+W@A.T+B@B.T).ravel()
    fn=lambda t,y: np.asarray(f(t,y))
    t0=time.time(); sol=solve_ivp(fn,[0,T],np.zeros(n*n),method=method,rtol=rtol,atol=atol)
    W=sol.y[:,-1].reshape(n,n); return 0.5*(W+W.T), sol.nfev, time.time()-t0
if __name__=="__main__":
  for m in [2,3,4,6,8]:
    sys=Ci.build(m)
    for d in [0.0,0.01,0.05,0.2,0.5]:
        W,nf,tt=ref(sys,d); ev=np.linalg.eigvalsh(W)
        print(m,sys['nd'],d,f"lmin {ev[0]:.3e} l2 {ev[1]:.3e} lmax {ev[-1]:.3e} nfev {nf} {tt:.2f}s",flush=True)
