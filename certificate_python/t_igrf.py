import numpy as np, jax, time
from scipy.integrate import solve_ivp
import igrf_sys as G
n=6; T=2*np.pi
def ref(p):
    @jax.jit
    def f(t,y):
        A=G.Afun(t,p); B=G.Bfun(t,p); W=y.reshape(n,n); return (A@W+W@A.T+B@B.T).ravel()
    s=solve_ivp(lambda t,y:np.asarray(f(t,y)),[0,T],np.zeros(n*n),method='DOP853',rtol=1e-11,atol=1e-13)
    W=s.y[:,-1].reshape(n,n); return 0.5*(W+W.T)
for d in [0,2,5,10,15,20,30]:
    W=ref(np.radians(d)); ev=np.linalg.eigvalsh(W); print(d, ev[:3], ev[-1])
