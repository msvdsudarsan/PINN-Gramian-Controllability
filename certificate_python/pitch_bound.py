"""Proposition (pitch bound): the pitch block of W(T,i) equals sin^2(i) G_p exactly."""
import numpy as np, satellite as S, reference as R, json
P, A, k = S.build(); T = 2*np.pi
Ap = A[np.ix_([1, 4], [1, 4])]
def Bp(t): return np.array([[0, 0, 0], [-2*k[1]*np.sin(t), 0, k[1]*np.cos(t)]])
Gp, _ = R.gramian_ref(lambda t: Ap, Bp, T, 2)
cp = np.linalg.eigvalsh(Gp)
out = dict(Gp=Gp.tolist(), cp_min=cp[0], cp_max=cp[1], rows=[])
for incd in [0.5, 1, 2, 5, 10, 20, 45, 90]:
    i = np.radians(incd)
    W, _ = R.gramian_ref(lambda t: A, lambda t: S.B_of(t, i, k), T, 6)
    blk = W[np.ix_([1, 4], [1, 4])]
    out['rows'].append([incd, float(np.linalg.eigvalsh(W)[0]), float(np.sin(i)**2*cp[0]),
                        float(np.abs(blk - np.sin(i)**2*Gp).max()/np.abs(blk).max())])
for r in out['rows']: print(r)
print("cp", cp)
json.dump(out, open("pitch_bound.json", "w"))
