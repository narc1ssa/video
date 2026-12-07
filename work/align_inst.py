import numpy as np
from features import feats, load
x=load('work/center16k.wav')
# reference template around T1 [p] closure 137.19 .. word end 138.60
T,tt=feats(x,137.05,138.75)
T=(T-T.mean(0))/ (T.std(0)+1e-6)
def match(tc, span=(1.3,1.9)):
    best=None
    for off in np.arange(-0.6,0.6,0.005):
        c=tc+off
        F,_=feats(x,c-0.14,c-0.14+1.7)
        if len(F)!=len(T):
            n=min(len(F),len(T)); A,B=F[:n],T[:n]
        else: A,B=F,T
        A=(A-A.mean(0))/(A.std(0)+1e-6)
        score=np.mean(np.sum(A*B,axis=1))/B.shape[1]
        if best is None or score>best[1]: best=(off,score)
    return best
for name,tc in [('T1',137.19),('T2',140.64),('T3',144.15),('T4',148.14)]:
    off,sc=match(tc)
    print(f'{name}: anchor candidate {tc:.2f} -> best offset {off:+.3f}  => P_CLOS={tc+off:.3f}  score {sc:.3f}')
