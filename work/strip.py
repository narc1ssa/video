import numpy as np, sys
sys.path.insert(0,'work')
from features import feats, load
import os
x=load(os.environ.get('SRC','work/center16k.wav'))
t0,t1=float(sys.argv[1]),float(sys.argv[2])
F,t=feats(x,t0,t1,hop=0.010,win=0.030)
def q(v,lo,hi):
    s=(v-lo)/(hi-lo)*9.999
    return ''.join(str(min(9,max(0,int(z)))) for z in s)
print(f'  t     | LF(100-500) db -46..-28 | HF(2-5k) -50..-30 | MID(.5-2k) -33..-16 | per*30 0..27')
for i in range(0,len(t),4):
    blk=slice(i,i+4)
    L=q(F[blk,0],-46,-28); H=q(F[blk,1],-50,-30); M=q(F[blk,2],-33,-16); P=q(F[blk,3],0,27)
    print(f'{t[i]:7.3f} | {L} | {H} | {M} | {P}')
