import numpy as np, soundfile as sf, librosa, sys
SR=16000
src=sys.argv[1]; t0=float(sys.argv[1+1]); t1=float(sys.argv[3])
y,_=sf.read(src,dtype='float32')
if y.ndim>1: y=(y[:,0]+y[:,1])/2
seg=y[int(t0*SR):int(t1*SR)]
hop=int(0.010*SR); win=int(0.030*SR)
rows=[]
for i in range(0,len(seg)-win,hop):
    w=seg[i:i+win]*np.hanning(win); w=np.append(w[0], w[1:]-0.63*w[:-1])
    e=20*np.log10(np.sqrt((seg[i:i+win]**2).mean())+1e-9)
    try: a=librosa.lpc(w, order=14)
    except Exception: rows.append((t0+i/SR,None,None,e)); continue
    r=np.roots(a); r=r[np.imag(r)>=0]
    fr=np.angle(r)*SR/(2*np.pi); bw=-0.5*(SR/(2*np.pi))*np.log(np.abs(r)+1e-12)
    ok=(fr>200)&(fr<3800)&(bw<400); fr=np.sort(fr[ok])
    rows.append((t0+i/SR, fr[0] if len(fr)>0 else None, fr[1] if len(fr)>1 else None, e))
# печать по 3 отсчёта в строку
for i in range(0,len(rows),3):
    line=[]
    for t,f1,f2,e in rows[i:i+3]:
        if f1 is None: line.append(f'{t:7.2f}  ----/---- ({e:5.0f})')
        elif f1 is None or f2 is None: line.append(f'{t:7.2f}  ----/---- ({e:5.0f})')
        else: line.append(f'{t:7.2f}  {f1:4.0f}/{f2:4.0f} ({e:5.0f})')
    print(' | '.join(line))
