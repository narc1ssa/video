import numpy as np, soundfile as sf, librosa, sys
src=sys.argv[1]; t0=float(sys.argv[2]); t1=float(sys.argv[3])
y,sr=sf.read(src,dtype='float32')
seg=y[int(t0*sr):int(t1*sr)]
f0,vf,vp=librosa.pyin(seg,fmin=90,fmax=420,sr=sr,frame_length=1024,hop_length=160,fill_na=np.nan)
hop=160/sr
rows=[]
for i in range(len(f0)):
    t=t0+i*hop
    if i%4: continue
    f=f0[i]
    w=int(min(4,len(f0)-i))
    seg_f=f0[i:i+w]
    f=np.nanmedian(seg_f) if np.isfinite(seg_f).any() else np.nan
    print(f'{t:7.2f} {"%6.1f"%f if np.isfinite(f) else "   ---"}')
