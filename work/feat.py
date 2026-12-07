import numpy as np, soundfile as sf, scipy.signal as ss, sys
sr=16000
src=sys.argv[1]; t0=float(sys.argv[2]); t1=float(sys.argv[3])
y,_=sf.read(src,dtype='float32')
if y.ndim>1: y=y.mean(1)
seg=y[int(t0*sr):int(t1*sr)]
hop=int(0.010*sr); win=int(0.030*sr)
def band(x,lo,hi):
    sos=ss.butter(4,[lo,hi],'bandpass',fs=sr,output='sos')
    return ss.sosfiltfilt(sos,x)
lf=band(seg,100,500); hf=band(seg,2000,5000); mid=band(seg,500,2000)
print('  t      LF     HF    MID   HF/LF  per')
for i in range(0,len(seg)-win,hop):
    a,b=i,i+win
    L=20*np.log10(np.sqrt(np.mean(lf[a:b]**2))+1e-9)
    H=20*np.log10(np.sqrt(np.mean(hf[a:b]**2))+1e-9)
    M=20*np.log10(np.sqrt(np.mean(mid[a:b]**2))+1e-9)
    s=seg[a:b]*np.hanning(win)
    ac=np.correlate(s,s,'full')[win-1:]
    ac=ac/(ac[0]+1e-9)
    lo,hi=int(sr/450),int(sr/90)
    per=ac[lo:hi].max() if hi<len(ac) else 0
    print(f'{t0+i/sr:7.3f} {L:6.1f} {H:6.1f} {M:6.1f} {H-L:6.1f} {per:4.2f}')
