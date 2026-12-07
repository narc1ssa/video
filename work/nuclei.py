import numpy as np, scipy.signal as ss, sys
from scipy.signal import find_peaks
sr=16000
x=np.load('work/mid16k.npy')
t0,t1=float(sys.argv[1]),float(sys.argv[2])
sos=ss.butter(4,[250,4200],'bandpass',fs=sr,output='sos')
xb=ss.sosfiltfilt(sos,x)
env=np.abs(ss.hilbert(xb))
w=int(0.015*sr); env=np.convolve(env,np.hanning(w)/np.hanning(w).sum(),'same')
hop=int(0.005*sr)
e=np.array([env[i:i+hop].mean() for i in range(0,len(env)-hop,hop)])
edb=20*np.log10(e+1e-9)
a,b=int(t0/hop*hop/sr*0+ t0*200), int(t1*200)  # 200 fps
seg=edb[a:b]
# smooth a bit more
k=np.ones(3)/3; seg=np.convolve(seg,k,'same')
peaks,props=find_peaks(seg,distance=int(0.13*200),prominence=2.0)
print(f'# nuclei in {t0}-{t1}s ({len(peaks)})')
prev=None
for p in peaks:
    t=t0+p/200
    d=t-prev if prev else 0
    print(f'{t:7.2f}  gap {d*1000:5.0f}ms  lvl {seg[p]:6.1f}')
    prev=t
