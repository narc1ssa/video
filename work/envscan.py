import numpy as np, soundfile as sf, scipy.signal as ss, sys
SR=48000
o,_=sf.read('work/full48k.wav',dtype='float32'); e,_=sf.read('work/edited3_48k.wav',dtype='float32')
def mono(x): return (x[:,0]+x[:,1])/2
om,em=mono(o),mono(e)
sos=ss.butter(4,[250,3800],'bandpass',fs=SR,output='sos')
def prof(x,t0,t1,hop=0.005):
    a,b=int(t0*SR),int(t1*SR); seg=x[a:b]
    f=ss.sosfiltfilt(sos,seg); h=int(hop*SR)
    v=np.abs(f); v=np.convolve(v,np.hanning(h)/np.hanning(h).sum(),'same')[::h]
    return np.arange(len(v))*hop+t0, 20*np.log10(v+1e-9)
t0,t1=float(sys.argv[1]),float(sys.argv[2]); lab=sys.argv[3] if len(sys.argv)>3 else "span"
for x0,x1 in [(t0,t1)]:
    t1_,d1=prof(om,x0,x1); t2_,d2=prof(em,x0,x1)
    print(f'{lab}   (orig / new, dB)')
    for a,b,c in zip(t1_,d1,d2):
        flag=''
        if b<0: pass
        print(f'  {a:8.3f}  {b:7.1f}  {c:7.1f}  {"<-- diff" if abs(b-c)>1.0 else ""}')
