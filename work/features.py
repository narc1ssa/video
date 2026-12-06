import numpy as np, soundfile as sf, scipy.signal as ss
sr=16000
def load(src):
    y,_=sf.read(src,dtype='float32')
    if y.ndim>1: y=y.mean(1)
    return y
def band(x,lo,hi):
    sos=ss.butter(4,[lo,hi],'bandpass',fs=sr,output='sos')
    return ss.sosfiltfilt(sos,x)
def feats(x,t0,t1,hop=0.005,win=0.030):
    seg=x[int(t0*sr):int(t1*sr)]
    lf=band(seg,100,500); hf=band(seg,2000,5000); mid=band(seg,500,2000)
    h=int(hop*sr); w=int(win*sr)
    out=[]
    for i in range(0,len(seg)-w,h):
        a,b=i,i+w
        L=20*np.log10(np.sqrt(np.mean(lf[a:b]**2))+1e-9)
        H=20*np.log10(np.sqrt(np.mean(hf[a:b]**2))+1e-9)
        M=20*np.log10(np.sqrt(np.mean(mid[a:b]**2))+1e-9)
        s=seg[a:b]*np.hanning(w)
        ac=np.correlate(s,s,'full')[w-1:]; ac=ac/(ac[0]+1e-9)
        lo,hi=int(sr/450),int(sr/90)
        per=ac[lo:hi].max() if hi<len(ac) else 0
        out.append([L,H,M,per*30])
    return np.array(out), t0+np.arange(len(out))*hop
