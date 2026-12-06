import numpy as np, soundfile as sf, librosa, matplotlib, sys, scipy.signal as ss
matplotlib.use('Agg'); import matplotlib.pyplot as plt
t0,t1=float(sys.argv[1]),float(sys.argv[2]); out=sys.argv[3]
o,sr=sf.read('work/full48k.wav',dtype='float32'); e,_=sf.read('work/edited2_48k.wav',dtype='float32')
def env(x):
    m=(x[:,0]+x[:,1])/2
    seg=m[int(t0*16000):int(t1*16000)]
    sr16=16000
    sos=ss.butter(4,[250,3800],'bandpass',fs=sr16,output='sos')
    b=ss.sosfiltfilt(sos,seg)
    hop=int(0.002*sr16)
    v=np.abs(b)
    v=np.convolve(v,np.hanning(hop)/np.hanning(hop).sum(),'same')[::hop]
    d=20*np.log10(v+1e-9); d-=d.max()
    return np.arange(len(d))*0.002+t0, d
fig,axs=plt.subplots(2,1,figsize=(22,6),sharex=True)
for ax,x,lab in ((axs[0],o,'ОРИГИНАЛ'),(axs[1],e,'ПОСЛЕ ПРАВКИ')):
    tt,d=env(x)
    ax.plot(tt,d,lw=0.9,color='#123')
    ax.set_ylim(-42,2); ax.set_ylabel(lab); ax.grid(alpha=.45)
    ax.set_xticks(np.arange(t0,t1+1e-9,0.05)); ax.tick_params(axis='x',labelsize=7,rotation=90)
plt.tight_layout(); plt.savefig(out,dpi=100); print('ok')
