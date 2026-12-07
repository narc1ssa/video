import numpy as np, scipy.signal as ss, matplotlib, sys
matplotlib.use('Agg'); import matplotlib.pyplot as plt
sr=16000
x=np.load('work/mid16k.npy')
t0,t1=float(sys.argv[1]),float(sys.argv[2]); out=sys.argv[3]
sos=ss.butter(4,[200,4000],'bandpass',fs=sr,output='sos')
xb=ss.sosfiltfilt(sos,x[int(t0*sr):int(t1*sr)])
# fine envelope, 2 ms
hop=int(0.002*sr)
env=np.abs(xb)
env=np.convolve(env,np.hanning(hop)/np.hanning(hop).sum(),'same')[::hop]
edb=20*np.log10(env+1e-9)
t=np.arange(len(edb))*hop/sr+t0
# trill/modulation strength: 15-45 Hz modulation of the envelope
fs_env=1/ (hop/sr)
win=int(0.05*fs_env)
trill=np.zeros(len(edb))
f=np.fft.rfftfreq(win*4, 1/fs_env)
band=(f>15)&(f<45)
for i in range(win*2, len(edb)-win*2):
    seg=edb[i-win*2:i+win*2]
    seg=seg-seg.mean()
    S=np.abs(np.fft.rfft(seg*np.hanning(len(seg)), n=win*4))
    trill[i]=S[band].max()/(S.sum()+1e-9)
trill=np.convolve(trill,np.ones(5)/5,'same')
fig,axs=plt.subplots(2,1,figsize=(26,7),sharex=True,gridspec_kw={'height_ratios':[2,1]})
axs[0].plot(t,edb,lw=0.8,color='navy'); axs[0].set_ylabel('env dB'); axs[0].grid(alpha=.4)
axs[0].set_xticks(np.arange(t0,t1+1e-9,0.1)); axs[0].tick_params(axis='x',labelsize=7,rotation=90)
axs[1].plot(t,trill,lw=0.9,color='darkred'); axs[1].set_ylabel('trill 15-45Hz'); axs[1].grid(alpha=.4)
axs[1].set_xticks(np.arange(t0,t1+1e-9,0.1))
plt.tight_layout(); plt.savefig(out,dpi=100); print('ok')
