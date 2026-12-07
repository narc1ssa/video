import numpy as np, soundfile as sf, librosa, matplotlib, sys, scipy.signal as ss
matplotlib.use('Agg'); import matplotlib.pyplot as plt
t0,t1,out = float(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
fmax = float(sys.argv[4]) if len(sys.argv)>4 else 4000
sr=24000
y,_=sf.read('work/full48k.wav',dtype='float32')
mid=(y[:,0]+y[:,1])/2
seg=librosa.resample(mid[int(t0*48000):int(t1*48000)], orig_sr=48000, target_sr=sr)
sos=ss.butter(4,110,'highpass',fs=sr,output='sos'); seg=ss.sosfiltfilt(sos,seg)
n_fft=int(sr*0.032); hop=int(sr*0.004)
D=np.abs(librosa.stft(seg,n_fft=n_fft,hop_length=hop))
Ddb=librosa.amplitude_to_db(D,ref=np.percentile(D,99.9))
fig,ax=plt.subplots(figsize=(24,7))
librosa.display.specshow(Ddb,sr=sr,hop_length=hop,x_axis='time',y_axis='linear',fmin=60,fmax=fmax,ax=ax,cmap='magma',vmin=-75,vmax=-10)
ax.set_xticks(np.arange(0,t1-t0+0.001,0.1)); ax.tick_params(axis='x',labelsize=7,rotation=90)
ax.grid(color='cyan',alpha=0.35,lw=0.5)
ax.set_title(f'{t0:.2f}-{t1:.2f} s (mid, HP110)')
plt.tight_layout(); plt.savefig(out,dpi=100); print('ok',out)
