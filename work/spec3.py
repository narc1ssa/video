import numpy as np, soundfile as sf, matplotlib, sys
matplotlib.use('Agg'); import matplotlib.pyplot as plt
SR=48000
o,_=sf.read('work/full48k.wav',dtype='float32'); e,_=sf.read('work/edited3_48k.wav',dtype='float32')
def m(x): return (x[:,0]+x[:,1])/2
om,em=m(o),m(e)
cases=[('T1 2:17.2',137.15,138.05),('T2 2:20.7',140.62,141.52),('T3 2:24.2',144.16,145.06),('T4 2:28.2',148.10,149.00)]
fig,axs=plt.subplots(8,1,figsize=(20,20))
for i,(lab,t0,t1) in enumerate(cases):
    for j,(x,nm) in enumerate(((om,'ОРИГИНАЛ'),(em,'ПОСЛЕ'))):
        ax=axs[i*2+j]
        seg=x[int(t0*SR):int(t1*SR)]
        ax.specgram(seg,NFFT=1024,Fs=SR,noverlap=768,cmap='magma',
                    vmin=-110,vmax=-25)
        ax.set_ylim(0,5000); ax.set_xlim(0,t1-t0)
        ax.set_ylabel(f'{lab} {nm}',fontsize=9)
        ax.set_xticks(np.arange(0,t1-t0+1e-9,0.02),minor=True)
        ax.set_xticks(np.arange(0,t1-t0+1e-9,0.05))
        ax.tick_params(labelsize=6); ax.grid(alpha=.3,color='w',lw=.3)
plt.tight_layout(); plt.savefig('work/spec3.png',dpi=88); print('ok')
