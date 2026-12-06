import numpy as np, soundfile as sf, scipy.signal as ss
SR=48000
o,_=sf.read('work/full48k.wav',dtype='float32'); e,_=sf.read('work/edited2_48k.wav',dtype='float32')
def mono(x): return (x[:,0]+x[:,1])/2
om,em=mono(o),mono(e)
def env_db(x,t0,t1):
    a,b=int(t0*SR),int(t1*SR)
    seg=x[a:b]
    sos=ss.butter(4,[250,3800],'bandpass',fs=SR,output='sos')
    b_=ss.sosfiltfilt(sos,seg)
    hop=int(0.002*SR)
    v=np.abs(b_); v=np.convolve(v,np.hanning(hop)/np.hanning(hop).sum(),'same')[::hop]
    d=20*np.log10(v+1e-9); return np.arange(len(d))*0.002+t0, d
def modstrength(x,t0,t1,lo=15,hi=45):
    tt,d=env_db(x,t0,t1)
    d=d-d.mean()
    S=np.abs(np.fft.rfft(d*np.hanning(len(d))))
    f=np.fft.rfftfreq(len(d),0.002)
    band=(f>=lo)&(f<=hi)
    return S[band].sum()/(S.sum()+1e-12)
# 1) смычка [t] должна стать тише
for lab,t in [('T1',137.566),('T2',140.966),('T3',144.452),('T4',148.470)]:
    for name,x in (('orig',om),('new',em)):
        tt,d=env_db(x,t-0.045,t+0.005)
        print(f'{lab} {name} energy just before burst (min dB): {d.min():6.1f}')
    print()
# 2) трель должна появиться на месте "б"
for lab,t0,t1 in [('T1',137.972,138.100),('T2',141.052,141.142),('T3',144.590,144.674),('T4',148.654,148.778)]:
    print(f'{lab} trill-strength  orig {modstrength(om,t0,t1):.3f}   new {modstrength(em,t0,t1):.3f}')
