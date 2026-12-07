import numpy as np, soundfile as sf, scipy.signal as ss, sys
sr=16000
src=sys.argv[1]; t0=float(sys.argv[2]); t1=float(sys.argv[3])
y,sr0=sf.read(src,dtype='float32')
if y.ndim>1: y=y.mean(1)
seg=y[int(t0*sr0):int(t1*sr0)]
sos=ss.butter(4,[150,4000],'bandpass',fs=sr0,output='sos')
seg=ss.sosfiltfilt(sos,seg)
hop=int(0.002*sr0)
env=np.abs(seg)
env=np.convolve(env,np.hanning(hop)/np.hanning(hop).sum(),'same')[::hop]
db=20*np.log10(env+1e-9)
# normalise to max
db-=db.max()
n=50  # chars per 200ms -> 2ms per char, 100 chars per line = 200ms
chars=' .:-=+*#%@'
print(f'{src} {t0}-{t1}  (2ms/char, 200ms per line, 0 dB=max)')
for i in range(0,len(db),100):
    t=t0+i*hop/sr0
    row=db[i:i+100]
    s=''.join(chars[min(9,max(0,int((v+45)/45*9)))] for v in row)
    print(f'{t:7.3f} |{s}|')
