import numpy as np, soundfile as sf, scipy.signal as ss
sr=16000
src='work/vocalB.wav'
x,_=sf.read(src,dtype='float32')
sos=ss.butter(4,[300,2600],'bandpass',fs=sr,output='sos')
xb=ss.sosfiltfilt(sos,x)
hop=1  # 1ms -> use 2ms frames
fs=500
env=np.abs(xb)
n=int(sr/fs)
env=np.convolve(env,np.hanning(n)/np.hanning(n).sum(),'same')[::n]
L=len(env)
win=int(0.07*fs); pad=win*2
score=np.zeros(L)
freqs=np.fft.rfftfreq(pad,1/fs)
band=(freqs>=18)&(freqs<=45)
tot=~((freqs>=0)&(freqs<8))
for i in range(win, L-win):
    seg=env[i-win//2:i+win//2]
    if seg.std()<1e-4: continue
    seg=(seg-seg.mean())*np.hanning(len(seg))
    S=np.abs(np.fft.rfft(seg,n=pad))
    score[i]=S[band].sum()/(S[tot].sum()+1e-9)
score=np.convolve(score,np.ones(3)/3,'same')
t=np.arange(L)/fs
# local maxima
from scipy.signal import find_peaks
p,pr=find_peaks(score,distance=int(0.10*fs),prominence=0.01)
sel=[(t[i],score[i]) for i in p if 130<t[i]<167 and score[i]>0.05]
for tt,s in sorted(sel,key=lambda z:-z[1])[:40]:
    print(f'{tt:7.2f}  {s:.3f}')
