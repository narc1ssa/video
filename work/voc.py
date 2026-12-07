import numpy as np, soundfile as sf, librosa, scipy.ndimage as ndi
sr=16000
x=np.load('work/mid16k.npy')
n_fft=1024; hop=160
D=librosa.stft(x,n_fft=n_fft,hop_length=hop)
mag=np.abs(D)
def sub(win):
    bg=ndi.median_filter(mag,size=(1,win))
    fg=np.maximum(mag-bg,0)
    mask=fg/(mag+1e-9)
    y=librosa.istft(D*mask,hop_length=hop,length=len(x))
    return y
for win,name in [(150,'vocalA.wav'),(80,'vocalB.wav'),(300,'vocalC.wav')]:
    y=sub(win)
    sf.write('work/'+name,y.astype(np.float32),sr)
print('ok')
