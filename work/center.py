import numpy as np, soundfile as sf, librosa
sr=48000
y,_=sf.read('work/full48k.wav',dtype='float32')
L,R=y[:,0],y[:,1]
M=(L+R)/2; S=(L-R)/2
n_fft=2048; hop=512
DM=librosa.stft(M,n_fft=n_fft,hop_length=hop)
DS=librosa.stft(S,n_fft=n_fft,hop_length=hop)
pm=np.abs(DM)**2; ps=np.abs(DS)**2
mask=pm/(pm+ps+1e-12)
mask=np.clip((mask-0.55)/0.35,0,1)   # soft: keep only strongly-centered bins
yc=librosa.istft(DM*mask,hop_length=hop,length=len(M))
sf.write('work/center48k.wav',yc.astype(np.float32),sr)
import subprocess, imageio_ffmpeg
ff=imageio_ffmpeg.get_ffmpeg_exe()
subprocess.run([ff,'-y','-loglevel','error','-i','work/center48k.wav','-ar','16000','-ac','1','work/center16k.wav'],check=True)
print('ok')
