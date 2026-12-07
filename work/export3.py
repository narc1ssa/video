import numpy as np, soundfile as sf, librosa, subprocess, imageio_ffmpeg
SR=48000
FF=imageio_ffmpeg.get_ffmpeg_exe()
o,_=sf.read('work/full48k.wav',dtype='float32'); e,_=sf.read('work/edited3_48k.wav',dtype='float32')
def cut(x,t0,t1): return x[int(t0*SR):int(t1*SR)]
def sil(d): return np.zeros((int(d*SR),2),dtype=np.float32)
def fade(x,d=0.010):
    n=min(int(d*SR),len(x)//4)
    y=x.copy()
    if n>0:
        r=np.linspace(0,1,n).astype(np.float32)
        y[:n]*=r[:,None]; y[-n:]*=r[::-1][:,None]
    return y
def mp3(wav,out,br='320k'):
    subprocess.run([FF,'-y','-i',wav,'-codec:a','libmp3lame','-b:a',br,out],check=True,
                   stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)

# ---------- 1) итоговый трек ----------
sf.write('/tmp/final.wav',e,SR); mp3('/tmp/final.wav','sovetskaya-poteryali.mp3')

# ---------- 2) A/B по фразам ----------
PHR=[('2:17',136.60,138.12),('2:20',140.10,141.62),('2:24',143.60,145.16),('2:28',147.90,149.46)]
parts=[]
for i,(lab,a,b) in enumerate(PHR):
    parts += [fade(cut(o,a,b)), sil(0.45), fade(cut(e,a,b)), sil(1.00)]
ab=np.concatenate(parts)
sf.write('/tmp/ab.wav',ab,SR); mp3('/tmp/ab.wav','sravnenie-original-vs-pravka.mp3')

# ---------- 3) проверка по словам ----------
WRD=[('2:17',137.10,138.12),('2:20',140.60,141.62),('2:24',144.10,145.16),('2:28',148.08,149.46)]
parts=[]
for lab,a,b in WRD:
    ow=cut(o,a,b); nw=cut(e,a,b)
    slow=librosa.effects.time_stretch(nw.mean(1),rate=0.78)
    slow=np.stack([slow,slow],1).astype(np.float32)
    parts += [fade(ow), sil(0.40), fade(nw), sil(0.40), fade(slow), sil(0.90)]
pr=np.concatenate(parts)
sf.write('/tmp/pr.wav',pr,SR); mp3('/tmp/pr.wav','proverka-4-mesta.mp3',br='192k')
print('готово')
for f in ['sovetskaya-poteryali.mp3','sravnenie-original-vs-pravka.mp3','proverka-4-mesta.mp3']:
    import os; print(f, os.path.getsize(f))
