import numpy as np, soundfile as sf, librosa, subprocess, imageio_ffmpeg
SR=48000
FF=imageio_ffmpeg.get_ffmpeg_exe()
o,_=sf.read('work/full48k.wav',dtype='float32')
e1,_=sf.read('work/edited3_48k.wav',dtype='float32')      # жёсткое "т" (как в треке)
e2,_=sf.read('work/edited3soft_48k.wav',dtype='float32')  # мягкое "т"
def cut(x,a,b): return x[int(a*SR):int(b*SR)]
def sil(d): return np.zeros((int(d*SR),2),dtype=np.float32)
def shape(x,fin=0.010,fout=0.260):
    y=x.copy(); n=len(y)
    a=min(int(fin*SR),n//3); b=min(int(fout*SR),n//2)
    if a>0: y[:a]*=np.linspace(0,1,a).astype(np.float32)[:,None]
    if b>0: y[-b:]*=np.linspace(1,0,b).astype(np.float32)[:,None]**2.2
    return y
def rms_norm(x,dbfs=-20.0):
    r=np.sqrt((x**2).mean())+1e-12
    g=10**(dbfs/20)/r
    y=x*g
    pk=np.abs(y).max()
    if pk>0.97: y*=0.97/pk
    return y.astype(np.float32)
def mp3(wav,out,br='256k'):
    subprocess.run([FF,'-y','-i',wav,'-codec:a','libmp3lame','-b:a',br,out],
                   check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)

# --- окна слова "проебали/потеряли" ---
T3=(144.200,145.620)   # начало: смычка "п" (тишина), конец: после "и"
T4=(148.190,149.435)   # начало: смычка "п", конец: провал перед след. слогом

orig3=shape(cut(o,*T3)); new3=shape(cut(e1,*T3)); soft3=shape(cut(e2,*T3)); new4=shape(cut(e1,*T4)); orig4=shape(cut(o,*T4))

# ---------- 1) отдельное слово ----------
main=np.concatenate([sil(0.25),rms_norm(new3,-19.0),sil(0.55)])
sf.write('/tmp/word.wav',main,SR); mp3('/tmp/word.wav','slovo-poteryali.mp3')

# ---------- 2) сравнение ----------
items=[('оригинал «проебали» (2:24)',orig3),
       ('«потеряли» — «т» как в треке',new3),
       ('«потеряли» — «т» помягче',soft3),
       ('«потеряли» — вариант из 2:28',new4)]
parts=[]
for lab,x in items:
    parts += [rms_norm(x,-20.0), sil(0.40)]
for lab,x in items:                       # второй проход — замедленно 0,78x
    m=x.mean(1); s=librosa.effects.time_stretch(m,rate=0.78)
    parts += [rms_norm(np.stack([s,s],1).astype(np.float32),-20.0), sil(0.40)]
cmp_=np.concatenate(parts)
sf.write('/tmp/cmp.wav',cmp_,SR); mp3('/tmp/cmp.wav','slovo-sravnenie.mp3','192k')
for f in ['slovo-poteryali.mp3','slovo-sravnenie.mp3']:
    import os; print(f, os.path.getsize(f),'B')
print('длительность слова: %.2f с' % (len(new3)/SR))
