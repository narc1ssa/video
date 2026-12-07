import numpy as np, soundfile as sf
SR=48000
o,_=sf.read('work/full48k.wav',dtype='float32'); e,_=sf.read('work/edited3_48k.wav',dtype='float32')
d=np.abs(o-e).max(1)
thr=1e-4
idx=np.where(d>thr)[0]
# группируем в интервалы
runs=[]
if len(idx):
    s=idx[0]; p=idx[0]
    for i in idx[1:]:
        if i-p>SR*0.01: runs.append((s,p)); s=i
        p=i
    runs.append((s,p))
print('изменённые интервалы (s):')
for a,b in runs: print(f'  {a/SR:8.3f} - {b/SR:8.3f}   len {(b-a)/SR*1000:6.1f} ms')
print('всего изменено:', f'{len(idx)/SR:.3f} s из {len(o)/SR:.3f} s')
print('RMS orig/new:', f'{np.sqrt((o**2).mean()):.5f}', f'{np.sqrt((e**2).mean()):.5f}')
