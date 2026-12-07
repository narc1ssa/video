import sys, json, numpy as np, soundfile as sf, librosa
from vosk import Model, KaldiRecognizer, SetLogLevel
SetLogLevel(-1)
m=Model('/tmp/jarvis/resources/vosk/vosk-model-small-ru-0.22')
src, t0, t1 = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
y,sr=sf.read(src,dtype='float32')
if y.ndim>1: y=y.mean(1)
if sr!=16000: y=librosa.resample(y,orig_sr=sr,target_sr=16000); sr=16000
y=y[int(t0*sr):int(t1*sr)]
pcm=(np.clip(y,-1,1)*32767).astype(np.int16).tobytes()
r=KaldiRecognizer(m,16000); r.SetWords(True)
N=int(0.25*sr*2)
for i in range(0,len(pcm),N):
    if r.AcceptWaveform(pcm[i:i+N]):
        o=json.loads(r.Result())
        if 'result' in o:
            for w in o['result']:
                print(f"{w['start']+t0:7.2f} {w['end']+t0:7.2f}  {w['word']:15s} {w['conf']:.2f}")
        elif o.get('text'): print(f"  SEG {o['text']}")
o=json.loads(r.FinalResult())
if 'result' in o:
    for w in o['result']: print(f">>> {w['start']+t0:7.2f} {w['end']+t0:7.2f}  {w['word']:15s}")
elif o.get('text'): print('  FINAL', o['text'])
