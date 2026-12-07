import sys, json, numpy as np, soundfile as sf, librosa
from vosk import Model, KaldiRecognizer, SetLogLevel
SetLogLevel(-1)
m=Model('/tmp/jarvis/resources/vosk/vosk-model-small-ru-0.22')
src=sys.argv[1]; t0=float(sys.argv[2]); t1=float(sys.argv[3])
words=sys.argv[4].split(',')
y,sr=sf.read(src,dtype='float32')
if y.ndim>1: y=y.mean(1)
if sr!=16000: y=librosa.resample(y,orig_sr=sr,target_sr=16000); sr=16000
y=y[int(t0*sr):int(t1*sr)]
pcm=(np.clip(y,-1,1)*32767).astype(np.int16).tobytes()
gram=json.dumps(words, ensure_ascii=False)
r=KaldiRecognizer(m,16000,gram); r.SetWords(True)
N=int(0.5*sr)
for i in range(0,len(pcm),N):
    if r.AcceptWaveform(pcm[i:i+N]):
        o=json.loads(r.Result())
        if 'result' in o:
            for w in o['result']:
                print(f"{w['start']+t0:7.2f} {w['end']+t0:7.2f}  {w['word']:16s} {w['conf']:.2f}")
o=json.loads(r.FinalResult())
if 'result' in o:
    for w in o['result']:
        print(f">>>{w['start']+t0:7.2f} {w['end']+t0:7.2f}  {w['word']:16s}")
else: print('FINAL TEXT:', o.get('text'))
