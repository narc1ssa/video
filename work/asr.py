import sys, json, wave, numpy as np, soundfile as sf, librosa
from vosk import Model, KaldiRecognizer, SetLogLevel
SetLogLevel(-1)
MODEL='/tmp/jarvis/resources/vosk/vosk-model-small-ru-0.22'
mode=sys.argv[1]  # 'base' or 'gram'
src=sys.argv[2] if len(sys.argv)>2 else 'work/full16k.wav'
t0,t1=(float(sys.argv[3]),float(sys.argv[4])) if len(sys.argv)>4 else (0.0,1e9)
m=Model(MODEL)
y,sr=sf.read(src,dtype='float32')
if y.ndim>1: y=y.mean(1)
if sr!=16000: y=librosa.resample(y,orig_sr=sr,target_sr=16000); sr=16000
y=y[int(t0*sr):int(t1*sr)]
pcm=(np.clip(y,-1,1)*32767).astype(np.int16).tobytes()
gram=None
if mode=='gram':
    words="нельзя их но мы вас дали ментальность ла и наша родины прекрасные"
    gram=json.dumps([words], ensure_ascii=False)
r=KaldiRecognizer(m,16000,gram) if gram else KaldiRecognizer(m,16000)
r.SetWords(True)
out=[]
step=int(0.5*sr)
for i in range(0,len(pcm),step*2):
    if r.AcceptWaveform(pcm[i:i+step*2]):
        out.append(json.loads(r.Result()))
out.append(json.loads(r.FinalResult()))
for o in out:
    if 'result' in o:
        for w in o['result']:
            print(f"{w['start']+t0:7.2f} {w['end']+t0:7.2f}  {w['word']}  conf {w['conf']:.2f}")
    elif o.get('text'): print('SEG:', o['text'])
