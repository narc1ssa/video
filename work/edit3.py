import os
import numpy as np, soundfile as sf, scipy.signal as ss, librosa

BURST=float(os.environ.get('BURST',2.40))
DEPTH=float(os.environ.get('DEPTH',0.15))
CLOSD=float(os.environ.get('CLOS',0.035))
OUTF=os.environ.get('OUT','work/edited3_48k.wav')

SR=48000
y,sr=sf.read('work/full48k.wav',dtype='float32'); assert sr==SR
out=y.copy()
def S(t): return int(round(t*SR))

def stretch(x,n_out):
    if x.ndim==2:
        ch=[librosa.effects.time_stretch(x[:,c].astype(np.float32), rate=len(x)/n_out) for c in range(2)]
        r=np.stack(ch,1)
    else:
        r=librosa.effects.time_stretch(x.astype(np.float32), rate=len(x)/n_out)
    if len(r)<n_out:
        shp=(n_out-len(r),r.shape[1]) if r.ndim==2 else (n_out-len(r),)
        r=np.concatenate([r,np.zeros(shp,dtype=np.float32)])
    return r[:n_out]

def replace(buf,t0,t1,fill,fade=0.008):
    a,b=S(t0),S(t1); n=b-a
    fill=fill[:n]
    if len(fill)<n:
        shp=(n-len(fill),fill.shape[1]) if fill.ndim==2 else (n-len(fill),)
        fill=np.concatenate([fill,np.zeros(shp,dtype=np.float32)])
    f=min(S(fade),n//3); w=np.ones(n)
    if f>0: w[:f]=np.linspace(0,1,f); w[-f:]=np.linspace(1,0,f)
    if buf.ndim==2:
        buf[a:b]=buf[a:b]*(1-w)[:,None]+fill*w[:,None]
    else:
        buf[a:b]=buf[a:b]*(1-w)+fill*w

def atten(buf,t0,t1,gain,fade=0.006):
    a,b=S(t0),S(t1); n=b-a; r=np.full(n,gain,dtype=np.float32)
    f=min(S(fade),n//3)
    if f>0: r[:f]=np.linspace(1,gain,f); r[-f:]=np.linspace(gain,1,f)
    buf[a:b]*= r[:,None] if buf.ndim==2 else r

def add_burst(buf,t_at,src,gain=1.0,dur=0.016,aspir=0.030,ref=None):
    sos=ss.butter(4,[1200,5000],'bandpass',fs=SR,output='sos')
    bt=np.stack([ss.sosfiltfilt(sos,src[:,c]) for c in range(2)],axis=1) if src.ndim==2 else ss.sosfiltfilt(sos,src)
    n=S(dur)
    if len(bt)<n:
        bt=np.tile(bt,(int(np.ceil(n/len(bt))),1))[:n]
    bt=bt[:n].copy()
    env=np.exp(-np.linspace(0,3.0,n)).astype(np.float32)
    bt*= env[:,None]
    bt/= (np.abs(bt).max()+1e-9)
    if ref is None: ref=np.sqrt((buf[S(t_at)-S(0.06):S(t_at)]**2).mean())+1e-9
    bt*= ref*gain
    a=S(t_at); buf[a:a+n]+=bt
    # аспирация (шумовой хвост) — делает «т» похожей на настоящую, а не на щелчок
    m=S(aspir)
    noise=np.random.RandomState(0).randn(m,2).astype(np.float32)
    sos2=ss.butter(4,[1400,4500],'bandpass',fs=SR,output='sos')
    noise=np.stack([ss.sosfiltfilt(sos2,noise[:,c]) for c in range(2)],axis=1)
    noise/= (np.abs(noise).max()+1e-9)
    envn=(np.exp(-np.linspace(0,3,m))*0.45).astype(np.float32)
    noise*= (envn*ref*gain*0.40)[:,None]
    a2=S(t_at)+int(0.009*SR)
    buf[a2:a2+m]+=noise[:max(0,min(m,len(buf)-a2))] if a2+m<=len(buf) else noise[:len(buf)-a2]

def tap_tap(buf,t0,t1,unit,n_taps=2,level=1.0):
    a,b=S(t0),S(t1); span=b-a
    step=span//n_taps
    u=unit.astype(np.float32)
    seg_len=step
    fill=np.zeros((span,2),dtype=np.float32)
    for i in range(n_taps):
        s=i*step; e=min(s+seg_len,span)
        if len(u)>=seg_len:
            piece = u[:seg_len] if i==0 else u[-seg_len:]
        else:
            piece = stretch(u,e-s)
        if e-s<8: break
        seg=piece[:e-s].copy()
        f=min(S(0.006), (e-s)//3)
        env=np.ones(e-s,dtype=np.float32)
        if f>0: env[:f]=np.linspace(0,1,f); env[-f:]=np.linspace(1,0,f)
        fill[s:e]+=seg*env[:,None]
    edge=np.abs(np.concatenate([buf[max(0,a-S(0.05)):a],buf[b:min(len(buf),b+S(0.05))]]))
    ref=np.percentile(edge,99.5)+1e-9
    r=np.percentile(np.abs(fill),99.5)+1e-9
    fill*=min(ref/r,1.5)*level
    replace(buf,t0,t1,fill,fade=0.008)

# ---------------- ориентиры по формантам ----------------
INST=[
 dict(name='T1 2:17.2 проебать',
      p=(137.186,137.246), tri=(137.288,137.362), vowelsrc=(137.380,137.450),
      t_at=137.455, b=(137.618,137.668), b_burst=(137.650,137.680), t_src=(137.975,138.005)),
 dict(name='T2 2:20.7 проебать',
      p=(140.678,140.738), tri=(140.762,140.836), vowelsrc=(140.850,140.920),
      t_at=140.905, b=(141.066,141.118), b_burst=(141.100,141.130), t_src=(141.452,141.482)),
 dict(name='T3 2:24.2 проебали',
      p=(144.150,144.262), tri=(144.272,144.346), vowelsrc=(144.360,144.430),
      t_at=144.442, b=(144.586,144.654), b_burst=(144.628,144.658), t_src=(137.975,138.005)),
 dict(name='T4 2:28.2 проебали',
      p=(148.132,148.344), tri=(148.352,148.426), vowelsrc=(148.445,148.515),
      t_at=148.575, b=(148.650,148.722), b_burst=(148.660,148.690), t_src=(141.452,141.482), clos=0.028),
]

for it in INST:
    t0,t1=it['tri']; n=S(t1)-S(t0)
    vowel=out[S(it['vowelsrc'][0]):S(it['vowelsrc'][1])]
    replace(out,t0,t1,stretch(vowel,n),fade=0.010)          # 1) убрать трель -> ровная «о»
    tap_unit=y[S(it['b_burst'][0])-S(0.030):S(it['b_burst'][1])]  # реальный взрыв певца (для глухого приступа)
    c=it.get('clos',CLOSD)
    atten(out, it['t_at']-c, it['t_at']+0.018, DEPTH, fade=0.006)  # 2) смычка (+ тихое окно под взрыв)
    ref=(np.sqrt((y[S(it['t_at'])+S(0.030):S(it['t_at'])+S(0.080)]**2).mean())
         if S(it['t_at'])+S(0.080)<=len(y) else 0.05)
    add_burst(out, it['t_at']+0.001, y[S(it['t_src'][0]):S(it['t_src'][1])], gain=BURST, ref=ref)
    tap_tap(out, it['b'][0], it['b'][1], y[S(t0):S(t1)], n_taps=2, level=1.0)  # 3) «б» -> трель «р»
    print(it['name'],'ok')

sf.write(OUTF,out,SR)
print('written')
