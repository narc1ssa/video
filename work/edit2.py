import numpy as np, soundfile as sf, scipy.signal as ss, librosa, sys

SR=48000
y,sr=sf.read('work/full48k.wav',dtype='float32'); assert sr==SR
out=y.copy()
def S(t): return int(round(t*SR))

def stretch(x, n_out):
    """pitch-preserving time stretch (mono or (n,2))"""
    if x.ndim==2:
        ch=[librosa.effects.time_stretch(x[:,c].astype(np.float32), rate=len(x)/n_out) for c in range(2)]
        r=np.stack(ch,axis=1)
    else:
        r=librosa.effects.time_stretch(x.astype(np.float32), rate=len(x)/n_out)
    if len(r)<n_out: r=np.concatenate([r, np.repeat(r[-1:],n_out-len(r),axis=0)])
    return r[:n_out]

def replace(buf,t0,t1,fill,fade=0.008):
    a,b=S(t0),S(t1); n=b-a
    fill=fill[:n]
    if len(fill)<n:
        shp=(n-len(fill),fill.shape[1]) if fill.ndim==2 else (n-len(fill),)
        fill=np.concatenate([fill,np.zeros(shp,dtype=np.float32)])
    f=min(S(fade), n//3)
    w=np.ones(n)
    if f>0:
        w[:f]=np.linspace(0,1,f); w[-f:]=np.linspace(1,0,f)
    buf[a:b]=buf[a:b]*(1-w)[:,None if buf.ndim==2 else None] if buf.ndim==2 else buf[a:b]*(1-w)
    buf[a:b]+= fill*w[:,None] if buf.ndim==2 else fill*w
    return buf

def attenuate(buf,t0,t1,gain,fade=0.006):
    a,b=S(t0),S(t1); n=b-a; r=np.full(n,gain,dtype=np.float32)
    f=min(S(fade),n//3)
    if f>0:
        r[:f]=np.linspace(1,gain,f); r[-f:]=np.linspace(gain,1,f)
    buf[a:b]*= r[:,None] if buf.ndim==2 else r

def synth_t_onset(buf, t_at, b_burst, gain=1.0):
    """смычка + взрыв [t'] (палатализованный)"""
    hop=S(0.030)
    # смычка: короткая тишина в вокале (и в подложке — 30 мс незаметны)
    attenuate(buf, t_at-0.026, t_at, 0.16)
    src=b_burst.copy()
    sos=ss.butter(4,[1700,5600],'bandpass',fs=SR,output='sos')
    if src.ndim==2: bt=np.stack([ss.sosfiltfilt(sos,src[:,c]) for c in range(2)],axis=1)
    else: bt=ss.sosfiltfilt(sos,src)
    n=S(0.032)
    if len(bt)<n:
        bt=np.concatenate([bt,np.zeros((n-len(bt),)+bt.shape[1:],dtype=np.float32)])
    bt=bt[:n]
    env=np.exp(-np.linspace(0,3.5,n)).astype(np.float32)
    bt=bt* (env[:,None] if bt.ndim==2 else env)
    bt/= (np.abs(bt).max()+1e-9)
    lvl=np.sqrt((buf[S(t_at)-S(0.05):S(t_at)]**2).mean())+1e-9
    bt=bt*lvl*gain*1.6
    a=S(t_at); buf[a:a+n]+=bt
    return buf

def synth_trill(buf, t0, t1, unit, n_taps=None, level=1.0):
    """многоударная трель [r'] из реального удара певца"""
    a,b=S(t0),S(t1); span=b-a
    if n_taps is None: n_taps=max(2,int(round(span/(0.026*SR))))
    step=span//n_taps
    u=unit.astype(np.float32)
    u=stretch(u, max(int(0.020*SR), step))
    fill=np.zeros((span,)+u.shape[1:],dtype=np.float32)
    for i in range(n_taps):
        s=i*step; e=min(s+len(u), span)
        if e<=s: break
        env=np.hanning(2*(e-s))[:e-s].astype(np.float32)
        seg=u[:e-s]*(env[:,None] if u.ndim==2 else env)
        fill[s:e]+=seg
    ctx=np.concatenate([buf[max(0,a-S(0.04)):a], buf[b:min(len(buf),b+S(0.04))]])
    r_ctx=np.sqrt((ctx**2).mean()); r_f=np.sqrt((fill**2).mean())+1e-9
    fill*= min(r_ctx/r_f,1.8)*level
    replace(buf,t0,t1,fill,fade=0.010)
    return buf

INST=[
 dict(name='T1 2:17.2 проебать', tap=(137.318,137.350), o=137.372, t_at=137.566, b=(137.972,138.100)),
 dict(name='T2 2:20.7 проебать', tap=(140.792,140.826), o=140.850, t_at=140.966, b=(141.052,141.142)),
 dict(name='T3 2:24.2 проебали', tap=(144.258,144.296), o=144.320, t_at=144.452, b=(144.590,144.674)),
 dict(name='T4 2:28.2 проебали', tap=(148.296,148.334), o=148.360, t_at=148.470, b=(148.654,148.778)),
]

for it in INST:
    t0,t1=it['tap']; n=S(t1)-S(t0)
    # 1) убрать удар трели -> ровная гласная «о» (тянем реальную гласную)
    vowel=out[S(it['o']):S(it['o'])+S(0.075)]
    fill=stretch(vowel, n)
    replace(out, t0, t1, fill, fade=0.010)
    tap_unit=out[S(t0)-S(0.004):S(t1)+S(0.006)].copy()   # сам удар (уже с вырезанной?). берём из оригинала
    tap_unit=y[S(t0)-S(0.004):S(t1)+S(0.006)].copy()
    # 2) [t'] перед «е»
    b_burst=y[S(it['b'][1])-S(0.026):S(it['b'][1])]
    synth_t_onset(out, it['t_at'], b_burst, gain=1.0)
    # 3) «б» -> многоударная трель «р»
    synth_trill(out, it['b'][0], it['b'][1], tap_unit, level=1.0)
    print(it['name'],'ok')

sf.write('work/edited2_48k.wav', out, SR)
print('written')
