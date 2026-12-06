import numpy as np, soundfile as sf, scipy.signal as ss, imageio_ffmpeg, subprocess, json

SR=48000
y,sr=sf.read('work/full48k.wav',dtype='float32')
assert sr==SR
out=y.copy()

def S(t): return int(round(t*SR))

def xfade_replace(buf, t0, t1, fill, fade=0.010):
    a,b=S(t0),S(t1); n=b-a
    fill=fill[:n]
    if len(fill)<n:
        fill=np.concatenate([fill, fill[-1:]*np.ones((n-len(fill),)+fill.shape[1:])])
    f=S(fade); w=np.ones(n)
    if n>2*f:
        w[:f]=np.linspace(0,1,f); w[-f:]=np.linspace(1,0,f)
    seg=buf[a:b]
    buf[a:b]= seg*(1-w)[:,None]+fill*w[:,None] if buf.ndim==2 else seg*(1-w)+fill*w
    return buf

def tilt(x, fc=1500, gain_db=4.0):
    """gentle high shelf boost"""
    sos=ss.butter(2,fc,'highpass',fs=SR,output='sos')
    h=ss.sosfilt(sos,x)
    g=10**(gain_db/20)-1
    return x+g*h

def attenuate(buf,t0,t1,gain):
    a,b=S(t0),S(t1)
    n=b-a
    ramp=np.ones(n)
    f=min(int(0.006*SR), n//3)
    ramp[:f]=np.linspace(1,gain,f); ramp[-f:]=np.linspace(gain,1,f); ramp[f:n-f]=gain
    buf[a:b]*=ramp[:,None] if buf.ndim==2 else ramp

def add_burst(buf, t_at, src, pre=0.012, dur=0.045, gain=0.55):
    """short [t'] burst: brief attenuation then a filtered burst from src"""
    src=src.copy()
    # high-pass to make it alveolar/palatal
    sos=ss.butter(4,[1800,5200],'bandpass',fs=SR,output='sos')
    if src.ndim==2: b=np.stack([ss.sosfiltfilt(sos,src[:,c]) for c in range(src.shape[1])],axis=1)
    else: b=ss.sosfiltfilt(sos,src)
    n=S(dur); b=b[:n]
    if len(b)<n:
        shp=(n-len(b), b.shape[1]) if b.ndim==2 else (n-len(b),)
        pad=np.zeros(shp,dtype=b.dtype); b=np.concatenate([b,pad])
    env=np.exp(-np.linspace(0,4,n))
    b=b*env[:,None] if b.ndim==2 else b*env
    peak=np.abs(b).max()+1e-9
    lvl=np.abs(buf[S(t_at):S(t_at)+n]).max()+1e-9
    b=b/peak*lvl*gain*0.5
    attenuate(buf, t_at-pre, t_at, 0.30)
    a=S(t_at); seg=buf[a:a+n]
    buf[a:a+n]=seg+b

# ---------- instances ----------
# pc = [p] closure start of "проеба*" ; tri = [r] trill ; o_src = steady vowel after trill
# burst_at = [j]/[e] onset ([t'] goes here) ; b = [b] closure+burst span
INST=[
 dict(name='T1 проебать #1', tri=(137.310,137.452), o_src=137.470, burst_at=137.566, b=(137.978,138.098)),
 dict(name='T2 проебать #2', tri=(140.772,140.868), o_src=140.880, burst_at=140.972, b=(141.058,141.140)),
 dict(name='T3 проебали  #1', tri=(144.276,144.366), o_src=144.378, burst_at=144.470, b=(144.596,144.672)),
 dict(name='T4 проебали  #2', tri=(148.288,148.340), o_src=148.346, burst_at=148.480, b=(148.660,148.776)),
]

for it in INST:
    tri0,tri1=it['tri']
    n_tr=S(tri1)-S(tri0)
    # 1) remove the trill -> copy a stretch of the following steady vowel of the same length
    # fill the gap with a time-reversed slice of the vowel that follows the trill
    src=out[S(tri1)-n_tr:S(tri1)][::-1].copy()
    xfade_replace(out,tri0,tri1,src,fade=0.012)
    # 2) keep a copy of the trill (singer's own [r]) and re-use it on the [b]
    trill=y[S(tri0):S(tri1)].copy()
    # 3) [t'] burst at the [j]/[e] onset, plus a tiny closure
    bsrc=y[S(it['b'][0]):S(it['b'][0])+int(0.030*SR)]
    add_burst(out,it['burst_at'],bsrc)
    # 4) [b] -> [r'] : palatalised trill (pitch up 9%, brightened)
    b0,b1=it['b']; n_b=S(b1)-S(b0)
    # take a slice of the singer's own trill of exactly the required length
    if len(trill)>=n_b:
        fill=trill[:n_b].copy()
    else:
        rep=int(np.ceil(n_b/len(trill)))
        fill=np.tile(trill,(rep,1))[:n_b].copy()
    fill=tilt(fill,1600,5.0)
    # loudness match to the local neighbourhood so nothing jumps out
    ctx=np.concatenate([out[S(b0)-int(0.04*SR):S(b0)], out[S(b1):S(b1)+int(0.04*SR)]])
    r_ctx=np.sqrt((ctx**2).mean()); r_f=np.sqrt((fill**2).mean())+1e-9
    fill=fill*(min(r_ctx/r_f,1.6))
    xfade_replace(out,b0,b1,fill,fade=0.010)
    print(it['name'],'done  trill',round(tri0,3),round(tri1,3),'b',b0,b1)

sf.write('work/edited48k.wav',out,SR)
ff=imageio_ffmpeg.get_ffmpeg_exe()
# make a listening mix-down wav 44.1 and also snippets
subprocess.run([ff,'-y','-loglevel','error','-i','work/edited48k.wav','-c:a','pcm_s16le','work/edited48k16.wav'],check=True)
print('written')
