import numpy as np, soundfile as sf, librosa, scipy.signal as ss, sys
SR=16000
src=sys.argv[1]; t0=float(sys.argv[2]); t1=float(sys.argv[3])
y,_=sf.read(src,dtype='float32')
if y.ndim>1: y=(y[:,0]+y[:,1])/2
seg=y[int(t0*SR):int(t1*SR)]
# предыскажение + окно 30 мс, шаг 10 мс
hop=int(0.010*SR); win=int(0.030*SR)
print('   t    | F1   F2   F3  | гласная-кандидат')
VOW={'у':(300,700),'о':(450,850),'а':(700,1200),'э':(500,1750),'е':(400,1900),'и':(300,2200),'ы':(350,1450)}
for i in range(0,len(seg)-win,hop):
    w=seg[i:i+win]*np.hanning(win)
    w=np.append(w[0], w[1:]-0.63*w[:-1])   # pre-emphasis
    try:
        a=librosa.lpc(w, order=14)
    except Exception: continue
    r=np.roots(a)
    r=r[np.imag(r)>=0]
    fr=np.angle(r)*SR/(2*np.pi)
    bw=-0.5*(SR/(2*np.pi))*np.log(np.abs(r)+1e-12)
    ok=(fr>200)&(fr<3800)&(bw<400)
    fr=np.sort(fr[ok])
    if len(fr)<2: print(f'{t0+i/SR:7.3f} |  --  --  --'); continue
    F=fr[:3]
    e=np.sqrt((seg[i:i+win]**2).mean())
    lvl=20*np.log10(e+1e-9)
    lab=''
    if lvl>-32:
        best=min(VOW.items(), key=lambda kv: abs(np.log((F[0]+1)/(kv[1][0]+1)))+abs(np.log((F[1]+1)/(kv[1][1]+1))))
        lab=best[0]
    print(f'{t0+i/SR:7.3f} |{F[0]:5.0f}{F[1]:5.0f}'+(f'{F[2]:5.0f}' if len(F)>2 else '   --')+f'  | {lab:2s} {lvl:5.1f} dB')
