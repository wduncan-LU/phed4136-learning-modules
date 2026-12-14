import ezc3d, numpy as np, pandas as pd, sys, itertools
from scipy.signal import butter, sosfiltfilt
f=sys.argv[1]
c=ezc3d.c3d(f); L=[l.strip() for l in c['parameters']['ANALOG']['LABELS']['value']]; A=c['data']['analogs'][0]
fpp=c['parameters']['FORCE_PLATFORM']; CAL=np.array(fpp['CAL_MATRIX']['value']); COR=np.array(fpp['CORNERS']['value'])
fs=1200; t=np.arange(A.shape[1])/fs
pl=[l.strip() for l in c['parameters']['POINT']['LABELS']['value']]; P=c['data']['points'][:3]/1000; pt=np.arange(P.shape[2])/120
sos=butter(2,20,fs=fs,output='sos')
for k,side in ((0,'L'),(1,'R')):
    p=str(k+1)
    V=np.array([A[L.index(f'{q}{p}{a}')] for q in 'FM' for a in 'XYZ'])
    centre=COR[:,:,k].mean(axis=1)/1000
    W=CAL[:,:,k]@V; W[3:]/=1000
    n=360; e=int(pd.Series(W[2]).rolling(n).std().idxmin()); m=slice(e-n+1,e+1)
    W=np.array([sosfiltfilt(sos,w-w[m].mean()) for w in W])
    Fx,Fy,Fz,Mx,My,Mz=W
    fz=np.abs(Fz); on=fz>200
    idx=np.flatnonzero(np.diff(on.astype(int))==1)[2:9]+1
    res=[]
    for h in (0.0,0.1746,-0.1746):
      for sx in (1,-1):
        for sy in (1,-1):
            px=(-My - h*Fx)/np.where(on,Fz,1); py=(Mx - h*Fy)/np.where(on,Fz,1)
            d=[];tr=[]
            for i0 in idx:
                i1=i0+np.argmax(~on[i0:]); tt=t[i0:i1]; q=slice(int(.1*len(tt)),int(.9*len(tt)))
                cal=np.array([np.interp(tt,pt,P[a,pl.index(side+'CAL')]) for a in range(2)]); toe=np.array([np.interp(tt,pt,P[a,pl.index(side+'5TH')]) for a in range(2)])
                mid=(cal+toe)/2
                cop=np.array([centre[0]+sx*px[i0:i1], centre[1]+sy*py[i0:i1]])
                d.append(np.median(np.hypot(*(cop[:,q]-mid[:,q]))))
                rel=cop-cal; tr.append(-(rel[1,q][-1]-rel[1,q][0]))
            res.append((np.median(d),h,sx,sy,np.median(tr)))
    res.sort()
    for r in res[:3]: print(f'FP{p}({side}) dist-to-midfoot {r[0]:.3f} m  h={r[1]} labX=centre{"+" if r[2]>0 else "-"}px labY=centre{"+" if r[3]>0 else "-"}py  fwd travel rel heel (10-90%) {r[4]:+.3f}')
    print('  Fz sign during stance:', np.sign(np.median(Fz[on])), ' Fz peak', round(float(fz.max())))
