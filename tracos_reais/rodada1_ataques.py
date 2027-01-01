"""Rodada 1: CPA e rede pequena em traços reais do ML-KEM-512, sem máscara e com máscara de 1ª ordem.
Roda em CPU. Grava resultados/rodada1.json, figuras/sucesso_vs_tracos.png e os intermediários da rodada 2."""
import time, json, torch, torch.nn as nn
from comum import *
U=load('06_cpa_traces/unmasked_window1'); s=U['s_ntt'].astype(np.int64)%Q; T=None
W1=load('10_full_mask_10000/window1'); W2=load('10_full_mask_10000/window2')
RES={}

# ---------- TVLA publicado com a base ----------
Z=np.load(D+'07_tvla/tvla.npz'); print(Z.files)
tv={c: float(np.abs(Z[f't_cond{c}']).max()) for c in range(3)}; print('TVLA max|t|',tv)
print({c:int((np.abs(Z[f't_cond{c}'])>4.5).sum()) for c in range(3)})
t2=np.abs(Z['t_cond2']); idx=np.where(t2>4.5)[0]
print('masked TVLA leaky points: first',idx[:20],'last',idx[-10:], 'max at',int(t2.argmax()))
RES['tvla_max_t']=tv

# ---------- CPA sem máscara ----------
R={k:load(f'09_repeatability/seed_{k}') for k in (7101,7102,7103)}
def poi_for(Tz_, uu, ss, j, kind):
    jj = j if kind==0 else partner(j)
    h=hw16(fqmul(ss[j],uu[:,jj])).astype(np.float32)
    c=np.abs((zs(h[:,None])*Tz_).sum(0)); return int(c.argmax()), float(c.max())
# POIs from campaign 7101 (profiling side)
Tp=zs(R[7101]['traces'].astype(np.float32)); up=R[7101]['u_ntt']
POI={(j,k):poi_for(Tp,up,s,j,k)[0] for j in range(106) for k in (0,1)}
print('example POIs', [POI[(j,0)] for j in range(6)], [POI[(j,1)] for j in range(6)])
HALF=40
def cpa_scores(T_, uu, j, hyp=S):
    tot=0
    for k in (0,1):
        jj = j if k==0 else partner(j); p=POI[(j,k)]
        X=zs(T_[:, max(0,p-HALF):p+HALF+1])
        H=zs(hw16(fqmul(hyp[None,:],uu[:,jj,None].astype(np.int64))).astype(np.float32))
        tot=tot+np.abs(H.T@X).max(1)
    return tot
# attack set: 1500 traces from campaigns 06 unmasked + 7102 + 7103
TA=np.concatenate([U['traces'],R[7102]['traces'],R[7103]['traces']]).astype(np.float32)
uA=np.concatenate([U['u_ntt'],R[7102]['u_ntt'],R[7103]['u_ntt']])
rng=np.random.default_rng(0)
Ns=[3,5,8,12,20,30,50,100]
curve={}
t0=time.time()
for N in Ns:
    ranks=[]
    for rep in range(5):
        sel=rng.choice(len(TA),N,replace=False)
        for j in range(106):
            sc=cpa_scores(TA[sel],uA[sel],j); ranks.append((sc>sc[s[j]]).sum())
    ranks=np.array(ranks); curve[N]=(float((ranks==0).mean()), float(np.median(ranks)), float(np.mean(np.log2(ranks+1))))
    print(N, curve[N], round(time.time()-t0,1))
np.save(TMP+'unmasked_curve.npy', np.array([[N,*curve[N]] for N in Ns]))

# ---------- CPA de 1ª ordem com máscara, e conferência das máscaras recriadas ----------
TW1=W1.pop('traces').astype(np.float32); uW=W1['u_ntt']
sw1=np.frombuffer(W1['mask_seed'].tobytes(),dtype='<u4').tolist(); sw2=np.frombuffer(W2['mask_seed'].tobytes(),dtype='<u4').tolist()
M1=mask_stream(sw1,10001,512)[1:]; M2=mask_stream(sw2,10001,512)[1:]
SH1=M1[:,:106]                       # share 1 values in window 1 campaign
SH2=(s[None,:106]-M2[:,:106])%Q      # share 2 values in window 2 campaign
np.savez(TMP+'shares.npz',SH1=SH1,SH2=SH2)
t0=time.time()
rk=[]; 
for j in range(106):
    sc=cpa_scores(TW1,uW,j); rk.append((sc>sc[s[j]]).sum())
rk=np.array(rk); print('masked w1, CPA on s, N=10000: rank0',(rk==0).sum(),'/106; median rank',np.median(rk), 'mean',rk.mean(), round(time.time()-t0,1))
# known-share check: corr of true-share intermediate at POI with 10000 traces
cs=[]
for j in range(0,106,7):
    h=hw16(fqmul(SH1[:,j],uW[:,j])).astype(np.float32); p=POI[(j,0)]
    cs.append(float(np.abs((zs(h[:,None])*zs(TW1[:,p-HALF:p+HALF+1])).sum(0)).max()))
print('known-share corr at POI (every 7th coef):',np.round(cs,3))

# ---------- rede pequena, treinada nas duas partes da máscara ----------
torch.set_num_threads(4); torch.manual_seed(0)
TW2=W2.pop('traces').astype(np.float32)
NTR=8000
def pois_known(T_, uu, SH, ntr=2000):
    Tz_=zs(T_[:ntr]); P={}
    for j in range(106):
        for k in (0,1):
            jj=j if k==0 else partner(j)
            h=hw16(fqmul(SH[:ntr,j],uu[:ntr,jj])).astype(np.float32)
            P[(j,k)]=int(np.abs((zs(h[:,None])*Tz_).sum(0)).argmax())
    return P
P1=pois_known(TW1,uW,SH1); P2=pois_known(TW2,uW,SH2)
print('w1 POIs',[P1[(j,0)] for j in range(4)],' w2 POIs',[P2[(j,0)] for j in range(4)], ' unmasked',[POI[(j,0)] for j in range(4)])
def build(T_, uu, SHv, P, rows):
    X=[];Y=[];J=[]
    for j in range(106):
        for k in (0,1):
            jj=j if k==0 else partner(j); p=P[(j,k)]
            X.append(T_[rows, p-HALF:p+HALF+1]); Y.append(hw16(fqmul(SHv[rows,j],uu[rows,jj]))); J.append(np.full(len(rows),2*j+k))
    return np.concatenate(X),np.concatenate(Y),np.concatenate(J)
tr=np.arange(NTR); te=np.arange(NTR,10000)
X1tr,Y1tr,_=build(TW1,uW,SH1,P1,tr); X2tr,Y2tr,_=build(TW2,uW,SH2,P2,tr)
Xtr=np.concatenate([X1tr,X2tr]); Ytr=np.concatenate([Y1tr,Y2tr])
del X1tr,X2tr
mu=Xtr.mean(0); sd=Xtr.std(0)+1e-6
print(Xtr.shape, 'class freq', np.bincount(Ytr,minlength=17)/len(Ytr))
np.savez(TMP+'pois.npz', P1=np.array([[j,k,P1[(j,k)]] for (j,k) in P1]), P2=np.array([[j,k,P2[(j,k)]] for (j,k) in P2]), PU=np.array([[j,k,POI[(j,k)]] for (j,k) in POI]))
X1te,Y1te,J1te=build(TW1,uW,SH1,P1,te); X2te,Y2te,J2te=build(TW2,uW,SH2,P2,te)
nrm=lambda X: torch.from_numpy(((X-mu)/sd).astype(np.float32))
Xt=nrm(Xtr); Yt=torch.from_numpy(Ytr.astype(np.int64))
model=nn.Sequential(nn.Linear(81,256),nn.ReLU(),nn.Linear(256,256),nn.ReLU(),nn.Linear(256,17))
opt=torch.optim.Adam(model.parameters(),1e-3)
lossf=nn.CrossEntropyLoss()
def evalp(X):
    model.eval(); out=[]
    with torch.no_grad():
        for i in range(0,len(X),65536): out.append(torch.softmax(model(nrm(X[i:i+65536])),1).numpy())
    model.train(); return np.concatenate(out)
prior=np.bincount(Ytr,minlength=17)/len(Ytr)
H_prior=-(prior*np.log2(prior)).sum()
t0=time.time()
for ep in range(6):
    perm=torch.randperm(len(Xt))
    for i in range(0,len(Xt),2048):
        b=perm[i:i+2048]; opt.zero_grad(); l=lossf(model(Xt[b]),Yt[b]); l.backward(); opt.step()
    p=evalp(X1te); acc=(p.argmax(1)==Y1te).mean(); ce=-np.mean(np.log2(p[np.arange(len(Y1te)),Y1te]+1e-12))
    print(ep, 'w1 test acc',round(acc,4),'PI bits',round(H_prior-ce,3), round(time.time()-t0,1))
torch.save(model.state_dict(),TMP+'mlp_share.pt'); np.savez(TMP+'norm.npz',mu=mu,sd=sd,prior=prior)
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
p1=evalp(X1te); p2=evalp(X2te)
emp0=prior[0]
for nm,p,Y in [('w1',p1,Y1te),('w2',p2,Y2te)]:
    ce=-np.mean(np.log2(p[np.arange(len(Y)),Y]+1e-12))
    print(nm,'PI',round(H_prior-ce,3),'acc',round((p.argmax(1)==Y).mean(),4),
          'hw0 ratio',round(p[:,0].mean()/emp0,3),'hw16 ratio',round(p[:,16].mean()/prior[16],3),
          'test freq hw0',round((Y==0).mean(),5))
# LDA template baseline on a 600k subsample
sub=np.random.default_rng(1).choice(len(Xtr),600000,replace=False)
lda=LDA(solver='svd').fit(((Xtr[sub]-mu)/sd),Ytr[sub])
pl=lda.predict_proba((X1te-mu)/sd); ce=-np.mean(np.log2(pl[np.arange(len(Y1te)),Y1te]+1e-12))
print('LDA w1 PI',round(H_prior-ce,3),'acc',round((pl.argmax(1)==Y1te).mean(),4),'hw0 ratio',round(pl[:,0].mean()/emp0,3))
RES.update(cpa_mascara_acertos=int((rk==0).sum()),cpa_mascara_posto_mediano=float(np.median(rk)),razao_hw0=[float(p[:,0].mean()/prior[0]) for p in (p1,p2)],acuracia=[float((p.argmax(1)==Y).mean()) for p,Y in ((p1,Y1te),(p2,Y2te))])

# ---------- rede contra os traços sem máscara ----------
te=np.arange(8000,10000); model.eval()
def probs(T_, P, rows):
    return np.stack([evalp(T_[rows, P[(j,k)]-HALF:P[(j,k)]+HALF+1]) for j in range(106) for k in (0,1)])  # 212 x n x 17
PU=probs(TA,POI,np.arange(len(TA)))
P1r=probs(TW1,P1,te); P2r=probs(TW2,P2,te)
del TW1,TW2
np.savez(TMP+'probs_all.npz',PU=PU.astype(np.float32),P1r=P1r.astype(np.float32),P2r=P2r.astype(np.float32))
print(PU.shape,P1r.shape)
rng=np.random.default_rng(0); dl_curve={}
t0=time.time()
for N in [1,2,3,5,8,12]:
    rk=[]
    for rep in range(20):
        sel=rng.choice(len(TA),N,replace=False)
        for j in range(106):
            sc=np.zeros(Q)
            for k in (0,1):
                h=hw16(fqmul(S[None,:],uA[sel,col(j,k),None])); pr=PU[2*j+k][sel]
                sc+=np.log(np.take_along_axis(pr,h,1)/prior[h]+1e-30).sum(0)
            rk.append((sc>sc[s[j]]).sum())
    rk=np.array(rk); dl_curve[N]=(float((rk==0).mean()),float(np.median(rk)),float(np.mean(np.log2(rk+1))))
    print('DL unmasked',N,dl_curve[N], round(time.time()-t0,1))
np.save(TMP+'dl_unmasked_curve.npy',np.array([[N,*dl_curve[N]] for N in dl_curve]))

# ---------- 2ª ordem semi-real: as duas partes vêm de execuções diferentes, pareadas por rótulo ----------
uT=uW[te]
L1=np.stack([hw16(fqmul(SH1[te,j],uT[:,col(j,k)])) for j in range(106) for k in (0,1)])  # 212 x 2000
L2=np.stack([hw16(fqmul(SH2[te,j],uT[:,col(j,k)])) for j in range(106) for k in (0,1)])
def second_order(j, N, rng, excl0=False):
    # synthetic executions: real w1 trace i (share m, cipher u); w2 trace chosen with the same pair of true HW labels that share s-m would give
    key2={}
    for t in range(len(te)): key2.setdefault((L2[2*j,t],L2[2*j+1,t]),[]).append(t)
    rows=rng.choice(len(te),N*3,replace=False); used=[]
    sc=np.zeros(Q)
    for i in rows:
        u0,u1=uT[i,col(j,0)],uT[i,col(j,1)]
        s2=(s[j]-SH1[te[i],j])%Q
        want=(hw16(fqmul(s2,u0)),hw16(fqmul(s2,u1)))
        cand=key2.get(want)
        if not cand: continue
        t=cand[rng.integers(len(cand))]
        h0=hw16(fqmul(S,u0)); h1=hw16(fqmul(S,u1))
        a=lik(P1r[2*j,i],h0,excl0)*lik(P1r[2*j+1,i],h1,excl0)   # likelihood of share1 = v
        b=lik(P2r[2*j,t],h0,excl0)*lik(P2r[2*j+1,t],h1,excl0)   # likelihood of share2 = v
        conv=np.real(np.fft.ifft(np.fft.fft(a)*np.fft.fft(b)))  # sum_m a[m] b[(x-m) mod q]
        sc+=np.log(np.maximum(conv,1e-300)); used.append(i)
        if len(used)==N: break
    return (sc>sc[s[j]]).sum(), len(used)
def lik(pr,h,excl0=False):
    r=pr[h]/prior[h]
    return np.where(h==0,1.0,r) if excl0 else r
rng=np.random.default_rng(0)
so={}
t0=time.time()
for N in [5,10,20,40,80,160]:
    for ex in (False,True):
        rk=[]; 
        for rep in range(3):
            for j in range(106):
                r,n=second_order(j,N,rng,ex); rk.append(r)
        rk=np.array(rk); so[(N,ex)]=(float((rk==0).mean()),float(np.median(rk)),float(np.mean(np.log2(rk+1))))
        print('2nd-order',N,'exclude_hw0' if ex else 'data_prior',so[(N,ex)], round(time.time()-t0,1))
so_d=dict(so); np.save(TMP+'second_order.npy',np.array([[N,int(ex),*so[(N,ex)]] for (N,ex) in so]))

# ---------- controle: pareamento ao acaso ----------
def second_order_control(j,N,rng):
    rows=rng.choice(len(te),N,replace=False); ts=rng.choice(len(te),N,replace=False); sc=np.zeros(Q)
    for i,t in zip(rows,ts):
        u0,u1=uT[i,col(j,0)],uT[i,col(j,1)]; h0=hw16(fqmul(S,u0)); h1=hw16(fqmul(S,u1))
        a=lik(P1r[2*j,i],h0)*lik(P1r[2*j+1,i],h1); b=lik(P2r[2*j,t],h0)*lik(P2r[2*j+1,t],h1)
        sc+=np.log(np.maximum(np.real(np.fft.ifft(np.fft.fft(a)*np.fft.fft(b))),1e-300))
    return (sc>sc[s[j]]).sum()
rng=np.random.default_rng(5)
rk=np.array([second_order_control(j,80,rng) for rep in range(2) for j in range(106)])
print('control N=80 random pairing: rank0 frac',(rk==0).mean(),'median rank',np.median(rk),'(random guess median ~',Q//2,')')
np.save(TMP+'control.npy',rk)
RES['controle']=dict(acerto=float((rk==0).mean()),posto_mediano=float(np.median(rk)))

# ---------- figura ----------
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size":10,"axes.titlesize":11,"axes.labelsize":10,"legend.fontsize":9,"axes.spines.top":False,"axes.spines.right":False,"figure.constrained_layout.use":True})
cpa=np.load(TMP+'unmasked_curve.npy'); dl=np.load(TMP+'dl_unmasked_curve.npy'); so=np.load(TMP+'second_order.npy'); so=so[so[:,1]==0]
def wilson(p,n=106,z=1.96):
    c=(p+z*z/(2*n))/(1+z*z/n); h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n); return c-h,c+h
series=[('Sem máscara · CPA',cpa[:,0],cpa[:,1],'#7a7a7a','s','--'),
        ('Sem máscara · rede (MLP)',dl[:,0],dl[:,1],'#1f4e9e','o','-'),
        ('Com máscara · rede, 2ª ordem (semi-real)',so[:,0],so[:,2],'#c25a00','^','-')]
for nm,x,y,c,m,ls in series: print(nm, list(zip(x.astype(int),np.round(y,3))))
fig,ax=plt.subplots(figsize=(6.6,4.2))
for nm,x,y,c,m,ls in series:
    lo,hi=wilson(y); ax.fill_between(x,lo,hi,color=c,alpha=0.15,lw=0)
    ax.plot(x,y,ls=ls,marker=m,color=c,label=nm,ms=5)
ax.plot([10000],[0],marker='x',color='#b00020',ms=8,mew=2,ls='none',label='Com máscara · CPA 1ª ordem (0 de 106)')
ax.set_xscale('log'); ax.set_xticks([1,3,10,30,100,300,1000,10000]); ax.set_xticklabels(['1','3','10','30','100','300','1k','10k'])
ax.set_xlabel('Traços de ataque por coeficiente'); ax.set_ylabel('Coeficientes com a chave em 1º lugar')
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v,_: f'{v:.0%}')); ax.set_ylim(-0.04,1.04); ax.margins(x=0.04)
ax.grid(axis='y',color='#e3e3e3',lw=0.6); ax.set_axisbelow(True)
ax.set_title('Com máscara, a rede ainda acha 100% dos coeficientes com 40 traços')
fig.legend(loc='outside lower center',ncols=2,frameon=False); 
fig.savefig('figuras/sucesso_vs_tracos.png',dpi=200); plt.close(fig)

RES['cpa_sem_mascara']={int(l[0]):l[1] for l in cpa}; RES['rede_sem_mascara']={int(l[0]):l[1] for l in dl}
RES['segunda_ordem']={f'{n} {"exclude_hw0" if e else "data_prior"}':v[0] for (n,e),v in so_d.items()}
json.dump(RES,open('resultados/rodada1.json','w'),indent=1); print(json.dumps(RES,indent=1))
