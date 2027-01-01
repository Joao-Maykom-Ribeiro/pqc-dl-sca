"""Rodada 2: o viés na classe rara HW=0 derruba o ataque em traços reais? Rode antes rodada1_ataques.py.
Roda em CPU e usa uns 6 GB de memória. Grava resultados/*.json e figuras/vies_hw0_tracos_reais.png."""
import time, json, gc, torch, torch.nn as nn
from comum import *
torch.set_num_threads(4)
sh=np.load(TMP+'shares.npz'); SH1,SH2=sh['SH1'],sh['SH2']
pz=np.load(TMP+'pois.npz'); P1={(j,k):p for j,k,p in pz['P1']}; P2={(j,k):p for j,k,p in pz['P2']}; POI={(j,k):p for j,k,p in pz['PU']}
def windows(T, P):  # -> (ntr, 212, 81) float32
    return np.stack([T[:, P[(j,k)]-HALF:P[(j,k)]+HALF+1] for j in range(106) for k in (0,1)],1).astype(np.float32)
U=load('06_cpa_traces/unmasked_window1'); s=U['s_ntt'].astype(np.int64)%Q
R={k:load(f'09_repeatability/seed_{k}') for k in (7102,7103)}
TA=np.concatenate([U['traces'],R[7102]['traces'],R[7103]['traces']]); uA=np.concatenate([U['u_ntt'],R[7102]['u_ntt'],R[7103]['u_ntt']])
XU=windows(TA,POI); del TA,R
W=load('10_full_mask_10000/window1'); uW=W['u_ntt']; X1=windows(W['traces'],P1); del W; gc.collect()
W=load('10_full_mask_10000/window2'); X2=windows(W['traces'],P2); del W; gc.collect()
Y1=np.stack([hw16(fqmul(SH1[:,j],uW[:,col(j,k)])) for j in range(106) for k in (0,1)],1)
Y2=np.stack([hw16(fqmul(SH2[:,j],uW[:,col(j,k)])) for j in range(106) for k in (0,1)],1)
sig=float(np.median(X1[:2000].std(0)))
print(XU.shape,X1.shape,Y1.shape,'median window std (ADC codes)',round(sig,2), 'P(s=0) in key first 106:',(s[:106]==0).sum())
t0=time.time()
HWT=np.empty((212,1500,Q),np.int8)
for j in range(106):
    for k in (0,1):
        HWT[2*j+k]=hw16(fqmul(S[None,:],uA[:,col(j,k),None])).astype(np.int8)
print('HW tables', HWT.nbytes/1e9,'GB', round(time.time()-t0,1))
prior=np.bincount(np.concatenate([Y1[:8000].ravel(),Y2[:8000].ravel()]),minlength=17)/ (2*8000*212)
H_prior=-(prior*np.log2(prior)).sum()
te=np.arange(8000,10000)
def mk_model(): return nn.Sequential(nn.Linear(81,256),nn.ReLU(),nn.Linear(256,256),nn.ReLU(),nn.Linear(256,17))
def run(ntr, noise_k, seed, steps=3000, bs=1024):
    g=np.random.default_rng(seed); torch.manual_seed(seed)
    rows=g.choice(8000,ntr,replace=False)
    Xtr=np.concatenate([X1[rows].reshape(-1,81),X2[rows].reshape(-1,81)])
    Ytr=np.concatenate([Y1[rows].ravel(),Y2[rows].ravel()])
    if noise_k>0: Xtr=Xtr+g.normal(0,noise_k*sig,Xtr.shape).astype(np.float32)
    mu=Xtr.mean(0); sd=Xtr.std(0)+1e-6
    Xt=torch.from_numpy((Xtr-mu)/sd); Yt=torch.from_numpy(Ytr.astype(np.int64)); del Xtr
    m=mk_model(); opt=torch.optim.Adam(m.parameters(),1e-3); lf=nn.CrossEntropyLoss()
    for st in range(steps):
        b=torch.randint(0,len(Xt),(bs,)); opt.zero_grad(); lf(m(Xt[b]),Yt[b]).backward(); opt.step()
    m.eval()
    gt=np.random.default_rng(10_000+seed)  # fixed test noise per seed
    def P(X):
        X=X.reshape(-1,81)
        if noise_k>0: X=X+gt.normal(0,noise_k*sig,X.shape).astype(np.float32)
        out=[]
        with torch.no_grad():
            for i in range(0,len(X),65536): out.append(torch.softmax(m(torch.from_numpy((X[i:i+65536]-mu)/sd)),1).numpy())
        return np.concatenate(out)
    pt=P(X1[te]); yt=Y1[te].ravel()
    ce=-np.mean(np.log2(pt[np.arange(len(yt)),yt]+1e-12)); pi=H_prior-ce
    ratio0=pt[:,0].mean()/prior[0]
    pu=P(XU).reshape(1500,212,17)
    marg=pu.reshape(-1,17).mean(0)
    res={'ntr':ntr,'noise':noise_k,'seed':seed,'pi':float(pi),'hw0_ratio':float(ratio0),'acc':float((pt.argmax(1)==yt).mean())}
    ga=np.random.default_rng(20_000+seed)
    for N in (4,16,64):
        sr={'data_prior':0,'exclude_hw0':0,'model_marginal':0}; hij={'data_prior':0,'exclude_hw0':0,'model_marginal':0}; tot=0
        for rep in range(4):
            sel=ga.choice(1500,N,replace=False)
            for j in range(106):
                sc={v:np.zeros(Q) for v in sr}
                for k in (0,1):
                    c=2*j+k; h=HWT[c,sel].astype(np.int64); p=np.take_along_axis(pu[sel,c],h,1)+1e-30
                    lp=np.log(p)
                    sc['data_prior']+=(lp-np.log(prior[h])).sum(0)
                    sc['exclude_hw0']+=np.where(h==0,0.0,lp-np.log(prior[h])).sum(0)
                    sc['model_marginal']+=(lp-np.log(marg[h])).sum(0)
                for v in sr:
                    sr[v]+= int((sc[v]>sc[v][s[j]]).sum()==0); hij[v]+=int(sc[v].argmax()==0)
                tot+=1
        for v in sr: res[f'sr{N}_{v}']=sr[v]/tot; res[f'hij{N}_{v}']=hij[v]/tot
    return res

# ---------- 1. redes enfraquecidas: menos traços e mais ruído ----------
out=[]; t0=time.time()
for ntr in (50,250,2000):
    for nk in (0,1,2,4):
        for seed in (0,1,2):
            r=run(ntr,nk,seed); out.append(r)
            json.dump(out,open('resultados/redes_enfraquecidas.json','w'))
            print(ntr,nk,seed,'PI',round(r['pi'],3),'ratio',round(r['hw0_ratio'],2),'SR16 dp/ex/mm',round(r['sr16_data_prior'],2),round(r['sr16_exclude_hw0'],2),round(r['sr16_model_marginal'],2),'hij16 dp',round(r['hij16_data_prior'],3), round(time.time()-t0))

# ---------- 2. viés injetado de propósito ----------
sw=json.load(open('resultados/redes_enfraquecidas.json'))
print('exclude_hw0 hijack at N=16, ntr=50 noise 2/4:',[ (r['noise'],r['seed'],round(r['hij16_exclude_hw0'],2)) for r in sw if r['ntr']==50 and r['noise']>=2])
def train_pu(ntr,noise_k,seed,steps=3000,bs=1024):
    g=np.random.default_rng(seed); torch.manual_seed(seed); rows=g.choice(8000,ntr,replace=False)
    Xtr=np.concatenate([X1[rows].reshape(-1,81),X2[rows].reshape(-1,81)]); Ytr=np.concatenate([Y1[rows].ravel(),Y2[rows].ravel()])
    if noise_k>0: Xtr=Xtr+g.normal(0,noise_k*sig,Xtr.shape).astype(np.float32)
    mu=Xtr.mean(0); sd=Xtr.std(0)+1e-6; Xt=torch.from_numpy((Xtr-mu)/sd); Yt=torch.from_numpy(Ytr.astype(np.int64)); del Xtr
    m=mk_model(); opt=torch.optim.Adam(m.parameters(),1e-3); lf=nn.CrossEntropyLoss()
    for st in range(steps):
        b=torch.randint(0,len(Xt),(bs,)); opt.zero_grad(); lf(m(Xt[b]),Yt[b]).backward(); opt.step()
    m.eval(); gt=np.random.default_rng(10_000+seed); X=XU.reshape(-1,81)
    if noise_k>0: X=X+gt.normal(0,noise_k*sig,X.shape).astype(np.float32)
    with torch.no_grad(): pu=torch.softmax(m(torch.from_numpy((X-mu)/sd)),1).numpy()
    return pu.reshape(1500,212,17)
pu=train_pu(2000,2,0)
def attack(pu, N, reps, gseed, inject=1.0, variants=('data_prior','exclude_hw0','model_marginal')):
    p=pu.copy(); p[...,0]*=inject; p/=p.sum(-1,keepdims=True)
    marg=p.reshape(-1,17).mean(0); ga=np.random.default_rng(gseed)
    sr={v:0 for v in variants}; hij={v:0 for v in variants}; fails={v:[] for v in variants}; tot=0
    for rep in range(reps):
        sel=ga.choice(1500,N,replace=False)
        for j in range(106):
            sc={v:np.zeros(Q) for v in variants}
            for k in (0,1):
                c=2*j+k; h=HWT[c,sel].astype(np.int64); lp=np.log(np.take_along_axis(p[sel,c],h,1)+1e-30)
                if 'data_prior' in sc: sc['data_prior']+=(lp-np.log(prior[h])).sum(0)
                if 'exclude_hw0' in sc: sc['exclude_hw0']+=np.where(h==0,0.0,lp-np.log(prior[h])).sum(0)
                if 'model_marginal' in sc: sc['model_marginal']+=(lp-np.log(marg[h])).sum(0)
            for v in variants:
                ok=(sc[v]>sc[v][s[j]]).sum()==0; sr[v]+=ok; hij[v]+=int(sc[v].argmax()==0)
                if not ok: fails[v].append((j,int(sc[v].argmax())))
            tot+=1
    return {v:(sr[v]/tot,hij[v]/tot) for v in variants}, fails
r,f=attack(pu,16,3,1)
print('base model ratio', round(pu[...,0].mean()/prior[0],2), r)
print('failing coefs data_prior (coef, winner):', sorted(set(f['data_prior']))[:10], ' true s of them:', [int(s[j]) for j,_ in sorted(set(f['data_prior']))[:4]])
inj=[]
base=pu[...,0].mean()/prior[0]
for f_ in (0.25,0.5,1,2,4,8,16,32,64):
    p=pu.copy(); p[...,0]*=f_; p/=p.sum(-1,keepdims=True); eff=p[...,0].mean()/prior[0]
    for N in (4,16):
        r,_=attack(pu,N,3,7,inject=f_)
        inj.append({'inject':f_,'ratio_attackset':float(eff),'N':N,**{f'sr_{v}':float(a) for v,(a,b) in r.items()},**{f'hij_{v}':float(b) for v,(a,b) in r.items()}})
        print(f_, 'ratio',round(eff,2),'N',N, {v:(round(a,2),round(b,2)) for v,(a,b) in r.items()})
json.dump(inj,open('resultados/vies_injetado_sinal_natural.json','w'))
inj2=[]
for nk in (8,16):
    pun=train_pu(2000,nk,0)
    base=pun[...,0].mean()/prior[0]
    for f_ in (1,2,4,8):
        p=pun.copy(); p[...,0]*=f_; p/=p.sum(-1,keepdims=True); eff=p[...,0].mean()/prior[0]
        for N in (64,256):
            r,_=attack(pun,N,2,11,inject=f_)
            inj2.append({'noise':nk,'inject':f_,'ratio_attackset':float(eff),'N':N,**{f'sr_{v}':float(a) for v,(a,b) in r.items()},**{f'hij_{v}':float(b) for v,(a,b) in r.items()}})
            print('noise',nk,'inject',f_,'ratio',round(eff,2),'N',N,{v:(round(a,2),round(b,2)) for v,(a,b) in r.items()})
json.dump(inj2,open('resultados/vies_injetado_ruido8_16.json','w'))
inj3=[]; t0=time.time()
for seed in (0,1,2):
    pun=train_pu(2000,16,seed)
    for f_ in (1,1.5,2,3,4,6,8):
        p=pun.copy(); p[...,0]*=f_; p/=p.sum(-1,keepdims=True); eff=float(p[...,0].mean()/prior[0])
        r,_=attack(pun,256,2,100+seed,inject=f_)
        inj3.append({'seed':seed,'inject':f_,'ratio_attackset':eff,**{f'sr_{v}':float(a) for v,(a,b) in r.items()},**{f'hij_{v}':float(b) for v,(a,b) in r.items()}})
        print(seed,f_,round(eff,2),{v:(round(a,2),round(b,2)) for v,(a,b) in r.items()}, round(time.time()-t0))
json.dump(inj3,open('resultados/vies_injetado_ruido16.json','w'))

# ---------- figura ----------
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size":10,"axes.titlesize":11,"axes.labelsize":10,"legend.fontsize":9,"axes.spines.top":False,"axes.spines.right":False,"figure.constrained_layout.use":True})
d=json.load(open('resultados/vies_injetado_ruido16.json'))
sty={'data_prior':('#c25a00','o','-','Sem correção (data_prior)'),'model_marginal':('#1f4e9e','s','--','Prior do modelo (model_marginal)'),'exclude_hw0':('#5a5a5a','^',':','Excluir HW=0 (exclude_hw0)')}
from matplotlib.ticker import NullFormatter
fig,ax=plt.subplots(figsize=(6.6,4.2))
for v,(c,m,ls,lab) in sty.items():
    for sd_ in (0,1,2):
        rr=[x for x in d if x['seed']==sd_]; xs=[x['ratio_attackset'] for x in rr]; ys=[x[f'sr_{v}'] for x in rr]
        ax.plot(xs,ys,ls=ls,marker=m,color=c,ms=4.5,lw=1.2,alpha=0.9,label=lab if sd_==0 else None)
ax.axvspan(0.95,1.25,color='#2a9d8f',alpha=0.12,lw=0)
ax.text(1.09,0.30,'faixa segura\ndo artigo\n(0,95–1,25×)',ha='center',fontsize=9,color='#1d6b61')
ax.set_xscale('log'); ax.set_xticks([0.5,1,2,4,8]); ax.set_xticklabels(['0,5×','1×','2×','4×','8×']); ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_xlabel('Viés em HW=0: P_modelo(0) / P_real(0), nos traços de ataque')
ax.set_ylabel('Coeficientes com a chave em 1º lugar')
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v,_: f'{v:.0%}')); ax.set_ylim(-0.04,1.04); ax.margins(x=0.04)
ax.grid(axis='y',color='#e3e3e3',lw=0.6); ax.set_axisbelow(True)
ax.set_title('Em traços reais com ruído forte, viés de 2× ou mais derruba o ataque')
fig.legend(loc='outside lower center',ncols=2,frameon=False); 
fig.savefig('figuras/vies_hw0_tracos_reais.png',dpi=200); plt.close(fig)
