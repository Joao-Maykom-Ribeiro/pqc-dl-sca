"""Funções comuns: leitura dos traços, aritmética do ML-KEM e recriação das máscaras.

Dados: Zenodo 10.5281/zenodo.25553043 (Lopez Matos, CC BY 4.0). Baixe o zip, extraia e aponte a
variável de ambiente MLKEM_DADOS para a pasta `data/` de dentro dele."""
import os
import numpy as np
D=os.environ.get("MLKEM_DADOS","mlkem512-stm32f303-cpa-dataset/data").rstrip("/")+"/"
TMP="intermediarios/"; os.makedirs(TMP,exist_ok=True); os.makedirs("resultados",exist_ok=True); os.makedirs("figuras",exist_ok=True)
Q=3329; QINV=-3327; HALF=40; S=np.arange(Q,dtype=np.int64)
def mont(a):
    t=((a*QINV)&0xFFFF).astype(np.int64); t=np.where(t>=32768,t-65536,t); return ((a - t*Q)>>16)
def fqmul(a,b): return mont(np.asarray(a,np.int64)*np.asarray(b,np.int64))
POP=np.array([bin(i).count('1') for i in range(65536)],np.int64)
def hw16(x): return POP[np.asarray(x,np.int64)&0xFFFF]
def load(p):
    z=np.load(D+p+'/traces.npz', allow_pickle=False); return {k:z[k] for k in z.files}
def partner(j): return j+1 if j%2==0 else j-1
def col(j,k): return j if k==0 else partner(j)
def zs(x,axis=0):
    x=x-x.mean(axis,keepdims=True); return x/ (np.sqrt((x*x).sum(axis,keepdims=True))+1e-12)
def mask_stream(seed_words, nblocks, n=512):
    """Recria as máscaras da semente gravada com os traços (xoshiro128**, com rejeição de valores >= q)."""
    M=0xFFFFFFFF; st=list(seed_words); out=np.empty((nblocks,n),np.int64)
    if (st[0]|st[1]|st[2]|st[3])==0: st[0]=1
    for b in range(nblocks):
        k=0
        while k<n:
            r=((((st[1]*5)&M)<<7 | ((st[1]*5)&M)>>25)&M)*9&M
            t=(st[1]<<9)&M
            st[2]^=st[0]; st[3]^=st[1]; st[1]^=st[2]; st[0]^=st[3]; st[2]^=t; st[3]=((st[3]<<11)|(st[3]>>21))&M
            a,b2=r&0xFFF,(r>>16)&0xFFF
            if a<Q: out[b,k]=a; k+=1
            elif b2<Q: out[b,k]=b2; k+=1
    return out
