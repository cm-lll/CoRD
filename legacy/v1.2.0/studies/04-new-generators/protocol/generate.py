"""Generate graphs only. Evaluation is a separate process."""
import hashlib,json,os,sys,subprocess,math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import torch,numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from torch import nn
from torch.nn import functional as F
from research_branches.js_transfer_20261212 import train as tr
from ggan.rescal import RescalGenerator
from research_branches.pooled_contrast_20261213 import sources
from research_branches.scale_transfer_20261213.census import encode
D=Path(__file__).resolve().parents[2]/'results'/Path(__file__).resolve().parent.name
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def save(tag,t,e,r,schema,rec):
    assert len(e)==len(r) and len(t)==192
    assert (e[:,0]<e[:,1]).all() and len(set(map(tuple,e)))==len(e)
    assert np.array_equal(np.sort(t[e],axis=1),schema[r])
    dest=D/'graphs'/(tag+'.txt')
    dest.write_text(encode(t,e,r))
    rec.update(id=tag,edges=len(e),layers=len(set(r)),sha=sha(dest))
    (D/'gen'/(tag+'.json')).write_text(json.dumps(rec,indent=2))
def matrices(t,s,e,r):
    n=len(t);ch=np.unique(r);m=torch.zeros((len(ch),n,n));mask=torch.zeros_like(m)
    for i,rel in enumerate(ch):
        u,v=e[r==rel].T;m[i,u,v]=m[i,v,u]=1
        a,b=s[rel];valid=np.outer(t==a,t==b);valid=valid|valid.T
        np.fill_diagonal(valid,False); mask[i]=torch.from_numpy(valid)
    assert torch.equal(tr.adapt(m,mask),m) and mask.sum(0).max()==1
    return m,mask,ch
def gan(family,t,mask,mat,seed):
    cls={'cp':tr.NewCPTensorGenerator,'rescal':RescalGenerator}[family]
    n=len(t);g=cls(num_nodes=n,layer_size=32,rank=8,num_views=len(mat))
    critic=tr.NewLayeredMultiviewDiscriminator(num_nodes=n,slices=len(mat))
    go=torch.optim.Adam(g.parameters(),lr=.001,betas=(.5,.999))
    co=torch.optim.Adam(critic.parameters(),lr=.0001,betas=(.5,.999))
    types=[torch.as_tensor(np.flatnonzero(t==a)) for a in np.unique(t)]
    # Align noise and within-type permutation streams across CP and R.
    torch.manual_seed(seed+1000000)
    for step in range(128):
        real=[]
        for j in range(4):
            ids=torch.arange(n)
            for nodes in types:ids[nodes]=nodes[torch.randperm(len(nodes))]
            real.append(mat[:,ids][:,:,ids])
        real=torch.stack(real)
        fake=tr.adapt(g(g.sample_latent(4)),mask).detach()
        alpha=torch.rand(4,1,1,1)
        mix=(real*alpha+fake*(1-alpha)).requires_grad_(True)
        grad=torch.autograd.grad(critic(mix)[0].sum(),mix,create_graph=True)[0]
        penalty=((grad.flatten(1).norm(dim=1)-1)**2).mean()
        co.zero_grad()
        loss=critic(fake)[0].mean()-critic(real)[0].mean()+10*penalty
        loss.backward();co.step()
        go.zero_grad()
        risk=-critic(tr.adapt(g(g.sample_latent(4)),mask))[0].mean()
        risk.backward();go.step()
    assert torch.isfinite(loss) and torch.isfinite(risk)
    g.eval()
    with torch.no_grad():vals=tr.adapt(g(g.sample_latent(2)),mask)[0].numpy()
    rng=np.random.default_rng(seed+2026);take=np.zeros_like(vals,dtype=bool)
    ties=[]
    for h,valid in enumerate(mask.numpy()):
        x,y=np.where(np.triu(valid,1))
        w=vals[h,x,y];n=int(mat[h].sum().item()/2)
        idx=np.lexsort((rng.uniform(size=len(x)),-w))[:n]
        ties.append(int(np.sum(w==w[idx[-1]])))
        take[h,x[idx],y[idx]]=True
    return take,dict(generator_loss=float(risk),ties=ties,steps=128),g
class RelVAE(nn.Module):
    def __init__(self,n,k,bias):
        super().__init__()
        self.layer=nn.Parameter(torch.randn(k,n,32)*.1)
        self.skip=nn.Parameter(torch.randn(n,32)*.1)
        self.loc=nn.Linear(32,16);self.logstd=nn.Linear(32,16)
        self.diag=nn.Parameter(torch.randn(k,16)*.1)
        self.bias=nn.Parameter(bias.clone())
    def forward(self,adj):
        z=F.relu((adj@self.layer).sum(0)+self.skip)
        mu=self.loc(z);ls=self.logstd(z).clamp(-5,2)
        z=mu+torch.randn_like(mu)*ls.exp()
        logits=(self.diag[:,None,:]*z)@z.T+self.bias[:,None,None]
        kl=.5*(mu.square()+(2*ls).exp()-1-2*ls).sum()
        return logits,kl
def vae(mask,mat):
    m=mask.triu(1).bool(); bias=torch.logit((mat.sum((1,2))/mask.sum((1,2))).clamp(.00001,.99999))
    g=RelVAE(mat.size(1),len(mat),bias)
    opt=torch.optim.Adam(g.parameters(),lr=.01)
    adj=mat/mat.sum(2,keepdim=True).clamp_min(1)
    for step in range(300):
        logits,kl=g(adj)
        rec=F.binary_cross_entropy_with_logits(logits[m],mat[m],reduction='sum')
        loss=rec+kl
        opt.zero_grad();loss.backward();opt.step()
    g.eval()
    with torch.no_grad():
        logits,kl=g(adj); sample=(torch.rand_like(logits)<torch.sigmoid(logits))&m
    assert torch.isfinite(loss)
    return sample.numpy(),dict(elbo=float(-loss),kl=float(kl),steps=300),g
def bcm(mask,mat):
    probs=np.zeros_like(mask.numpy(),dtype=float);dev=[];stats=[]
    for i,(m,a) in enumerate(zip(mask.numpy(),mat.numpy())):
        u,v=np.where(np.triu(m,1));N=m.shape[0];deg=a.sum(0)
        def obj(theta):
            z=theta[u]+theta[v];q=expit(z)
            grad=np.bincount(u,q,N)+np.bincount(v,q,N)-deg
            return np.logaddexp(0,z).sum()-deg@theta+.00005*(theta@theta),grad+.0001*theta
        fit=minimize(obj,np.zeros(N),jac=True,method='L-BFGS-B',options={'maxiter':1500,'ftol':1e-13,'gtol':1e-7})
        assert np.max(np.abs(fit.jac))<1e-3
        probs[i,u,v]=expit(fit.x[u]+fit.x[v])
        dev.append(float(np.max(np.abs(probs[i].sum(0)+probs[i].sum(1)-deg))))
        stats.append(int(fit.nit))
    return probs,dict(max_expected_degree_error=max(dev),iterations=stats)
def job(args):
    family,bank,j=args
    torch.set_num_threads(1)
    ident=f'{bank}-{j}'
    t,s,e,r=sources.graph(sources.old.key(bank,j))
    orig=D.parent/'smoothing_second_20261213'/'graphs'/f'{ident}-ref_0.txt'
    assert orig.read_text()==encode(t,e,r)
    mat,mask,ch=matrices(t,s,e,r)
    if family=='bcm':p,extra=bcm(mask,mat)
    for i in range(2):
        tag=f'{bank}-{family}-{j}-{i}'
        seed=7140000+{'cp':0,'rescal':0,'vae':10000,'bcm':20000}[family]+100*sources.BANKS.index(bank)+j*2+i
        rec=dict(bank=bank,block=j,family=family,seed=seed,i=i,ref_hash=sha(orig),ref_edges=len(e))
        if (D/'gen'/(tag+'.json')).exists():
            old=json.loads((D/'gen'/(tag+'.json')).read_text());assert old['sha']==sha(D/'graphs'/(tag+'.txt')) and old['seed']==seed
            continue
        torch.manual_seed(seed)
        if family in ('cp','rescal'):take,extra,g=gan(family,t,mask,mat,seed)
        if family=='vae':take,extra,g=vae(mask,mat)
        if family=='bcm':take=np.random.default_rng(seed).random(p.shape)<p
        if family!='bcm':
            ck=D/'gen'/(tag+'.pt');torch.save(g.state_dict(),ck);rec['ckpt']=sha(ck)
        rec.update(extra)
        h,u,v=np.where(take)
        save(tag,t,np.stack([u,v],1),ch[h],s,rec)
    return family,bank,j
if __name__=='__main__':
    assert tr.subprocess.check_output(['git','-C',str(tr.SRC),'rev-parse','HEAD'],text=True).strip()=='524bcf77fcf06583984f7b15c501f6883cdb455c'
    assert not subprocess.check_output(['git','-C',str(tr.SRC),'diff','HEAD','--','ggan'])
    jobs=[(f,b,j) for f in ('bcm','vae','rescal','cp') for j in range(1,7) for b in sources.BANKS]
    with ProcessPoolExecutor(12) as pool:
        for i,x in enumerate(pool.map(job,jobs)):print(i,x,flush=True)

