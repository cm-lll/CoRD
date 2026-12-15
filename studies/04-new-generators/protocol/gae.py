"""Separate deterministic control after seeing small posterior KL. Do not modify primary models."""
from generate import *
def ae(mask,mat):
    m=mask.triu(1).bool()
    bias=torch.logit((mat.sum((1,2))/mask.sum((1,2))).clamp(.00001,.99999))
    g=RelVAE(mat.size(1),len(mat),bias)
    opt=torch.optim.Adam(g.parameters(),lr=.01)
    adj=mat/mat.sum(2,keepdim=True).clamp_min(1)
    def fwd():
        z=g.loc(F.relu((adj@g.layer).sum(0)+g.skip))
        logit=(g.diag[:,None,:]*z)@z.T+g.bias[:,None,None]
        return logit,z
    for step in range(300):
        l,z=fwd()
        loss=F.binary_cross_entropy_with_logits(l[m],mat[m],reduction='sum')+.01*z.square().sum()
        opt.zero_grad();loss.backward();opt.step()
    g.eval()
    with torch.no_grad():
        l,z=fwd();a=mat[m];x=l[m];pr=torch.sigmoid(l)
        baseline=F.binary_cross_entropy_with_logits(bias[:,None,None].expand_as(l)[m],a)
        train=F.binary_cross_entropy_with_logits(x,a)
        sample=(torch.rand_like(l)<pr)&m
    assert torch.isfinite(loss)
    return sample.numpy(),dict(reconstruction_nll=float(train),density_nll=float(baseline),expected_edges=float(pr[m].sum()),steps=300),g
def extra(args):
    family,bank,j=args
    torch.set_num_threads(1)
    ident=f'{bank}-{j}'
    t,s,e,r=sources.graph(sources.old.key(bank,j))
    orig=D.parent/'smoothing_second_20261213'/'graphs'/f'{ident}-ref_0.txt'
    assert orig.read_text()==encode(t,e,r)
    mat,mask,ch=matrices(t,s,e,r)
    assert family=='gae'
    for i in range(2):
        tag=f'{bank}-{family}-{j}-{i}'
        seed=7140000+10000+100*sources.BANKS.index(bank)+j*2+i
        rec=dict(bank=bank,block=j,family=family,seed=seed,i=i,ref_hash=sha(orig),ref_edges=len(e))
        if (D/'gen'/(tag+'.json')).exists():
            old=json.loads((D/'gen'/(tag+'.json')).read_text());assert old['sha']==sha(D/'graphs'/(tag+'.txt')) and old['seed']==seed
            continue
        torch.manual_seed(seed)
        take,extra,g=ae(mask,mat)
        ck=D/'gen'/(tag+'.pt');torch.save(g.state_dict(),ck);rec['ckpt']=sha(ck)
        rec.update(extra)
        h,u,v=np.where(take)
        save(tag,t,np.stack([u,v],1),ch[h],s,rec)
    return family,bank,j

if __name__=='__main__':
    with ProcessPoolExecutor(8) as pool:
        for i,x in enumerate(pool.map(extra,[('gae',b,j) for j in range(1,7) for b in sources.BANKS])):print(i,x,flush=True)
    from measure import setup,mainjob,export,banks
    with ProcessPoolExecutor(12,initializer=setup) as pool:
        for i,x in enumerate(pool.map(mainjob,[(b,'gae',j,i) for b in banks for j in range(1,7) for i in range(2)])):print(i,x,flush=True)
    for b in banks:export(b,'gae')

