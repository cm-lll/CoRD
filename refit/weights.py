"""Multiplicity preserving inference in TabPFN 2.5 when identical rows have identical features."""
import torch
import numpy as np
from tabpfn.architectures.base.transformer import LayerStack
from tabpfn.architectures.base.attention.full_attention import MultiHeadAttention
old_forward=LayerStack.forward
old_sdp=MultiHeadAttention.scaled_dot_product_attention_chunked
orig=torch.nn.functional.scaled_dot_product_attention
ctx={}
def weighted(q,k,v,*args,**kw):
    if k.shape[-2]!=ctx['w'].shape[0]:
        return old_sdp(q,k,v,*args,**kw)
    assert not args and kw.get('dropout_p',0.)==0.
    ctx['called']+=1
    bias=ctx['w']
    # Turing requires masks with an aligned stride on some kernels.
    bias=bias.view(1,1,1,-1)
    return orig(q,k,v,attn_mask=bias,**kw)
def collapsed(self,x,*args,**kwargs):
    p=kwargs['single_eval_pos']
    inds,counts,inv=ctx['data']
    pre=p-len(inv)
    assert pre==64 and x.size(0)==1
    ix=torch.as_tensor(inds+pre,device=x.device)
    chosen=x[:,ix]
    if ctx.get('check',False):
        v=x[:,pre:p]
        for j in range(0,len(inv),1024):
            ref=chosen[:,torch.as_tensor(inv[j:j+1024],device=x.device)]
            dx=(v[:,j:j+1024]-ref).abs().max().item()
            ctx['drift']=max(ctx.get('drift',0),dx)
            assert dx<2.e-5,dx
    xsmall=torch.cat((x[:,:pre],chosen,x[:,p:]),dim=1)
    pos=pre+len(inds)
    w=torch.as_tensor(np.log(np.r_[np.ones(pre),counts]),device=x.device,dtype=x.dtype)
    ctx['w']=w;ctx['called']=0
    assert x.shape[2]!=pos
    kwargs['single_eval_pos']=pos
    kwargs['save_peak_mem_factor']=None
    small=old_forward(self,xsmall,*args,**kwargs)
    assert ctx['called']>=len(self.layers)
    # Original decoder uses only rows p: . No copies of the training representations are needed.
    x[:,p:]=small[:,pos:]
    return x
def use(ids,check=False):
    m,first,inv,cnt=np.unique(ids,return_index=True,return_inverse=True,return_counts=True)
    ctx['data']=first,cnt,inv
    ctx['check']=check
    LayerStack.forward=collapsed
    MultiHeadAttention.scaled_dot_product_attention_chunked=staticmethod(weighted)
def reset():
    LayerStack.forward=old_forward
    MultiHeadAttention.scaled_dot_product_attention_chunked=staticmethod(old_sdp)
