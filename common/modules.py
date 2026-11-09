import torch
from torch import nn
from dataclasses import dataclass
import torch.nn.functional as F
@dataclass
class ModelOutput:
    logits: torch.Tensor
    aux: dict
def mean_pool(h,a): return (h*a.unsqueeze(-1)).sum(1)/a.sum(1,keepdim=True).clamp_min(1)
class GradientReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x): return x.view_as(x)
    @staticmethod
    def backward(ctx,g): return -g
def grl(x): return GradientReverse.apply(x)
def mlp(a,b,c): return nn.Sequential(nn.Linear(a,b),nn.ReLU(),nn.Linear(b,c))
class TextCNN(nn.Module):
    def __init__(self,h,channels=64,kernels=(1,2,3,5,10),relu=True):
        super().__init__(); self.kernels=kernels; self.relu=relu; self.convs=nn.ModuleList(nn.Conv1d(h,channels,k) for k in kernels); self.output_dim=channels*len(kernels)
    def forward(self,h,a):
        assert (a[:,1:]<=a[:,:-1]).all(),'right-padding required'
        length=a.sum(1); x=(h*a.unsqueeze(-1)).transpose(1,2)
        if x.shape[-1]<max(self.kernels): x=F.pad(x,(0,max(self.kernels)-x.shape[-1]))
        out=[]
        for k,conv in zip(self.kernels,self.convs):
            v=conv(x); v=F.relu(v) if self.relu else v
            valid=torch.arange(v.shape[-1],device=h.device)[None,:]<(length-k+1).clamp_min(1)[:,None]
            out.append(v.masked_fill(~valid[:,None,:],float('-inf')).amax(-1))
        return torch.cat(out,1)
class HeadBase(nn.Module):
    def forward(self,input_ids,attention_mask,return_aux=False):
        # Encoder is attached by the public text model; heads expose cached-H entry.
        raise RuntimeError('Use TextModel for token IDs; forward_from_hidden for cached H')
class TextModel(nn.Module):
    def __init__(self,head,encoder_path,trainable=False):
        super().__init__()
        from transformers import AutoModel,AutoTokenizer
        self.encoder=AutoModel.from_pretrained(encoder_path,local_files_only=True,attn_implementation='eager'); self.tokenizer=AutoTokenizer.from_pretrained(encoder_path,local_files_only=True); self.tokenizer.padding_side='right'; self.head=head; self.trainable=trainable; self.encoder.requires_grad_(trainable); self.encoder.eval()
    def train(self,mode=True):
        super().train(mode)
        if not self.trainable:self.encoder.eval()
        return self
    def forward(self,input_ids,attention_mask,return_aux=False):
        with torch.set_grad_enabled(self.trainable and self.training): h=self.encoder(input_ids=input_ids,attention_mask=attention_mask).last_hidden_state
        return self.head.forward_from_hidden(h*attention_mask.unsqueeze(-1),attention_mask,return_aux=return_aux)
    @torch.no_grad()
    def predict_texts(self,texts):
        self.eval(); t=self.tokenizer(texts,padding=True,truncation=True,max_length=128,return_tensors='pt'); d=next(self.parameters()).device
        return self(t['input_ids'].to(d),t['attention_mask'].to(d)).logits.sigmoid().cpu().tolist()
def distribution(logits):
    p=logits.float().sigmoid(); return torch.stack((1-p,p),-1)
def js(p,q):
    p=p.float().clamp_min(1e-8); q=q.float().clamp_min(1e-8); p=p/p.sum(-1,keepdim=True); q=q/q.sum(-1,keepdim=True); b=(p+q)/2
    return .5*((p*(p.log()-b.log())).sum(-1)+(q*(q.log()-b.log())).sum(-1))
def entropy(p): return -(p.float()*p.float().clamp_min(1e-8).log()).sum(-1)
