from common.modules import *
import numpy as np
def feature_mlp(n): return nn.Sequential(nn.Linear(n,256),nn.BatchNorm1d(256),nn.ReLU(),nn.Dropout(.2),nn.Linear(256,320),nn.BatchNorm1d(320),nn.ReLU(),nn.Dropout(.2))
class Model(HeadBase):
    def __init__(self,h=768,num_domains=3,**kwargs):
        super().__init__(); self.num_domains=num_domains; self.memory_num=10; self.attention=nn.Linear(h,1); self.content_experts=nn.ModuleList(TextCNN(h,relu=False) for _ in range(7)); self.emotion_experts=nn.ModuleList(feature_mlp(190) for _ in range(7)); self.style_experts=nn.ModuleList(feature_mlp(32) for _ in range(2)); self.weight=nn.Parameter(torch.empty(1,50,16).uniform_(-1/(50**.5),1/(50**.5))); self.topic_fc=nn.Linear(h+222,h+222,bias=False); self.domain_fc=nn.Linear(h+222,h+222,bias=False); self.domain_embedder=nn.Embedding(num_domains,h); self.router=mlp(2*h,384,50); self.classifier=nn.Sequential(nn.Linear(320,384),nn.BatchNorm1d(384),nn.ReLU(),nn.Dropout(.2),nn.Linear(384,1)); self.register_buffer('memory',torch.zeros(num_domains,10,h+222))
    def memory_features(self,h,a,auxiliary):
        s=self.attention(h).squeeze(-1).masked_fill(~a.bool(),float('-inf')).softmax(-1); text=(h*s.unsqueeze(-1)).sum(1); return F.normalize(torch.cat((text,auxiliary),-1),dim=-1,eps=1e-8)
    def forward_from_hidden(self,h,a,return_aux=False,domain=None,auxiliary=None,**kwargs):
        if domain is None or auxiliary is None:raise ValueError('M3FEND requires actual 190+32 auxiliary features and known domains')
        f=self.memory_features(h,a,auxiliary); topic=torch.einsum('bf,dmf->bdm',self.topic_fc(f),self.memory).mul(32).softmax(-1); sep=torch.einsum('bdm,dmf->bdf',topic,self.memory); att=torch.einsum('bdf,bf->bd',sep,self.domain_fc(f)).mul(32).softmax(-1); general=att@self.domain_embedder.weight; gates=self.router(torch.cat((self.domain_embedder(domain),general),-1)).softmax(-1)
        e=torch.stack([m(h,a) for m in self.content_experts]+[m(auxiliary[:,:190]) for m in self.emotion_experts]+[m(auxiliary[:,190:]) for m in self.style_experts],1); fused=torch.expm1(self.weight@torch.log1p(e.abs()+1e-7)); z=(gates.unsqueeze(-1)*fused).sum(1)
        return ModelOutput(self.classifier(z).squeeze(-1),{'memory_feature':f,'z':z})
    @torch.no_grad()
    def update_memory(self,features,domains):
        if not self.training:return
        for d in domains.unique():
            f=features[domains==d]; att=(self.topic_fc(f)@self.memory[d].T*32).softmax(-1); self.memory[d].mul_(1-.05*att.mean(0).unsqueeze(-1)).add_(.05*torch.einsum('bm,bf->mf',att,f)/len(f))
    @torch.no_grad()
    def initialize_memory(self,data,device):
        from sklearn.cluster import KMeans
        self.eval(); feats=[]; domains=[]
        for i in range(0,len(data.records),16):
            ix=list(range(i,min(i+16,len(data.records)))); h,a,_,d=data.batch(ix,device); feats.append(self.memory_features(h,a,data.auxiliary_batch(ix,device)).cpu()); domains.append(d.cpu())
        f=torch.cat(feats); d=torch.cat(domains)
        for domain in range(self.num_domains):
            x=f[d==domain].numpy(); assert len(x)>=10; centers=KMeans(n_clusters=10,random_state=2021,n_init=10).fit(x).cluster_centers_; self.memory[domain].copy_(torch.tensor(centers,device=device))
