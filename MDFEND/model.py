from common.modules import *
class Model(HeadBase):
    def __init__(self,h=768,num_domains=9,**kwargs):
        super().__init__(); self.attention=nn.Linear(h,1); self.domain_embedder=nn.Embedding(num_domains,h); self.router=mlp(h*2,384,5); self.experts=nn.ModuleList(TextCNN(h,relu=False) for _ in range(5)); self.classifier=nn.Sequential(nn.Linear(320,384),nn.BatchNorm1d(384),nn.ReLU(),nn.Dropout(.2),nn.Linear(384,1))
    def forward_from_hidden(self,h,a,return_aux=False,domain=None,**kwargs):
        if domain is None: raise ValueError('MDFEND requires known domain; forbidden in dg_main')
        weights=self.attention(h).squeeze(-1).masked_fill(~a.bool(),float('-inf')).softmax(-1); pooled=(h*weights.unsqueeze(-1)).sum(1); g=self.router(torch.cat((self.domain_embedder(domain),pooled),-1)).softmax(-1); e=torch.stack([m(h,a) for m in self.experts],1); z=(g.unsqueeze(-1)*e).sum(1)
        return ModelOutput(self.classifier(z).squeeze(-1),dict(g=g,e=e,z=z))
