from common.modules import *
class Expert(nn.Module):
    def __init__(self,h):super().__init__(); self.net=nn.Sequential(nn.Linear(h,256),nn.ReLU(),nn.Dropout(.2),nn.Linear(256,128),nn.ReLU(),nn.Linear(128,1))
    def forward(self,x):return self.net(x).squeeze(-1)
class Model(HeadBase):
    def __init__(self,h=768,num_domains=8,**kwargs):
        super().__init__(); self.experts=nn.ModuleList(Expert(h) for _ in range(num_domains)); self.pre_gate=nn.Sequential(nn.Linear(h,1024),nn.ReLU(),nn.Linear(1024,1024),nn.ReLU(),nn.Linear(1024,64),nn.ReLU()); self.domain_detector=nn.Linear(64,num_domains); self.gate=nn.Linear(64,num_domains); self.lineage=[]
    def train(self,mode=True):
        super().train(mode)
        for e in self.experts:
            if not any(p.requires_grad for p in e.parameters()): e.eval()
        return self
    def forward_from_hidden(self,h,a,return_aux=False,**kwargs):
        x=mean_pool(h,a); representation=self.pre_gate(x); d=self.domain_detector(representation); gates=self.gate(representation).softmax(-1); predictions=torch.stack([e(x).sigmoid() for e in self.experts],1); p=(gates*predictions).sum(1).clamp(1e-7,1-1e-7)
        return ModelOutput(torch.logit(p),dict(g=gates,expert_prob=predictions,domain_logits=d,z=x))
