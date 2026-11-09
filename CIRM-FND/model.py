from common.modules import *
class Model(HeadBase):
    def __init__(self,h=768,num_domains=8,unmasked_expert_input=False,unmasked_router_input=False,**kwargs):
        super().__init__(); self.mask_net=nn.Sequential(nn.Linear(h,128),nn.Tanh(),nn.Linear(128,1)); self.router=mlp(h,128,5); self.experts=nn.ModuleList(TextCNN(h) for _ in range(5)); self.classifier=nn.Linear(320,1); self.specific=mlp(h,128,num_domains); self.invariant=mlp(h,128,num_domains); self.unmasked_expert_input=unmasked_expert_input; self.unmasked_router_input=unmasked_router_input
    def forward_from_hidden(self,h,a,return_aux=False,**kwargs):
        h=h*a.unsqueeze(-1); mask=self.mask_net(h).sigmoid()*a.unsqueeze(-1); hc=mask*h; hs=(1-mask)*h; c=mean_pool(hc,a); u=mean_pool(hs,a)
        g=self.router(mean_pool(h,a) if self.unmasked_router_input else c).softmax(-1); e=torch.stack([m(h if self.unmasked_expert_input else hc,a) for m in self.experts],1); z=(g.unsqueeze(-1)*e).sum(1)
        return ModelOutput(self.classifier(z).squeeze(-1),dict(mask=mask,hc=hc,hs=hs,c=c,u=u,g=g,e=e,z=z))
