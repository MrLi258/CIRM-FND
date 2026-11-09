from common.modules import *
class Model(HeadBase):
    def __init__(self,h=768,num_domains=8,grl_z=False,**kwargs):
        super().__init__(); self.experts=nn.ModuleList(TextCNN(h) for _ in range(5)); self.router=mlp(h,128,5); self.classifier=nn.Linear(320,1)
        if grl_z:self.domain_head=mlp(320,128,num_domains)
    def forward_from_hidden(self,h,a,return_aux=False,**kwargs):
        g=self.router(mean_pool(h,a)).softmax(-1); e=torch.stack([m(h,a) for m in self.experts],1); z=(g.unsqueeze(-1)*e).sum(1)
        return ModelOutput(self.classifier(z).squeeze(-1),dict(g=g,e=e,z=z))
