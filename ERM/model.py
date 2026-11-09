from common.modules import *
class Model(HeadBase):
    def __init__(self,h=768,num_domains=8,**kwargs): super().__init__(); self.classifier=nn.Linear(h,1)
    def forward_from_hidden(self,h,a,return_aux=False,**kwargs):
        z=mean_pool(h,a); return ModelOutput(self.classifier(z).squeeze(-1),{'z':z})
