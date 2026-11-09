from common.modules import *
class Model(HeadBase):
    def __init__(self,h=768,num_domains=8,**kwargs): super().__init__(); self.features=TextCNN(h); self.classifier=nn.Linear(320,1)
    def forward_from_hidden(self,h,a,return_aux=False,**kwargs):
        z=self.features(h,a); return ModelOutput(self.classifier(z).squeeze(-1),{'z':z})
