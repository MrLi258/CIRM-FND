from common.modules import *
class Model(HeadBase):
    def __init__(self,h=768,num_domains=8,**kwargs): super().__init__(); self.gru=nn.GRU(h,256,batch_first=True,bidirectional=True); self.classifier=nn.Linear(512,1)
    def forward_from_hidden(self,h,a,return_aux=False,**kwargs):
        p=nn.utils.rnn.pack_padded_sequence(h,a.sum(1).cpu(),batch_first=True,enforce_sorted=False); p,_=self.gru(p); z,_=nn.utils.rnn.pad_packed_sequence(p,batch_first=True,total_length=h.shape[1]); z=mean_pool(z,a)
        return ModelOutput(self.classifier(z).squeeze(-1),{'z':z})
