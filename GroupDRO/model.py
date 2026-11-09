import torch
from common.registry import load_model_class
class Model(load_model_class('erm')):
    def __init__(self,num_domains=8,**kwargs):
        super().__init__(num_domains=num_domains,**kwargs); self.register_buffer('log_q',torch.full((num_domains,),-torch.tensor(float(num_domains)).log()))
    def __new__(cls,backbone='erm',num_domains=8,**kwargs):
        if backbone=='plain_moe':
            m=load_model_class('plain_moe')(num_domains=num_domains,**kwargs); m.register_buffer('log_q',torch.full((num_domains,),-torch.tensor(float(num_domains)).log())); return m
        return super().__new__(cls)
