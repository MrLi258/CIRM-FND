from common.registry import load_model_class
class Model(load_model_class('erm')):
    def __new__(cls,backbone='erm',**kwargs):
        if backbone=='plain_moe': return load_model_class('plain_moe')(**kwargs)
        return super().__new__(cls)
