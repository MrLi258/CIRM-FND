import importlib.util
from common.io import ROOT
DIRECTORIES={'erm':'ERM','textcnn':'TextCNN','bigru':'BiGRU','plain_moe':'PlainMoE','eann_text':'EANN-Text','vrex':'VREx','groupdro':'GroupDRO','cirm_fnd':'CIRM-FND','mdfend':'MDFEND','m3fend':'M3FEND','dear':'DEAR','mermaid':'MERMAID'}
def load_model_class(model_id):
    spec=importlib.util.spec_from_file_location('model_'+model_id,ROOT/DIRECTORIES[model_id]/'model.py'); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod.Model
def build(cfg): return load_model_class(cfg['model_id'])(**cfg)
