"""Read-only CPU synthetic tracing feasibility, no model edits or optimizer."""
import os,sys,json,inspect,traceback,collections,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT));os.environ['CUDA_VISIBLE_DEVICES']=''
import torch,yaml
from common.registry import build,load_component
from torch.utils._python_dispatch import TorchDispatchMode
from torch.fx.experimental.proxy_tensor import make_fx
torch.set_num_threads(2);torch.manual_seed(4)
cfg=yaml.safe_load((ROOT/'CIRM-FND/configs/formal.yaml').read_text())
model=build(cfg).cpu().eval();lossmod=load_component('cirm_fnd','loss')
h=torch.randn(4,17,768);a=torch.ones(4,17,dtype=torch.long);a[-1,-2:]=0
y=torch.tensor([0,0,1,1]);d=torch.tensor([0,1,0,1])
params={n:p.detach().clone() for n,p in model.named_parameters()}
report={'torch':torch.__version__,'input':{'H':[4,17,768],'a':[4,17],'y':y.tolist(),'d':d.tolist()},'runs':{}}
class Wrap(torch.nn.Module):
    def __init__(self):super().__init__();self.model=model
    def forward(self,h,a):
        output=self.model.forward_from_hidden(h,a,True)
        return (output.logits,*output.aux.values())
wrap=Wrap()
def forward(h,a):return wrap(h,a)
def full(h,a,y,d):return lossmod.objective(model,h,a,y,d,cfg,torch.Generator().manual_seed(8),torch.Generator().manual_seed(9))[0]
class Recorder(TorchDispatchMode):
    def __init__(self):self.ops=[];self.producers={};self.identities={};self.refs=[]
    def tensors(self,obj):
        if isinstance(obj,torch.Tensor):
            tid=id(obj)
            if tid not in self.identities:self.identities[tid]=f't{len(self.identities)}';self.refs.append(obj)
            return {'id':self.identities[tid],'shape':list(obj.shape),'dtype':str(obj.dtype),'producer':self.producers.get(tid,'external')}
        if isinstance(obj,(tuple,list)):return [self.tensors(x) for x in obj]
        if isinstance(obj,dict):return {str(k):self.tensors(v) for k,v in obj.items()}
        return str(obj)
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        kwargs=kwargs or {};inputs=self.tensors(args);kw=self.tensors(kwargs)
        sources=[];frame=inspect.currentframe().f_back
        while frame:
            fn=Path(frame.f_code.co_filename)
            if fn.is_absolute() and fn.is_relative_to(ROOT) and fn!=Path(__file__):sources.append({'file':fn.relative_to(ROOT).as_posix(),'line':frame.f_lineno,'function':frame.f_code.co_name})
            frame=frame.f_back
        out=func(*args,**kwargs);output=self.tensors(out);index=len(self.ops)
        def assign(obj):
            if isinstance(obj,torch.Tensor):self.producers[id(obj)]=index
            elif isinstance(obj,(tuple,list)):
                for x in obj:assign(x)
        assign(out)
        self.ops.append({'op':str(func),'inputs':inputs,'kwargs':kw,'output':output,'sources':sources})
        return out
recorder=Recorder()
with recorder:total=full(h,a,y,d)
counts=collections.Counter(o['op'] for o in recorder.ops)
report['runs']['dispatch_full']={'success':True,'ops':len(recorder.ops),'loss':total.item(),'op_counts':dict(counts),'ops_with_source':sum(bool(o['sources']) for o in recorder.ops),'donor_ops':sum(any(s['function']=='donors' for s in o['sources']) for o in recorder.ops)}
(Path(__file__).parent/'dispatch_ops.json').write_text(json.dumps(recorder.ops,ensure_ascii=False,indent=2),encoding='utf-8')
print('DISPATCH',json.dumps(report['runs']['dispatch_full']),flush=True)
def attempt(name,fn):
    start=time.monotonic()
    try:
        g=fn();nodes=list(g.graph.nodes)
        report['runs'][name]={'success':True,'nodes':len(nodes),'with_stack':sum(bool(n.meta.get('stack_trace')) for n in nodes),'with_value':sum('val' in n.meta for n in nodes),'ops':dict(collections.Counter(str(n.target) for n in nodes))}
        (Path(__file__).parent/(name+'.txt')).write_text(str(g.graph),encoding='utf-8')
    except Exception as e:report['runs'][name]={'success':False,'error':str(e)[:1800],'type':type(e).__name__}
    report['runs'][name]['seconds']=time.monotonic()-start
    print(name,json.dumps(report['runs'][name],ensure_ascii=False),flush=True)
attempt('symbolic_fx_forward',lambda:torch.fx.symbolic_trace(wrap))
attempt('make_fx_forward_default',lambda:make_fx(forward)(h,a))
attempt('make_fx_forward_relaxed',lambda:make_fx(forward,_error_on_data_dependent_ops=False)(h,a))
attempt('make_fx_full_default',lambda:make_fx(full)(h,a,y,d))
attempt('make_fx_full_relaxed',lambda:make_fx(full,_error_on_data_dependent_ops=False)(h,a,y,d))
attempt('export_forward',lambda:torch.export.export(wrap,(h,a)))
modelmod=load_component('cirm_fnd','model');sys.modules[modelmod.__name__]=modelmod
attempt('export_forward_registered_module',lambda:torch.export.export(wrap,(h,a)))
no_donor_recorder=Recorder()
with no_donor_recorder:no_donor_total=full(h,a,y,torch.zeros_like(d))
report['runs']['dispatch_no_valid_donor']={'success':True,'ops':len(no_donor_recorder.ops),'loss':no_donor_total.item(),'convolutions':sum(o['op']=='aten.convolution.default' for o in no_donor_recorder.ops),'randint_calls':sum(o['op']=='aten.randint.generator' for o in no_donor_recorder.ops)}
print('NO_VALID_DONOR',json.dumps(report['runs']['dispatch_no_valid_donor']),flush=True)
report['parameters_unchanged']=all(torch.equal(p,params[n]) for n,p in model.named_parameters())
(Path(__file__).parent/'probe_results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print('PARAMETERS_UNCHANGED',report['parameters_unchanged'])
