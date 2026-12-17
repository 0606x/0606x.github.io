import ast, sys, math
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace as N
import numpy as np

# Stub only the external model and tensor/I/O layer. Execute grouping and
# output indexing directly from the pinned evaluator function.
class Stub:
    @classmethod
    def from_pretrained(cls, name): return cls()
    def to(self, device): return self
    def eval(self): return self
    def inference(self, *, image, **kwargs):
        calls.append([i for i,v in image])
        return N(depth=np.full((len(image),1,1), 2+np.mean([v for i,v in image])))
mod=ModuleType("depth_anything_3.api")
mod.DepthAnything3=Stub
sys.modules[mod.__name__]=mod
torch=N(device=object,inference_mode=nullcontext,stack=np.stack,linalg=N(inv=lambda x:N(numpy=lambda:np.linalg.inv(x))))
ns=dict(math=math,np=np,torch=torch,Sequence=object,argparse=N(Namespace=object),read_rgb=lambda s,i:(s.ids[i], values[s.ids[i]]),
        ImagePreprocessor=lambda _:lambda im,depth,**kw:dict(depth=depth,depth_mask=(depth>0)))
t=ast.parse(Path('eval_sequence.py').read_text())
fns=[n for n in t.body if isinstance(n,ast.FunctionDef) and n.name in ('attach_metric_depths','holdout_ids')]
exec(compile(ast.Module(body=fns,type_ignores=[]),'pinned_eval','exec'),ns)
args=N(depth_cache=None,resize=252,depth_process_res=504,depth_max_views=8,depth_model='stub',holdout_stride=3)
held=ns['holdout_ids'](N(holdout=None),72,args)
source=[i for i in range(72) if i not in held]
def run(ids, change, same_groups=False):
    global calls,values
    calls=[]; values={i:3*(i in held and change) for i in range(72)}
    seq=N(ids=ids,image_paths=ids,intrinsics=N(numpy=lambda:np.repeat(np.eye(3)[None],len(ids),axis=0)),poses_c2w=np.repeat(np.eye(4)[None],len(ids),axis=0),name='fixture')
    bounds=None
    if same_groups:
        split=np.cumsum([0]+[sum(j not in held for j in range(k,k+8)) for k in range(0,72,8)]).tolist()
        bounds=list(zip(split[:-1],split[1:]))
    out=ns['attach_metric_depths']({},seq,args,N(type='cpu'),group_bounds=bounds)
    return out['depth'].reshape(-1)[[ids.index(i) for i in source]],calls
for label,ids,matched in [('all RGB',list(range(72)),False),('source only',source,True)]:
    d0,c0=run(ids,False,matched); repeat,c1=run(ids,False,matched); d1,c2=run(ids,True,matched)
    assert np.array_equal(d0,repeat) and c0==c1==c2
    n=int(np.count_nonzero(d0!=d1))
    assert n==(0 if matched else 48)
    print('RESULT',label,'held-out counts',[sum(i in held for i in g) for g in c0],'changed',n,'delta',np.unique(d1-d0).tolist())
