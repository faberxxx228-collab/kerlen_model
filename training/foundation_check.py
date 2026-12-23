from training.foundation_core import *
from safetensors.torch import load_file
import tempfile
from peft import get_peft_model_state_dict
rows=dataset()
print({s:len(r) for s,r in rows.items()})
m,p,params,opt=setup()
before=[x.detach().clone() for x in params]
samples=[next(r for r in rows["train"] if r["skill"]==s) for s in ("identity","context","image","video","math","language","evidence","logic")]
x,n,grad=step(m,p,params,opt,samples,0,lambda:None)
delta=max((a-b).abs().max().item() for a,b in zip(params,before))
assert 0<delta<math.inf
v=validate(m,p,rows["validation"][:4],lambda:None)
with tempfile.TemporaryDirectory(dir="checkpoints") as tmp:
    m.save_pretrained(tmp,safe_serialization=True)
    state=load_file(str(Path(tmp)/"adapter_model.safetensors"))
    assert all(torch.equal(state[k],v.cpu()) for k,v in get_peft_model_state_dict(m).items())
    torch.save(opt.state_dict(),Path(tmp)/"opt.pt")
    opt.load_state_dict(torch.load(Path(tmp)/"opt.pt",map_location="cpu",weights_only=True))
print(dict(loss=x/n,partial_validation=v,grad=grad,delta=delta,peakMiB=torch.cuda.max_memory_allocated()/2**20))
print("PASS")

