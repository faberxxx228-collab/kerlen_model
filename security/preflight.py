from training.runtime import *
from training.data import read,keys
import bitsandbytes as bnb
layer=bnb.nn.Linear4bit(128,128,quant_type="nf4",compute_dtype=torch.bfloat16).cuda()
x=torch.randn(2,128,device="cuda",dtype=torch.bfloat16,requires_grad=True)
layer(x).sum().backward()
assert torch.isfinite(x.grad).all()
print("NF4 backward OK")
proc=AutoProcessor.from_pretrained(BASE,local_files_only=True,trust_remote_code=False)
seen=set()
for f in ["eval/baseline","processed/train","processed/validation","processed/test"]:
    current=set()
    for r in read("datasets/"+f+".jsonl"):
        current.update(keys(r))
        batch=encode(proc,r,config(),train=True)
        assert batch.labels[0,0]==-100 and batch.labels[0,-1]!=-100
        print(f,r["kind"],batch.input_ids.shape)
    assert not seen.intersection(current)
    seen.update(current)
