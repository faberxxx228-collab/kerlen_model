from training.runtime import load,encode,torch,config,Path,json
from training.data import read, keys
from inference.dialogue import exchange,turn,SYSTEM
from peft import get_peft_model,LoraConfig
from collections import defaultdict
import hashlib,math,random

C=config("configs/foundation001.json")
DATA=Path("datasets/hf001")
OUT=Path("models/kerlen/foundation001-night")
CK=Path("checkpoints/foundation001-night")

def dataset():
    splits={}
    seen=set()
    for part in ("test","validation","train"):
        rows=list(read(DATA/(part+".jsonl")))
        for r in rows:
            k=set(keys({**r,"q":str(r.get("past",""))+r["q"]}))
            if "file" in r:k={x for x in k if not x.startswith("q:")}
            if seen & k:raise ValueError("Duplicate or split overlap")
            seen.update(k)
        splits[part]=rows
    return splits

def format_row(r,style):
    history="".join(exchange(*x) for x in r.get("past",[]))
    q="{{MEDIA}}"+r["q"]
    prompt=(SYSTEM+history+turn(q) if style else
            history+"<|im_start|>user\n"+q+"<|im_end|>\n<|im_start|>assistant\n")
    return dict(r,q=prompt,formatted=True)

def setup():
    torch.manual_seed(C["seed"])
    m,p=load(C)
    assert m.is_loaded_in_4bit and torch.cuda.is_bf16_supported()
    m.requires_grad_(False)
    m.config.use_cache=False
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    names=[k for k,v in m.named_modules() if ".language_model." in k and k.split(".")[-1] in C["targets"] and isinstance(v,torch.nn.Linear)]
    assert len(names)>=64
    m=get_peft_model(m,LoraConfig(r=C["rank"],lora_alpha=C["alpha"],lora_dropout=C["dropout"],target_modules=names,bias="none",task_type="CAUSAL_LM"))
    params=[v for k,v in m.named_parameters() if v.requires_grad]
    assert all("lora_" in k for k,v in m.named_parameters() if v.requires_grad)
    m.print_trainable_parameters()
    return m,p,params,torch.optim.AdamW(params,lr=C["lr"],weight_decay=0.01)

def forward(m,p,r,style):
    x=encode(p,format_row(r,style),C,train=True)
    count=int((x.labels!=-100).sum())
    assert count>1 and x.labels[0,0]==-100
    with torch.autocast("cuda",dtype=torch.bfloat16):
        loss=m(**x,use_cache=False).loss
    if not math.isfinite(loss.item()):raise FloatingPointError("Non-finite loss")
    return loss,count

@torch.no_grad()
def validate(m,p,rows,guard):
    totals=defaultdict(lambda:[0.,0])
    m.eval()
    for i,r in enumerate(rows):
        guard()
        loss,n=forward(m,p,r,i%2==0)
        for k in ("all",r["skill"]):
            totals[k][0]+=loss.item()*n
            totals[k][1]+=n
    m.train()
    return {k:x/n for k,(x,n) in totals.items()}

def step(m,p,params,opt,rows,iteration,guard):
    m.train()
    opt.zero_grad(set_to_none=True)
    total=0.
    nt=0
    for i,r in enumerate(rows):
        guard()
        loss,n=forward(m,p,r,(iteration+i)%2==0)
        (loss/len(rows)).backward()
        total+=loss.item()*n
        nt+=n
    norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
    guard()
    opt.step()
    if not torch.stack([x.detach().abs().amax() for x in params]).isfinite().all():
        raise FloatingPointError("Non-finite adapter")
    return total,nt,norm.item()


