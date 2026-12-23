from training.runtime import load,config,encode,torch,Path,json,time
from training.data import read
from peft import get_peft_model,LoraConfig,PeftModel
import argparse,hashlib,math

p=argparse.ArgumentParser()
p.add_argument("--config",default="configs/smoke.json")
p.add_argument("--data",default="datasets/processed/train.jsonl")
p.add_argument("--steps",type=int,required=True)
p.add_argument("--run",required=True)
p.add_argument("--resume",type=Path)
a=p.parse_args()
c=config(a.config)
torch.manual_seed(c["seed"])
data=list(read(a.data))
digest=hashlib.sha256(Path(a.data).read_bytes()).hexdigest()
dest=Path("checkpoints")/a.run
dest.mkdir(exist_ok=True,parents=True)
m,proc=load(c)
m.requires_grad_(False)
m.config.use_cache=False
if c["checkpointing"]:
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
targets=[]
counts={}
for name,module in m.named_modules():
    if not isinstance(module,torch.nn.Linear):continue
    part=None
    if ".visual." in name:part="projector" if ".merger." in name else "vision"
    elif ".language_model." in name and name.split(".")[-1] in c["targets"]:part="language"
    if part and c[part]:
        targets.append(name)
        counts[part]=counts.get(part,0)+1
for part in ("language","vision","projector"):
    if c[part] and not counts.get(part):raise ValueError(part)
print("targets",counts)
if a.resume:
    state=torch.load(a.resume/"state.pt",map_location="cpu",weights_only=True)
    if state["config"]!=c or state["data"]!=digest:raise ValueError("resume mismatch")
    m=PeftModel.from_pretrained(m,str(a.resume),is_trainable=True,local_files_only=True)
else:
    m=get_peft_model(m,LoraConfig(r=c["rank"],lora_alpha=c["alpha"],lora_dropout=c["dropout"],
                                 target_modules=targets,bias="none",task_type="CAUSAL_LM"))
m.train()
m.print_trainable_parameters()
params={k:v for k,v in m.named_parameters() if v.requires_grad}
assert params and all("lora_" in k for k in params)
opt=torch.optim.AdamW(params.values(),lr=c["lr"],weight_decay=0)
start=0
if a.resume:
    start=state["step"]
    opt.load_state_dict(state["opt"])
    torch.set_rng_state(state["cpu"])
    torch.cuda.set_rng_state(state["gpu"])
    print("restored",start,len(opt.state))
if start>=a.steps:raise ValueError("steps must exceed saved step")
scaler=torch.amp.GradScaler("cuda",enabled=not torch.cuda.is_bf16_supported())
if a.resume:scaler.load_state_dict(state["scaler"])
for i in range(start,a.steps):
    t=time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    before={k:v.detach().clone() for k,v in params.items()}
    opt.zero_grad(set_to_none=True)
    losses=[]
    kinds=[]
    for j in range(c["accum"]):
        r=data[(i*c["accum"]+j)%len(data)]
        kinds.append(r["kind"])
        x=encode(proc,r,c,train=True)
        with torch.autocast("cuda",dtype=torch.float16 if scaler.is_enabled() else torch.bfloat16):
            loss=m(**x,use_cache=False).loss
        if not math.isfinite(loss.item()):raise ValueError(loss)
        losses.append(loss.item())
        scaler.scale(loss/c["accum"]).backward()
    scaler.unscale_(opt)
    norm=torch.nn.utils.clip_grad_norm_(list(params.values()),1.,error_if_nonfinite=True)
    scaler.step(opt)
    scaler.update()
    delta=torch.stack([(v.detach()-before[k]).abs().max() for k,v in params.items()]).max().item()
    if not 0<delta<math.inf:raise ValueError("no valid adapter update")
    for part in counts:
        group=[(v.detach()-before[k]).abs().max() for k,v in params.items() if ("projector" if ".merger." in k else "vision" if ".visual." in k else "language")==part]
        print(part,"max_delta",torch.stack(group).max().item())
    dt=time.perf_counter()-t
    record=dict(step=i+1,resumed_from=start,kinds=kinds,loss=sum(losses)/len(losses),grad_norm=norm.item(),
                max_delta=delta,lr=opt.param_groups[0]["lr"],seconds=dt,samples_per_s=len(losses)/dt,
                peak_MiB=torch.cuda.max_memory_allocated()/2**20,reserved_MiB=torch.cuda.max_memory_reserved()/2**20)
    print(record,flush=True)
    with open(f"logs/{a.run}.jsonl","a") as out:print(json.dumps(record),file=out)
    if (i+1)%c["save_every"]==0 or i+1==a.steps:
        d=dest/f"step-{i+1}"
        d.mkdir()
        m.save_pretrained(d,safe_serialization=True)
        torch.save(dict(opt=opt.state_dict(),scaler=scaler.state_dict(),step=i+1,config=c,data=digest,
                        cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state()),d/"state.pt")
result=Path("models/kerlen")/f"{a.run}-{a.steps}"
result.mkdir()
m.save_pretrained(result,safe_serialization=True)

