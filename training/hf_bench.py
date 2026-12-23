from training.foundation_core import *
import time
m,p,params,opt=setup()
def batch(k):
    with (DATA/(k+".pool")).open(encoding="utf8") as f:
        return [json.loads(next(f)) for _ in range(10)]
pool={k:batch(k) for k in ("ru","en","math","context")}
def warm():
    pass
step(m,p,params,opt,[pool["ru"][0],pool["math"][0]],0,warm)
torch.cuda.synchronize()
t=time.perf_counter()
total=0
for i in range(2):
    rows=[pool[k].pop() for k in ("ru","en","math","context","ru","en","math","ru")]
    x,nt,grad=step(m,p,params,opt,rows,i,warm)
    assert nt==sum(r["nt"] for r in rows) and grad>0
    total+=nt
    print(i,nt,x/nt,grad,flush=True)
torch.cuda.synchronize()
dt=time.perf_counter()-t
info=dict(seconds=dt,examples=16,tokens=total,tps=total/dt,peak_MiB=torch.cuda.max_memory_allocated()/2**20)
print(info)
Path("reports/hf-bench.json").write_text(json.dumps(info))
