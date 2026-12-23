from training.runtime import load,config,generate
from training.data import read
import argparse,json,re
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument("--adapter")
p.add_argument("--output",default="reports/baseline.jsonl")
p.add_argument("--chat",action="store_true")
p.add_argument("--quant4",action="store_true")
args=p.parse_args()
c=config()
c["quant4"]=args.quant4
rows=list(read("datasets/eval/baseline.jsonl"))
m,proc=load(c,args.adapter)
with Path(args.output).open("x",encoding="utf8") as out:
    for r in rows:
        result=generate(m,proc,r,c,16,args.chat)
        first=result["answer"].strip().split("\n")[0]
        if r["kind"]=="structured":
            try:ok=json.loads(first)==json.loads(r["a"])
            except ValueError:ok=False
        else:ok=bool(re.match(re.escape(r["a"])+r"(?!\w)",first,re.I))
        record={**r,**result,"prefix_ok":ok,"adapter":args.adapter,"chat":args.chat,"quant4":args.quant4}
        print(json.dumps(record,ensure_ascii=False),file=out,flush=True)
        print(r["kind"],first,ok,round(result["peak_MiB"]),flush=True)
