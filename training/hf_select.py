from collections import Counter
import json,re,random
from pathlib import Path
from tokenizers import Tokenizer
from training.data import write
tok=Tokenizer.from_file("models/base/Qwen3.5-4B-Base/tokenizer.json")
root=Path("datasets/hf001")
def read(p):return [json.loads(x) for x in p.open(encoding="utf8")]
rng=random.Random(236)
def good(r):
    a=r["a"].casefold()
    if re.search(r"\b(\w{4,})\s+(?:и |and )?\1\b|геттисберг|as a language model|не могу ответить|как ии|не имею доступа|\b(адвокат|лекарств|диагноз|юрист|логистик|кредит|ипотек|дозировк)\w*",a+" "+r["q"].casefold()):return False
    tokens=a.split()
    if len(tokens)>25 and len(set(zip(tokens,tokens[1:],tokens[2:])))<.9*(len(tokens)-2):return False
    return True
weights={"ru":45,"en":25,"math":20,"context":10}
data={k:[r for r in read(root/(k+".pool")) if good(r)] for k in weights}
for split in ["test","validation"]:
    rows=[]
    for k in data:
        rows.extend(data[k][:16])
        data[k]=data[k][16:]
    rows.extend(r for r in read(Path("datasets/foundation001")/(split+".jsonl")) if r["skill"] in ("identity","image","video","evidence"))
    write(root/(split+".jsonl"),rows)
local=read(Path("datasets/foundation001/train.jsonl"))
for r in local:
    if r["skill"] not in ("identity","evidence") or any(c.isdigit() for c in r["q"]):continue
    k="ru" if re.search("[а-яё]",r["q"],re.I) else "en"
    data[k].insert(0,dict(r,skill=k,source="DK Works",nt=len(tok.encode(r["a"]+"<|im_end|>",add_special_tokens=False).ids)))
bench=json.loads(Path("reports/hf-bench.json").read_text())
target=int(bench["tps"]*36000*.9)
unit=int(min(target/100,min(sum(x['nt'] for x in data[k])/w*.975 for k,w in weights.items())))
def subset(rows,total):
    picked=[]
    for i,r in enumerate(rows):
        if total<3200:break
        total-=r["nt"]
        picked.append(r)
    back={0:None}
    for r in rows[i:]:
        for old in list(back):
            n=old+r["nt"]
            if n<=total and n not in back:back[n]=(old,r)
        if total in back:break
    while total:
        total,r=back[total]
        picked.append(r)
    return picked
selected={k:subset(v,unit*weights[k]) for k,v in data.items()}
rows=sum(selected.values(),[])
rng.shuffle(rows)
write(root/"train.jsonl",rows)
info=dict(benchmark=bench,ten_hour_estimate=target,one_pass_tokens=100*unit,examples=len(rows),
    tokens={k:sum(r["nt"] for r in selected[k]) for k in weights},sources=dict(Counter(r["source"] for r in rows)))
print(info)
Path("reports/hf-mix.json").write_text(json.dumps(info,indent=2))


