import re,json,random,hashlib,collections,sys
from pathlib import Path
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from training.data import write
from inference.dialogue import SYSTEM,turn
root=Path("datasets/hf001")
tok=Tokenizer.from_file("models/base/Qwen3.5-4B-Base/tokenizer.json")
rng=random.Random(236)
pool=collections.defaultdict(list)
seen=set()
def norm(t):return re.sub(r"[\W_]+","",t.lower().replace("ё","е"))
def fp(t):return hashlib.sha256(t.encode()).digest()
for p in [*Path("datasets/eval").glob("*.jsonl"),*Path("datasets/foundation001").glob("*.jsonl"),*Path("datasets/processed").glob("*.jsonl")]:
    for s in p.read_text("utf8").splitlines():
        r=json.loads(s)
        if p.name=="train.jsonl" and r.get("skill")=="identity":continue
        seen.add(fp(norm(r["q"])))
bad=re.compile(r"<\||<think|</think|<script|https?://|\b(?:gpt|openai|chatgpt|claude|llama|qwen|as an ai|openassistant)\b|языковая модель|искусственный интеллект|\b\S+@\S+\.\w+|\d{10}|(.)\1{10}|�|\b(?:logistics|логистик\w*|юридическ\w*)\b",re.I)
def add(cat,q,a,src,idx):
    if not q or not a:return
    q=q.strip();a=re.sub(r"^<think>.*?</think>","",a.strip(),flags=re.S).strip()
    if not 8<=len(q)<=2800 or not 18<=len(a)<=2900 or a.endswith(("...","…",":",",")) or bad.search(q+" "+a):return
    if len(a)>180 and len(set(a.lower().split()))<len(a.split())*.35:return
    if a.count("```")%2 or q==a or len(set(a))<8:return
    ru=len(re.findall("[а-яё]",q+a,re.I));en=len(re.findall("[a-z]",q+a,re.I))
    if cat=="ru" and (ru<18 or ru<en*2):return
    if cat=="en" and (en<30 or ru or not re.search(r"\b(the|is|it|you|are|to|of|in|a|an|and|can)\b",a,re.I)):return
    if cat in ("ru","en") and re.search(r"\b(реши|вычисли|уравнени\w*|solve|calculate|equation|probability|вероятност\w*)\b",q,re.I):cat="math"
    nq,na=norm(q),norm(a)
    hashes={fp(nq),fp(na),fp(nq[:120]),fp(nq[-150:]),fp(na[:200])}
    if hashes & seen:return
    seen.update(hashes)
    pool[cat].append(dict(q=q,a=a,source=src,idx=str(idx),skill=cat,kind="dialog"))

def lines(f):
    for line in (root/f).read_text("utf8").splitlines():yield json.loads(line)

def dialog(messages,src,i,cat):
    msgs=[x for x in messages if x["role"]!="system"]
    if len(msgs)>=2 and msgs[0]["role"]=="user" and msgs[1]["role"]=="assistant":
        add(cat,msgs[0]["content"],msgs[1]["content"],src,i)

for r in lines("ruschat"):dialog(r["messages"],"ruschat",r["id"],"ru")
for batch in pq.ParquetFile(root/"ru").iter_batches(batch_size=1500):
    for r in batch.to_pylist():
        if r["source"]!="attn-signs/russian-easy-instructions":continue
        if min(r[k] or 0 for k in ("quality","correctness","overall_score","instruct_following","coherence","error_free"))<8 or r["pii_leak"]>0:continue
        dialog(r["conversation"],"ru",r["id"],"ru")
for r in pq.read_table(root/"tulu",filters=[("source","=","ai2-adapt-dev/oasst1_converted")]).to_pylist():
    dialog(r["messages"],"tulu",r["id"],"en")
oa={}
for batch in pq.ParquetFile(root/"oa").iter_batches(columns=["text","role","lang","message_id","parent_id","rank","review_result","deleted","synthetic"]):
    for r in batch.to_pylist():
        if r["lang"] in ("ru","en") and r["review_result"] and not r["deleted"] and not r["synthetic"]:oa[r["message_id"]]=r
for r in oa.values():
    parent=oa.get(r["parent_id"])
    if r["role"]=="assistant" and r["rank"]==0 and parent and parent["parent_id"] is None:
        add(r["lang"],parent["text"],r["text"],"oa",r["message_id"])
for i,r in enumerate(pq.read_table(root/"gsm").to_pylist()):
    a=re.sub(r"<<[^>]+>>","",r["answer"]).replace("#### ","Answer: ")
    add("math",r["question"],a,"gsm",i)
for i,r in enumerate(lines("dolly")):
    if r["category"] in ("closed_qa","information_extraction","summarization") and len(r["context"])>80:
        add("context",r["context"]+"\n\n"+r["instruction"],r["response"],"dolly",i)
for i,r in enumerate(pq.read_table(root/"deep").to_pylist()):
    q=r["prompt"]
    if len(q)>250 and re.search("по тексту|из текста|отрывок|на основе|согласно|извлеки|контекст|перескажи|суммариз|следующий текст",q,re.I):cat="context"
    else:cat="ru"
    add(cat,q,r["answer"],"deep",i)
print("pool", {k:len(v) for k,v in pool.items()},flush=True)
for k,rows in pool.items():
    rng.shuffle(rows)
    out=[]
    cap={"ru":23000,"en":14000,"math":7400,"context":5500}[k]
    for i in range(0,len(rows),512):
        batch=rows[i:i+512]
        tokenized=tok.encode_batch([s for r in batch for s in [r["q"],r["a"]+"<|im_end|>"]],add_special_tokens=False)
        for r,q,a in zip(batch,tokenized[::2],tokenized[1::2]):
            if 8<=len(a.ids)<=500 and len(q.ids)+len(a.ids)<=590:
                out.append(dict(r,nt=len(a.ids),input=len(q.ids)))
        if len(out)>=cap:break
    print(k,len(out),sum(r["nt"] for r in out),collections.Counter(r["source"] for r in out),flush=True)
    write(root/(k+".pool"),out)

