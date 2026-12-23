"""Offline typo restoration pilot. Only reviewed human OASST2 text as targets."""
import argparse, hashlib, json, random, re, uuid
from pathlib import Path
from evaluation.classroom import ROOT, BASE, follow

SOURCE=Path("datasets/hf001/oa")
SHA="9638227b41b0a4fb69afa5d5c4b52e3fb6abfd56c9870d81bae32c9981e769b1"
OUT=Path("datasets/language001")
def norm(s):
    return re.sub(r"\W","",s.lower().replace("ё","е"))

def corrupt(text, rng):
    words=list(re.finditer(r"\b[a-zа-яё]{5,}\b",text))
    rng.shuffle(words)
    chars=list(text)
    for w in words[:2]:
        i=rng.randrange(w.start()+1,w.end()-1)
        chars[i],chars[i+1]=chars[i+1],chars[i]
    noisy="".join(chars)
    if " не " in noisy:
        noisy=noisy.replace(" не "," ни",1)
    elif " not " in noisy:
        noisy=noisy.replace(" not "," not",1)
    else:
        noisy=re.sub(r"\b([а-яёa-z]{1,3}) ([а-яёa-z]{3,})",r"\1\2",noisy,count=1)
    return noisy

def prepare():
    import pyarrow.parquet as pq
    with SOURCE.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=SHA:
            raise ValueError("OASST2 checksum")
    seen=set()
    for path in Path("datasets/hf001").glob("*.jsonl"):
        for line in path.read_text("utf8").splitlines():
            r=json.loads(line)
            seen.update(map(norm,(r["q"],r["a"])))
    for path in ROOT.glob("*.json"):
        doc=json.loads(path.read_bytes())
        for task in doc.get("answers",[]):
            for t in task["turns"]:
                seen.update(map(norm,(t["q"],t["a"],t["reading"])))
        for task in doc.get("tasks",[]):
            seen.update(map(norm,task[1:]))
    pools={"ru":[],"en":[]}
    approved=set(json.loads(Path("configs/language001.json").read_bytes()))
    rng=random.Random(310)
    cols="message_id parent_id role text lang review_result deleted synthetic".split()
    for r in pq.read_table(SOURCE,columns=cols).to_pylist():
        if r["message_id"] not in approved:
            continue
        lang=r["lang"]
        if lang not in pools or r["parent_id"] or r["role"]!="prompter" or not r["review_result"] or r["deleted"] or r["synthetic"]:
            continue
        a=r["text"].strip()
        pattern=r"[А-ЯЁ][а-яё ,–-]{26,94}[.?]" if lang=="ru" else r"[A-Z][a-z ,'-]{26,94}[.?]"
        if not re.fullmatch(pattern,a) or norm(a) in seen or len(a.split())<6:
            continue
        if re.search("програм|полити|закон|код|суд|ставк|медиц|денег|code|program|legal|politic|money|drug|weapon",a,re.I):
            continue
        noisy=corrupt(a,rng)
        if noisy==a or norm(noisy) in seen:
            continue
        prefix="Исправь ошибки, сохрани смысл. Только исправленная фраза. " if lang=="ru" else "Fix the spelling without changing the meaning. Only the corrected sentence. "
        seen.update((norm(a),norm(noisy)))
        pools[lang].append(dict(q=prefix+noisy,a=a,skill=lang,source="OpenAssistant/oasst2",idx=r["message_id"]))
    n=min(100,*map(len,pools.values()))
    if n<12 or sum(map(len,pools.values()))!=len(approved):
        raise ValueError(n)
    for pool in pools.values():
        rng.shuffle(pool)
    OUT.mkdir(exist_ok=True)
    for split,start,end in (("validation",0,n//4),("train",n//4,n)):
        rows=[r for pool in pools.values() for r in pool[start:end]]
        rng.shuffle(rows)
        (OUT/(split+".jsonl")).write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows),"utf8")
        print(split,len(rows))
    return OUT/"train.jsonl"

def pilot():
    from training.foundation_core import C,step,validate,torch,load
    from peft import PeftModel
    from shutil import disk_usage
    import subprocess
    def guard():
        temp=int(subprocess.check_output(["nvidia-smi","-i","0","--query-gpu=temperature.gpu","--format=csv,noheader,nounits"],timeout=6))
        if temp>=C["stop_c"] or disk_usage(".").free<6*2**30:
            raise RuntimeError("Temperature or disk space")
    guard()
    train,val=([json.loads(s) for s in (OUT/(part+".jsonl")).read_text("utf8").splitlines()] for part in ("train","validation"))
    model,p=load(C)
    model.requires_grad_(False)
    model.config.use_cache=False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    model=PeftModel.from_pretrained(model,str(BASE),is_trainable=True,local_files_only=True)
    params=[v for k,v in model.named_parameters() if v.requires_grad]
    if not params or not torch.cuda.is_bf16_supported() or any("lora_" not in k or ".language_model." not in k for k,v in model.named_parameters() if v.requires_grad):
        raise RuntimeError("Expected language LoRA and BF16")
    opt=torch.optim.AdamW(params,lr=1e-5)
    dest=Path("models/kerlen")/("language001-"+uuid.uuid4().hex[:12])
    dest.mkdir()
    best=float("inf")
    for i in range(5):
        loss=None
        if i:
            loss,_,_=step(model,p,params,opt,train[(i-1)*4:i*4],i,guard)
        metrics=validate(model,p,val,guard)
        record=dict(step=i,train_loss=loss,validation=metrics)
        print(record,flush=True)
        with (dest/"metrics.jsonl").open("a") as f:
            print(json.dumps(record),file=f)
        if metrics["all"]>=best:
            break
        best=metrics["all"]
        if i:
            model.save_pretrained(dest/f"step-{i}",safe_serialization=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--pilot",action="store_true")
    args=parser.parse_args()
    state=json.loads((ROOT/"8c30c187a24a.json").read_bytes())
    review=json.loads((ROOT/"8c30c187a24a-review.json").read_bytes())
    if "typo" not in follow(state,review)[2]:
        raise ValueError("No spelling deficit")
    prepare()
    if args.pilot:
        pilot()
