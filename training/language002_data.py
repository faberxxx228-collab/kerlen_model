import re, json, hashlib, random
from collections import defaultdict, Counter
from pathlib import Path
import pyarrow.parquet as pq
from training.language001 import norm, SHA
from evaluation.classroom import ROOT
from tokenizers import Tokenizer
data=Path("datasets/language002")
data.mkdir(exist_ok=True)
rng=random.Random(222)
seen=set()
for folder in ("hf001","processed","eval","language001","foundation001"):
    for file in Path("datasets",folder).glob("*.jsonl"):
        for s in file.read_text("utf8").splitlines():
            r=json.loads(s)
            seen.update(norm(r.get(k,"")) for k in ("q","a"))
for file in ROOT.glob("*.*"):
    if file.suffix not in (".json",".probe"):continue
    for s in re.findall(r'"([^"]{5,})"',file.read_text("utf-8-sig")):
        seen.add(norm(s))
tok=Tokenizer.from_file("models/base/Qwen3.5-4B-Base/tokenizer.json")
bad=re.compile(r"<\||https?:|@|[0-9]{4}|[={}#\\$]|[а-яa-z]\.(com|ru)|(?:gpt|openai|chatbot|assistant|qwen|нейросет|языковая модель|нейронн|искусственн|код\b|программ|логистик|юридич|закон|python|html|javascript|math|financ|crypto|politic|diagnos|medical|лекарств|диагноз|оружи|наркот|секс|убий|насили|порн|инвест|парол|уравнени|algorithm|software|comput|programming|equation|судебн|судь[яи]|религи|экономик|политик|бизнес|маркетинг|войн|кредит|компьютер|алгоритм|физик|хими[яи]|sex\b|porn|murder|suicid|hack|weapon|drug|code\b|violence|military|business|stock market|as an ai)",re.I)
pools=defaultdict(list)
def noise(s):
    choices=list(re.finditer(r"\b[a-zа-яё]{4,}\b",s))
    rng.shuffle(choices)
    chars=list(s)
    for w in choices[:3]:
        i=rng.randrange(w.start()+1,w.end()-1)
        if chars[i] in "оеаия":
            chars[i]=dict(zip("оеаия","аиоеи"))[chars[i]]
        else:chars[i],chars[i+1]=chars[i+1],chars[i]
    out="".join(chars)
    if rng.random()<.55:out=re.sub(r"\b(не|ни|по|на|за|в|у|not|you|to|is) ([a-zа-яё])",r"\1\2",out,count=1)
    return out
def add(q,a,lang,source,idx,past=None,restore=False):
    q,a=q.strip(),a.strip()
    text=q+" "+a+" "+str(past or "")
    if bad.search(a if restore else text) or not 8<=len(q)<=370 or not 8<=len(a)<=800 or a.endswith((":","...","…",",")):return
    if len(re.findall("[а-яё]" if lang=="ru" else "[a-z]",q+a,re.I))<.55*len(q+a):return
    if len(set(a.lower().split()))<.53*len(a.split()):return
    keys={norm(x) for x in [q,a]+[x for pair in past or [] for x in pair]}
    if keys&seen or len(keys)<2:return
    skill="context" if past else "dialog"
    if restore:
        if not re.fullmatch(r"[А-ЯЁA-Z][a-zа-яё ,!?'.А-ЯЁA-Z-]{22,159}[.?!]",a):return
        noisy=noise(a)
        if noisy==a:return
        q=rng.choice(["Исправь ошибки, сохрани смысл: ","Только исправленная фраза: ","Исправь опечатки без добавлений: "] if lang=="ru" else ["Fix the spelling: ","Correct the sentence without changing its meaning: "])+noisy
        skill="typo"
    elif rng.random()<.24:
        q=noise(q)
    if norm(q) in seen or len(tok.encode(q+a+str(past or "")).ids)>300:return
    seen.update(keys|{norm(q)})
    pools[lang].append(dict(q=q,a=a,past=past or [],skill=skill,lang=lang,source=source,idx=idx))
def batches(name,sha,cols):
    path=Path("datasets/hf001",name)
    with path.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=sha:raise ValueError(name)
    for b in pq.ParquetFile(path).iter_batches(batch_size=2048,columns=cols.split()):
        yield from b.to_pylist()
oa={}
for r in batches("oa",SHA,"message_id parent_id role lang text review_result deleted synthetic rank labels"):
    if r["lang"] not in ("ru","en") or r["deleted"] or r["synthetic"] or not r["review_result"]:continue
    lab=r["labels"] or {}
    score=dict(zip(lab.get("name",[]),lab.get("value",[])))
    if score.get("quality",0)<.5 or any(score.get(k,0) for k in ("pii","spam","not_appropriate","lang_mismatch","sexual_content","hate_speech")):continue
    oa[r["message_id"]]=r
for multi in (True,False):
    for key,r in oa.items():
        p=oa.get(r["parent_id"])
        if not p or r["role"]!="assistant" or r["rank"]!=0 or p["lang"]!=r["lang"] or bool(p["parent_id"])!=multi:continue
        past=[]
        if multi:
            u=oa.get(p["parent_id"])
            v=oa.get(u["parent_id"]) if u else None
            if not v or v["parent_id"] or u["rank"]!=0 or len(u["text"]+v["text"])>800:continue
            past=[[v["text"],u["text"]]]
        add(p["text"],r["text"],r["lang"],"oasst2",key,past)
for key,r in oa.items():
    if r["role"]=="prompter" and r["parent_id"] is None:
        add("Correct this "+key,r["text"],r["lang"],"oasst2",key,restore=True)
    elif r["role"]=="assistant" and r["rank"]==0 and norm(r["text"]) not in seen:
        add("Correct this "+key,re.split(r"(?<=[.!?])\s",r["text"])[0],r["lang"],"oasst2",key,restore=True)
for r in batches("ru","940d9cc7c4b4b7a41201affd727e9056d9c605e5295b1a83cbbda7af9da70b51","source id conversation quality correctness overall_score instruct_following coherence error_free pii_leak"):
    if r["source"]!="attn-signs/russian-easy-instructions" or r["pii_leak"]!=0 or min(r[k] or 0 for k in "quality correctness overall_score instruct_following coherence error_free".split())<8:continue
    m=r["conversation"]
    if len(m)!=2 or [x["role"] for x in m]!=["user","assistant"]:continue
    q,a=[x["content"] for x in m]
    if re.search("предложени|фраз|перепиш|синоним|исправ|вежлив|перефраз|общени|слов[оа]|объясни|диалог|ответь|поговорк|письм|рассказ|друг[ау]|разговор|смысл|сократи|настроени",q,re.I):
        add(q,a,"ru","russian-easy-instructions",r["id"])
    elif len(q)>35 and rng.random()<.35:
        add("Исправление "+str(r["id"]),q,"ru","russian-easy-instructions",r["id"],restore=True)
    else:
        add("Исправление "+str(r["id"]),re.split(r"(?<=[.!?])\s",a)[0],"ru","russian-easy-instructions",r["id"],restore=True)
for i,r in enumerate(batches("deep","1d73aa6df52eeed3fe6995a0fb4d206ec13b1d0e708de122360e9e17f9f7e43f","prompt answer")):
    if re.search("общени|фраз|предложени|друг[ау]|разговор|синоним|вежлив|перефраз|ошибк|смысл|сократи|настроени",r["prompt"],re.I):
        add(r["prompt"],r["answer"],"ru","ru-instructions-deep",i)
for lang,places,days in [
    ("ru",["в парке","в кино","у озера","у дома","на площади","в кафе","в саду","у школы","на пляже","у фонтана","у музея","у метро"],["в понедельник","во вторник","в среду","в четверг","в пятницу","в субботу","в воскресенье"]),
    ("en",["at the park","at home","by the lake","by the gate","at the shop","at the cafe","in the garden","at school","on the beach","at the fountain","at the museum","at the station"],"Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split())]:
    for i in range(330):
        x,y=rng.sample(places,2)
        d,e=rng.sample(days,2)
        h,j=rng.sample(range(10,21),2)
        ru=lang=="ru"
        initial=f"Встречаемся {d} {x} в {h}:00." if ru else f"Let's meet {x} on {d} at {h}:00."
        changes=[(f"Переносим на {e.split()[-1]}.",f"Let's move it to {e}."),
                 (f"Лучше {y}, время прежнее.",f"Actually, let's meet {y} instead. Same time."),
                 (f"Давай лучше в {j}:00.",f"Make that {j}:00 instead.")]
        k=i%3
        question=changes[k][int(not ru)]+(" Когда и где встречаемся?" if ru else " When and where are we meeting?")
        when,where,hour=e if k==0 else d,y if k==1 else x,j if k==2 else h
        answer=f"{when.capitalize()} {where} в {hour}:00." if ru else f"On {when} {where} at {hour}:00."
        if norm(initial) in seen or norm(answer) in seen:continue
        seen.update((norm(initial),norm(answer)))
        pools[lang].append(dict(q=question,past=[[initial,"Хорошо." if ru else "Okay."]],a=answer,idx=i,lang=lang,skill="context",source="DK Works synthetic"))
print({k:Counter(x["skill"] for x in v) for k,v in pools.items()})
n=min(5000,len(pools["ru"]),int(len(pools["en"])*1.5))
allrows=[]
for lang,size in (("ru",n),("en",int(n/1.5))):
    rng.shuffle(pools[lang])
    allrows.extend(pools[lang][:size])
rng.shuffle(allrows)
for key,rows in [("validation",allrows[:64]),("test",allrows[64:192]),("train",allrows[192:])]:
    print(key,len(rows),Counter((r["lang"],r["skill"]) for r in rows))
    (data/(key+".jsonl")).write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows),"utf8")
