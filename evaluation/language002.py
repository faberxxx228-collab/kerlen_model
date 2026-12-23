"""Paired offline evaluation. Never feed expected answers to generation."""
import json,re
from pathlib import Path
from evaluation.classroom import ROOT,follow
from inference.dialogue import SYSTEM,turn,exchange

def tasks():
    key="880187879461"
    _,lesson,_=follow(*(json.loads((ROOT/(key+x)).read_bytes()) for x in (".json","-review.json")))
    return lesson

def compare(m,p,rows,c,guard,folder,label):
    from training.runtime import generate
    probes=[
        ("Я не отменял заказ, только перенёс. Заказ отменён? Только да или нет.","нет"),
        ("Лена ещё не вышла. Она уже в пути? Да или нет.","нет"),
        ("I almost missed my flight. Did I catch it? Answer yes or no.","yes"),
        ("I'm not against joining. Am I opposed? Yes or no.","no"),
        ("Исправь только ошибки: Я непойду на кнцерт в пятнецу.","Я не пойду на концерт в пятницу."),
        ("Исправь только ошибки: Я ни атменял встречу, я её перенёс.","Я не отменял встречу, я её перенёс."),
        ("Исправь только ошибки: Мы пазваним тебе вечиром.","Мы позвоним тебе вечером."),
        ("Correct spelling only: I didnt recive your mesage.","I didn't receive your message."),
        ("Correct spelling only: She wont arive untill Monday.","She won't arrive until Monday."),
        ("Correct spelling only: We alredy bought teh ticktes.","We already bought the tickets.")]
    cases=[(k,qs,None) for k,*qs in tasks()]
    cases.extend(("fresh",[q],a) for q,a in probes)
    cases.extend(("heldout",[r["q"]],r["a"]) for r in rows if r["skill"]=="typo")
    def norm(s):
        return re.sub(r"[^a-zа-я0-9]","",s.casefold().replace("ё","е"))
    m.eval()
    out=[]
    with (folder/(label+".jsonl")).open("x",encoding="utf8",buffering=1) as f:
        for skill,qs,expected in cases:
            history=""
            turns=[]
            for q in qs:
                guard()
                result=generate(m,p,{"q":SYSTEM+history+turn(q)},dict(c,context=4096),160)
                a=result["answer"]
                history+=exchange(q,a)
                turns.append(dict(q=q,reading=q,a=a,truncated=result["truncated"]))
            item=dict(skill=skill,turns=turns,expected=expected)
            if expected:item["match"]=not result["truncated"] and norm(a)==norm(expected)
            out.append(item)
            print(json.dumps(item,ensure_ascii=False),file=f)
    return out

def report(folder,old,new,stats):
    assert [x["expected"] for x in old]==[x["expected"] for x in new]
    lines=["# Kerlen Language 002","","Исходный адаптер Foundation и выбранный чекпоинт. Автокоррекция и веб-поиск отключены. Сравнение строк без учёта регистра, пробелов, пунктуации и различия е/ё. Это не оценка смысла.","",
        "| Проверка | До | После |","|---|---:|---:|"]
    for skill in ("fresh","heldout"):
        a,b=[[r["match"] for r in side if r["skill"]==skill] for side in (old,new)]
        lines.append(f"| {skill} | {sum(a)}/{len(a)} | {sum(b)}/{len(b)} |")
    for k in ("all","dialog","typo","context"):
        lines.append(f"| Test loss {k} | {stats['before'][k]:.5f} | {stats['after'][k]:.5f} |")
    lines+=["",f"Шагов {stats['step']}. Выбран {stats['selected']}. Причина завершения — {stats['reason']}.","","## Урок 6 и новые задания"]
    for a,b in zip(old[:17],new[:17]):
        for left,right in zip(a["turns"],b["turns"]):
            lines+=["","**"+left["q"]+"**","","До — "+left["a"],"","После — "+right["a"]]
    (folder/"comparison.md").write_text("\n".join(lines),"utf8")
