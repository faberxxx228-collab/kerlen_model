"""Build the paired pilot report from classroom transcripts and teacher grades."""
import json, sys
from pathlib import Path
from evaluation.classroom import ROOT, BASE, follow

def read(path):
    return json.loads(path.read_bytes())

def build(before,after):
    a,b=[read(ROOT/(key+".probe")) for key in (before[0],after[0])]
    assert [(x["q"],x["expected"]) for x in a]==[(x["q"],x["expected"]) for x in b]
    lines=["# Kerlen · проверка пилота Language 001","",
           "Автокоррекция и поиск отключены. Обе версии отвечали на одинаковые вопросы с чистой историей между заданиями. Внутри задания история сохранялась.",
           "", "| Проверка | Foundation | После QLoRA |","|---|---:|---:|"]
    for lang,part in [("RU",slice(0,6)),("EN",slice(6,12))]:
        scores=[sum(x["a"]==x["expected"] and not x["truncated"] for x in rows[part]) for rows in (a,b)]
        lines.append(f"| Точные исправления {lang} | {scores[0]}/6 | {scores[1]}/6 |")
    for n,ids in enumerate(zip(before,after),3):
        states=[read(ROOT/(key+".json")) for key in ids]
        assert Path(states[0]["adapter"])==BASE
        adapter=Path(states[1]["adapter"])
        prompts=[[(r["skill"],[x["q"] for x in r["turns"]]) for r in state["answers"]] for state in states]
        assert prompts[0]==prompts[1]
        scores=[]
        for key,state in zip(ids,states):
            review=read(ROOT/(key+"-review.json"))
            follow(state,review)
            scores.append(sum(g[0] for g in review["grades"]))
        lines.append(f"| Урок {n} ({', '.join(ids)}) | {scores[0]}/14 | {scores[1]}/14 |")
    metrics=[json.loads(line) for line in (adapter.parent/"metrics.jsonl").read_text().splitlines()]
    lines+=["",f"Кандидат `{adapter}`. Validation loss на 6 примерах снизился с {metrics[0]['validation']['all']:.5f} до {metrics[-1]['validation']['all']:.5f}. Четыре шага по четыре примера из 18. Оценка ChatGPT субъективна, строгая сверка строки может отклонять допустимые варианты. Выборка мала для вывода о росте качества.","","## Новые фразы","", "| Эталон | До | После |","|---|---|---|"]
    for x,y in zip(a,b):
        lines.append(f'| {x["expected"]} | {x["a"]} | {y["a"]} |')
    Path("reports/language001.md").write_text("\n".join(lines),"utf8")

if __name__=="__main__":
    build(["c0a65c48438b",sys.argv[1]],["2476c13113f3",sys.argv[2]])
