import os,sys,ctypes,threading,subprocess,shutil,time,traceback,json,math,random
from pathlib import Path
from training.power import active,Night
night=Night()
healthy=threading.Event()
healthy.set()
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.text import Text
from rich.progress_bar import ProgressBar
from rich.console import Group
from contextlib import redirect_stdout,redirect_stderr
os.environ.update(HF_HUB_DISABLE_PROGRESS_BARS="1",TRANSFORMERS_VERBOSITY="error")
console=Console(file=sys.stdout,highlight=False)
C=json.loads(Path("configs/foundation001.json").read_text("utf-8-sig"))
start=None
finish=None
halt=None
done=threading.Event()
phase="Загрузка Qwen 4B"
stats={}
report={"pid":os.getpid(),"config":C,"step":0,"checks":[]}
log=Path("logs/foundation001-night")
log.mkdir(exist_ok=True)
events=(log/"metrics.jsonl").open("a",encoding="utf8",buffering=1)
def record(**v):
    print(json.dumps(dict(time=time.time(),**v),ensure_ascii=False),file=events)
def elapsed():
    return (finish or active())-start if start else 0
def clock(s):
    s=int(max(0,s))
    return f"{s//3600:02}:{s//60%60:02}:{s%60:02}"
def metric(x):
    return "—" if x is None else f"{x:.5f}"
def panel():
    t=min(C["seconds"],elapsed())
    gpu=stats.get("gpu","GPU: —     VRAM: —     Температура: —")
    return Panel(Group(Text(phase,style="bold cyan"),Text(f"Шкала обучения: {100*t/C['seconds']:.2f}% / 100%     Шаг {report['step']}"),
            ProgressBar(total=C["seconds"],completed=t,width=54),
            Text("Loss: "+metric(report.get("loss"))+"     Validation Loss: "+metric(report.get("validation"))),
            Text("Лучший Validation Loss: "+metric(report.get("best"))),
            Text(f"Прошло: {clock(t)}     Осталось до лимита: {clock(C['seconds']-t)}"),
            Text(gpu)),title="KERLEN — FOUNDATION TRAINING 001",border_style="bright_cyan",padding=(1,2))
def sensors():
    global halt
    line=subprocess.check_output(["nvidia-smi","-i","0","--query-gpu=temperature.gpu,utilization.gpu,memory.used,memory.total","--format=csv,noheader,nounits"],creationflags=subprocess.CREATE_NO_WINDOW,timeout=6,text=True)
    temp,util,used,total=map(int,line.strip().split(","))
    free=shutil.disk_usage(".").free/2**30
    stats["gpu"]=f"GPU: {util}%    VRAM: {used/1024:.2f}/{total/1024:.2f} GiB    Температура: {temp}°C"
    record(active=elapsed(),temp=temp,util=util,used_MiB=used,free_GiB=free)
    if temp>=C["stop_c"]:halt="Перегрев"
    if free<C["disk_gib"]:halt="Недостаточно места"
def monitor(live):
    global halt
    failures=0
    while not done.is_set():
        try:
            sensors()
            healthy.set()
            failures=0
            live.update(panel(),refresh=True)
        except Exception:
            healthy.clear()
            failures+=1
            traceback.print_exc()
            if failures>=12:
                halt="Ошибка контроля GPU"
                healthy.set()
                return
        done.wait(2)
class Stop(Exception):pass
def guard():
    healthy.wait()
    if halt:raise Stop(halt)
    if elapsed()>=C["seconds"]:raise Stop("Лимит 10 часов")
def train():
    global start,finish,phase
    from training.foundation_core import dataset,setup,step,validate,CK,OUT,torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    import shutil
    rows=dataset()
    report["mix"]=json.loads(Path("reports/hf-mix.json").read_text())
    report["trained_tokens"]={k:0 for k in ("ru","en","math","context")}
    report["sizes"]={s:len(r) for s,r in rows.items()}
    CK.mkdir(parents=True,exist_ok=False)
    OUT.mkdir(parents=True,exist_ok=False)
    guard()
    m,p,params,opt=setup()
    def save(name,full=False):
        target=(CK if full else OUT)/name
        temp=target.with_name(name+".writing")
        temp.mkdir()
        m.save_pretrained(temp,safe_serialization=True)
        shutil.copyfile("models/base/Qwen3.5-4B-Base/LICENSE",temp/"LICENSE")
        if full:
            torch.save(dict(opt=opt.state_dict(),cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state(),
                step=report["step"],elapsed=elapsed(),config=C),temp/"state.pt")
        (temp/"metrics.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),"utf8")
        shutil.copyfile("docs/hf001/NOTICE.md",temp/"DATA-NOTICE.md")
        temp.rename(target)
        record(saved=str(target))
        return target
    phase="Исходная проверка · 85 примеров"
    baseline=validate(m,p,rows["validation"],guard)
    report.update(baseline=baseline,validation=baseline["all"],best=baseline["all"],best_step=0)
    record(baseline=baseline)
    best=save("baseline")
    start=active()
    report["started"]=time.strftime("%Y-%m-%d %H:%M:%S")
    next_save=C["save_seconds"]
    stale=0
    worse=0
    prev_eval=0
    def periodic():
        nonlocal next_save
        guard()
        if elapsed()>=next_save:
            save(f"minute-{next_save//60:04}",True)
            next_save+=C["save_seconds"]
    def evaluate():
        global phase
        nonlocal best,stale,worse,prev_eval
        phase="Проверка на отложенных данных"
        scores=validate(m,p,rows["validation"],periodic)
        score=scores["all"]
        prev_eval=report["step"]
        report.update(validation=score)
        report["checks"].append(dict(step=prev_eval,scores=scores))
        record(step=prev_eval,scores=scores)
        drift=[k for k in ("ru","en","math","context","image","video") if scores[k]>baseline[k]*1.35+0.35]
        worse=worse+1 if len(drift)>=2 or score>report["best"]*1.25+0.05 else 0
        if score<report["best"] and len(drift)<2:
            stale=0 if score<report["best"]-0.002 else stale+1
            report.update(best=score,best_step=prev_eval)
            best=save(f"candidate-{prev_eval}")
        else:stale+=1
        if worse>=2:raise Stop("Ухудшение контрольных показателей")
        if stale>=C["patience"]:raise Stop("Validation loss перестал улучшаться")
    try:
        epoch=0
        while True:
            batch=rows["train"].copy()
            random.Random(C["seed"]+epoch).shuffle(batch)
            buckets={k:[] for k in report["trained_tokens"]}
            for r in batch:buckets[r["skill"]].append(r)
            batch=[]
            used={k:0 for k in buckets}
            while buckets:
                k=min(buckets,key=lambda k:used[k]/report["mix"]["tokens"][k])
                r=buckets[k].pop()
                batch.append(r)
                used[k]+=r["nt"]
                if not buckets[k]:del buckets[k]
            epoch+=1
            for i in range(0,len(batch),C["accum"]):
                periodic()
                phase=f"Обучение · эпоха {epoch} · QLoRA NF4 / BF16"
                n=report["step"]+1
                lr=C["lr"]*min(n/12,1.)/math.sqrt(max(1,n/180))
                opt.param_groups[0]["lr"]=lr
                x,nt,grad=step(m,p,params,opt,batch[i:i+C["accum"]],n,guard)
                for r in batch[i:i+C["accum"]]:report["trained_tokens"][r["skill"]]+=r["nt"]
                report.update(step=n,loss=x/nt,epoch=epoch)
                record(step=n,loss=x/nt,tokens=nt,grad=grad,lr=lr,seconds=elapsed(),peak_MiB=torch.cuda.max_memory_allocated()/2**20)
                if n==1:
                    if not grad>0:raise Stop("Нулевой градиент")
                    save("first",True)
                    night.begin()
                    (log/"started.json").write_text(json.dumps(report),encoding="utf8")
                if n%8==0:torch.cuda.empty_cache()
                if n==20:save("early",True)
                if n==80 or n%C["validate_steps"]==0:evaluate()
    except Stop as exc:
        report["stop"]=str(exc)
    except Exception as exc:
        traceback.print_exc()
        report["stop"]=str(exc)
        report["failure"]=True
    finally:
        finish=active()
        report["elapsed"]=elapsed()
        report["selected"]=str(best)
        phase="Сохранение результатов"
        if shutil.disk_usage(".").free>2**30:
            shutil.copytree(best,OUT/"best")
            if not report.get("failure"):
                save("final",True)
    if not halt and not report.get("failure"):
        phase="Итоговый тест лучшего адаптера"
        set_peft_model_state_dict(m,load_file(str(best/"adapter_model.safetensors")))
        def safe():
            if halt:raise Stop(halt)
        report["test"]=validate(m,p,rows["test"],safe)
        from training.runtime import generate
        from inference.dialogue import SYSTEM,turn
        m.eval()
        m.config.use_cache=True
        safe()
        report["media"]=[]
        import training.data
        for row in training.data.read("datasets/eval/baseline.jsonl"):
            if row["kind"] not in ("image","video","document"):continue
            safe()
            result=generate(m,p,row,C,24)
            report["media"].append(dict(expected=row["a"],kind=row["kind"],result=result))
        report["identity"]=generate(m,p,{"q":SYSTEM+turn("Как тебя зовут и кто тебя сделал?")},C,48)

def main():
    global phase,finish
    kernel=ctypes.windll.kernel32
    kernel.SetConsoleTitleW("KERLEN — FOUNDATION TRAINING 001")
    with (log/"technical.log").open("a",encoding="utf8",buffering=1) as tech, redirect_stdout(tech),redirect_stderr(tech):
        with Live(panel(),console=console,auto_refresh=False,redirect_stdout=False,redirect_stderr=False) as live:
            try:
                if not kernel.SetThreadExecutionState(0x80000001):
                    raise RuntimeError("Не удалось запретить автоматический сон")
                sensors()
                guard()
                t=threading.Thread(target=monitor,args=(live,),daemon=True)
                t.start()
                train()
            except BaseException as exc:
                traceback.print_exc()
                report["error"]=repr(exc)
            finally:
                done.set()
                if "t" in locals():t.join(8)
                kernel.SetThreadExecutionState(0x80000000)
                finish=finish or active()
                report["end"]=time.strftime("%Y-%m-%d %H:%M:%S")
                report["elapsed"]=elapsed()
                phase="Остановлено · "+str(report.get("error",report.get("stop","завершено")))[:90]
                out=Path("reports/foundation001-night.json")
                out.write_text(json.dumps(report,indent=2,ensure_ascii=False),"utf8")
                Path("reports/foundation001-night.md").write_text(
                    "# KERLEN — FOUNDATION TRAINING 001\n\n"+phase+
                    f"\n\nВремя {clock(elapsed())}, шагов {report['step']}. Последний train loss {metric(report.get('loss'))}. "
                    f"Лучший validation loss {metric(report.get('best'))} на шаге {report.get('best_step','—')}. "
                    f"Test loss {metric(report.get('test',{}).get('all'))}.\n\n"
                    "Ответ на вопрос об имени и разработчике\n\n"+report.get("identity",{}).get("answer","Не измерено")+
                    "\n\nKerlen Foundation Dataset 001 · HF. Состав в hf-mix.json. Проверки оценивают только представленные навыки. Детали в foundation001-night.json.","utf8")
                live.update(panel(),refresh=True)
    console.print("Отчёт сохранён в reports/foundation001-night.md")
if __name__=="__main__":
    main()
    if not report.get("error") and not report.get("failure"):night.finish()

