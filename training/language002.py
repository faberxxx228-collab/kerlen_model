"""Standalone offline Language 002 run, selected by validation only."""
import os,sys,time,json,math,shutil,subprocess,ctypes,traceback,gc
from pathlib import Path
os.environ.update(HF_HUB_DISABLE_PROGRESS_BARS="1",TRANSFORMERS_VERBOSITY="error")
from training.power import active
from evaluation.classroom import BASE
from evaluation.language002 import compare, report, tasks
from training.foundation_core import C,load,torch,validate,step
from peft import PeftModel
from peft.utils.save_and_load import set_peft_model_state_dict
from safetensors.torch import load_file

name=sys.argv[1]
if not name.startswith("language002-") or not name.replace("-","").isalnum():raise ValueError(name)
folder=Path("reports")/name
out=Path("models/kerlen")/name
ck=Path("checkpoints")/name
for d in (folder,out,ck):d.mkdir(exist_ok=False)
stats=dict(pid=os.getpid(),step=0,phase="Подготовка",started=time.time(),source=str(BASE))
events=(folder/"events.jsonl").open("x",encoding="utf8",buffering=1)
start=active()
sensor=-10
def emit(**v):
    stats.update(v,elapsed=active()-start)
    temp=folder/"status.tmp"
    temp.write_text(json.dumps(stats,ensure_ascii=False,indent=2),"utf8")
    for i in range(10):
        try:
            temp.replace(folder/"status.json")
            break
        except PermissionError:time.sleep(.12)
    print(json.dumps(stats,ensure_ascii=False),file=events)
def guard():
    global sensor
    if active()-sensor<3:return
    for attempt in range(4):
        try:
            temp,util,mem=map(int,subprocess.check_output(["nvidia-smi","-i","0","--query-gpu=temperature.gpu,utilization.gpu,memory.used","--format=csv,noheader,nounits"],creationflags=subprocess.CREATE_NO_WINDOW,timeout=5).split(b","))
            break
        except Exception:
            if attempt==3:raise
            time.sleep(2)
    sensor=active()
    stats.update(temp=temp,gpu=util,vram=mem)
    if temp>=85 or shutil.disk_usage(".").free<6*2**30:raise RuntimeError("Temperature or disk guard")
    if sensor-start>36000:raise TimeoutError("10h safety limit")
    emit()
def train():
    guard()
    tasks()
    torch.manual_seed(222)
    data={}
    seen=set()
    for part in ("train","validation","test"):
        path=Path("datasets/language002")/(part+".jsonl")
        shutil.copyfile(path,folder/path.name)
        data[part]=[json.loads(s) for s in path.read_text("utf8").splitlines()]
        for r in data[part]:
            key=(r["source"],r["lang"],r["idx"])
            if key in seen:raise ValueError("Repeated source")
            seen.add(key)
    rows=data["train"]
    emit(total=math.ceil(len(rows)/8),phase="Загрузка адаптера")
    m,p=load(C,verbose=False)
    m.requires_grad_(False)
    m.config.use_cache=False
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    m=PeftModel.from_pretrained(m,str(BASE),is_trainable=True,local_files_only=True)
    params=[x for k,x in m.named_parameters() if x.requires_grad]
    if not params or not torch.cuda.is_bf16_supported() or any("lora_" not in k or ".language_model." not in k for k,x in m.named_parameters() if x.requires_grad):
        raise RuntimeError("Adapter parameters")
    opt=torch.optim.AdamW(params,lr=1e-5)
    def save(path,full=False):
        guard()
        tmp=path.with_suffix(".writing")
        tmp.mkdir()
        m.save_pretrained(tmp,safe_serialization=True)
        shutil.copyfile("models/base/Qwen3.5-4B-Base/LICENSE",tmp/"LICENSE")
        shutil.copyfile("docs/hf001/NOTICE.md",tmp/"DATA-NOTICE.md")
        if full:
            torch.save(dict(opt=opt.state_dict(),cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state(),step=stats["step"],config=C),tmp/"state.pt")
        tmp.rename(path)
        return path
    emit(phase="Исходная проверка")
    base=validate(m,p,data["validation"],guard)
    best=float("inf")
    selected=None
    stale=0
    reason="Один проход"
    emit(phase="Обучение",baseline=base,validation=base["all"])
    last=active()
    for i in range(0,len(rows),8):
        if active()-start>=32400:
            reason="Резерв времени для тестов"
            break
        n=i//8+1
        lr=1e-5*min(1,n/20)*(.2+.8*(1+math.cos(math.pi*i/len(rows)))/2)
        opt.param_groups[0]["lr"]=lr
        batch=rows[i:i+8]
        loss,nt,grad=step(m,p,params,opt,batch,n,guard)
        if not math.isfinite(grad) or grad<=0:raise ValueError("Invalid gradient")
        emit(step=n,loss=loss/nt,lr=lr,grad=grad,examples=i+len(batch),phase="Обучение")
        if n==1 or active()-last>=1800:
            save(ck/f"step-{n}",True)
            last=active()
            emit(checkpoint=n)
        if n%100==0 or n==stats["total"] or n==40:
            emit(phase="Валидация")
            val=validate(m,p,data["validation"],guard)
            score=val["all"]
            if score<best:
                selected=save(out/f"step-{n}")
                best=score
                stale=0
            else:stale+=1
            emit(validation=score,details=val,best=best,selected=str(selected))
            if stale>=4 or score>base["all"]*1.25+.05:
                reason="Остановка по validation loss"
                break
    if not stats["step"]:raise RuntimeError("No training")
    final=save(ck/"final",True)
    if not selected:selected=final
    emit(reason=reason,phase="Сравнение с Foundation",selected=str(selected))
    del opt,params,m
    gc.collect()
    torch.cuda.empty_cache()
    sides=[]
    for label,adapter in [("before",BASE),("after",selected)]:
        guard()
        m,p=load(C,str(adapter),verbose=False)
        metrics=validate(m,p,data["test"],guard)
        emit(**{label:metrics},phase="Генерация "+label)
        sides.append(compare(m,p,data["test"],C,guard,folder,label))
        del m,p
        gc.collect()
        torch.cuda.empty_cache()
    report(folder,*sides,stats)
    emit(phase="Завершено",done=True)
try:
    if not ctypes.windll.kernel32.SetThreadExecutionState(0x80000001):raise OSError("sleep guard")
    train()
except BaseException as e:
    traceback.print_exc()
    emit(phase="Ошибка",error=str(e),done=True)
    raise
finally:
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
