import ctypes, json, os, sys, time
from pathlib import Path
import psutil

log = Path("logs/foundation001-night")
info = json.loads((log/"started.json").read_bytes())
pid = info["pid"]
budget = info["config"]["seconds"]
k = ctypes.windll.kernel32
k.SetConsoleTitleW("KERLEN | LIVE | Foundation 001")
handle = k.GetStdHandle(-11)
mode = ctypes.c_uint()
vt = k.GetConsoleMode(handle, ctypes.byref(mode)) and k.SetConsoleMode(handle, mode.value | 4)
def clock(seconds):
    n = max(0,int(seconds))
    return f"{n//3600:02}:{n//60%60:02}:{n%60:02}"
def show(lines):
    if vt:
        sys.stdout.write("\033[H"+"\n".join("\033[2K"+line for line in lines)+"\033[J")
    else:
        k.SetConsoleCursorPosition(handle,0)
        sys.stdout.write("\n".join(line.ljust(72) for line in lines))
    sys.stdout.flush()
if vt:print("\033[2J",end="")
v=info["validation"]
step=0
last=None
seconds=0
start=time.mktime(time.strptime(info["started"],"%Y-%m-%d %H:%M:%S"))
gpu="—"
ready=False
with (log/"metrics.jsonl").open(encoding="utf-8") as f:
    while True:
        while True:
            pos=f.tell()
            line=f.readline()
            if not line.endswith("\n"):
                f.seek(pos)
                break
            r=json.loads(line)
            if "baseline" in r:start=r["time"]
            if "scores" in r:v=r["scores"]["all"]
            if "loss" in r:step,loss=r["step"],r["loss"]
            if "temp" in r:
                gpu=f"GPU: {r['util']}%    VRAM: {r['used_MiB']/1024:.2f} / 16 GiB    Температура: {r['temp']} °C"
            seconds=r.get("active",r.get("seconds",seconds))
            last=r["time"]
        now=time.time()
        running=psutil.pid_exists(pid)
        elapsed=seconds
        ratio=min(1,elapsed/budget)
        blocks=int(50*ratio)
        state="Процесс завершён" if not running else ("Нет свежих метрик" if now-last>20 else "Обучение")
        lines=["","  KERLEN — FOUNDATION TRAINING 001    |    LIVE","",
            f"  {state}    ·    Шаг {step}    ·    PID {pid}","",
            "  ["+"█"*blocks+"░"*(50-blocks)+f"]  {ratio:.2%}","",
            f"  Loss: {loss:.5f}          Validation Loss: {v:.5f}" if step else "  Ожидание шага",
            f"  Прошло: {clock(elapsed)}       До лимита: {clock(budget-elapsed)}","",
            "  "+gpu,"", "  Последние данные: "+time.strftime("%H:%M:%S",time.localtime(last)),
            "  Закрытие этой панели не прерывает обучение.",""]
        show(lines)
        if not ready:
            (log/"display-ready.txt").write_text(str(os.getpid())+" tty="+str(sys.stdout.isatty())+" vt="+str(vt))
            ready=True
        if not running:break
        time.sleep(1)
