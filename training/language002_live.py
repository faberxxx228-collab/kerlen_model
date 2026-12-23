import json,time,sys,ctypes,psutil
from pathlib import Path
from rich.live import Live
from rich.panel import Panel
from rich.text import Text
from rich.console import Group
from rich.progress_bar import ProgressBar

ctypes.windll.kernel32.SetConsoleTitleW("Kerlen | Language 002")
path=Path("reports")/sys.argv[1]
def metric(x):
    return "—" if x is None else f"{x:.5f}"
def clock(n):
    n=int(n)
    return f"{n//3600:02}:{n//60%60:02}:{n%60:02}"
with Live(refresh_per_second=2) as live:
    while True:
        try:s=json.loads((path/"status.json").read_bytes())
        except PermissionError:
            time.sleep(1)
            continue
        step,total=s["step"],s.get("total",1018)
        alive=psutil.pid_exists(s["pid"])
        phase=s["phase"] if alive or s.get("done") else "Процесс остановлен"
        age=max(0,time.time()-(path/"status.json").stat().st_mtime)
        live.update(Panel(Group(
            Text(phase+"   ·   PID "+str(s["pid"]),style="bold cyan"),
            Text(f"Проход: {step/total:.2%}   ·   шаг {step} / {total}   ·   примеров {s.get('examples',0)}"),
            ProgressBar(total=total,completed=step),
            Text("Loss: "+metric(s.get("loss"))+"   Validation: "+metric(s.get("validation"))+"   Лучший: "+metric(s.get("best"))),
            Text(f"Прошло: {clock(s['elapsed'])}   До лимита: {clock(max(0,36000-s['elapsed']))}"),
            Text(f"GPU: {s.get('gpu')}%   VRAM: {s.get('vram',0)/1024:.2f} / 16 GiB   {s.get('temp')} °C"),
            Text(f"Данные обновлены {age:.0f} с назад. Закрытие панели не прерывает обучение."),
            Text(str(s.get("error",path)))),title="KERLEN  ·  LANGUAGE 002",border_style="cyan"),refresh=True)
        if not alive or s.get("done"):break
        time.sleep(1)
