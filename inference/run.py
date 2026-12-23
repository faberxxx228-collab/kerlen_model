"""Local console for Kerlen. No question opens a persistent session."""
import argparse
import json
import os
import sys
import time
import subprocess
from pathlib import Path
from contextlib import nullcontext

import re
from inference.language import interpret, wants_code
from inference.output import CODE, code_prompt, save, blocks
from inference.routing import query, UNSURE
from inference.commands import request, HELP, clean
from inference.dialogue import SYSTEM, exchange, turn
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.padding import Padding
from rich.text import Text

for stream in (sys.stdout, sys.stderr):
    if not stream.isatty() and hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8")

ui = Console(highlight=False)
errors = Console(stderr=True, highlight=False)


def header(name, mode):
    ui.print()
    ui.print(f"  [bold bright_cyan]KERLEN[/]   [dim]DK Works  ·  {name}  ·  Локальная модель  ·  /web {mode}[/]")
    ui.print("  [dim]/photo   /video   /web   /sources   /save   /url   /help   /clear   /exit[/]")
    ui.rule(style="dim cyan")
    ui.print()


def render(answer):
    return Padding(Markdown(answer.strip()) if answer.strip() else
                   Text("Пустой ответ. Попробуйте задать вопрос иначе.", style="dim"), (0, 2))


def main():
    p = argparse.ArgumentParser(description="Kerlen — локальный чат")
    p.add_argument("question", nargs="?", help="Без вопроса откроется чат")
    p.add_argument("--model", choices=["4B"], default="4B")
    p.add_argument("--adapter")
    p.add_argument("--file")
    p.add_argument("--video", action="store_true")
    p.add_argument("--chat", action="store_true")
    p.add_argument("--tokens", type=int)
    p.add_argument("--config", default="configs/smoke.json")
    p.add_argument("--json", action="store_true", help="Ответ и метрики для скриптов")
    a = p.parse_args()
    interactive = a.question is None
    system = SYSTEM
    if interactive and (a.json or a.file):
        p.error("--json и --file требуют вопроса")
    if a.video and not a.file:
        p.error("Укажите файл видео через --file")
    if a.tokens is not None and a.tokens < 1:
        p.error("--tokens должно быть положительным")

    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    os.environ["TRANSFORMERS_VERBOSITY"] = "error"
    mode = "auto"
    previous = []
    retry = None
    if interactive:
        header(a.model, mode)
    status = ui.is_terminal and not a.json
    with ui.status("Загрузка модели…", spinner="dots", spinner_style="cyan") if status else nullcontext():
        from training.runtime import config, generate, load
        from transformers import TextStreamer
        c = config(a.config)
        if a.config == "configs/smoke.json":
            c["context"] = 12288
        limit = a.tokens or min(4096, c["context"]//2)
        if limit >= c["context"]:
            p.error("Лимит ответа должен быть меньше контекста")
        if a.adapter == "foundation":
            best = Path("models/kerlen/foundation001-night/best")
            a.adapter = str(best) if (best/"adapter_model.safetensors").exists() else None
        model, proc = load(c, a.adapter, verbose=False)
    class RepeatedAnswer(Exception):
        pass

    class Progress:
        def __init__(self, live, preview=None):
            self.live = live
            self.preview = preview
            self.start = time.monotonic()
            self.count = 0
            self.prompt = True
            self.tail = []

        def put(self, value):
            if self.preview:
                self.preview.put(value)
            if self.prompt:
                self.prompt = False
                return
            self.count += value.numel()
            self.tail = (self.tail + value.reshape(-1).tolist())[-512:]
            if self.count >= 96 and self.count % 4 == 0:
                for size in range(24, len(self.tail)//4 + 1):
                    if self.tail[-4*size:] == self.tail[-size:]*4:
                        raise RepeatedAnswer
            if self.live and not self.preview:
                seconds = int(time.monotonic() - self.start)
                self.live.update(Text(
                    f"  Генерация · {self.count} ток. · {seconds} с · Ctrl+C остановить ответ",
                    style="cyan"))

        def end(self):
            if self.preview:
                self.preview.end()
            self.prompt = True

    class Preview(TextStreamer):
        def __init__(self, live):
            super().__init__(proc.tokenizer, skip_prompt=True, skip_special_tokens=True)
            self.live = live
            self.answer = ""

        def on_finalized_text(self, text, stream_end=False):
            self.answer += text
            if self.answer.strip():
                self.live.update(render(self.answer[-1800:]))

    history = []
    last_reply = last_question = ""
    last_media = False
    while True:
        continuing=False
        if interactive:
            fallback = retry is not None
            q = retry if fallback else ui.input("[bold bright_cyan]  Вы  › [/]").strip()
            retry = None
            if q.lower() in ("/web", "/web auto","/web off","/web on"):
                if " " in q:mode=q.lower().split()[1]
                ui.print(Text(f"  Поиск: {mode}   ·   /web auto | on | off"))
                continue
            if q.lower().split()[:1]==["/save"]:
                try:
                    path=save(last_reply,q[5:].strip())
                    ui.print(Text(f"  Сохранено: {path}",style="green"))
                except FileExistsError:
                    ui.print("  Файл уже существует. Выберите другое имя.")
                except (ValueError,OSError) as exc:
                    ui.print(Text(str(exc),style="yellow"))
                continue
            if q.lower()=="/sources":
                if not previous:ui.print("  В последнем ответе нет внешних источников.")
                for i,u in enumerate(previous,1):ui.print(Text(f"  [{i}] {u}",style="cyan"))
                continue
            if mode=="off" and q.lower().split()[:1] in (["/web"],["/url"]):
                ui.print("  Сеть отключена. Для включения введите /web auto.")
                continue
            if q.lower() in ("/exit", "exit", "выход"):
                return
            if q.lower() == "/clear":
                history.clear()
                last_reply=""
                previous=[]
                if ui.is_terminal:
                    ui.clear()
                header(a.model, mode)
                continue
            if not q:
                continue
            if q.lower() == "/help":
                ui.print(Text(HELP))
                continue
            if q.lower()=="/continue":
                if not last_reply or not history or previous or last_media:
                    ui.print("  Продолжение доступно для последнего локального текстового ответа.")
                    continue
                continuing=True
                q=last_question
            search = "" if continuing else query(q,mode,fallback)
            command = "/web "+search if search else q
            previous=[]
            try:
                if command.lower().startswith("/web "):
                    ui.print(Text("  Поиск  ·  "+command[5:],style="cyan"))
                with ui.status("Чтение источников…") if status and command.lower().startswith(("/web ","/url ")) else nullcontext():
                    question, row, sources = request(command)
                if sources:
                    ui.print(Text(f"  Прочитано страниц: {len(sources)}",style="dim"))
            except (ValueError, OSError, TimeoutError, subprocess.TimeoutExpired) as exc:
                ui.print(Text(str(exc), style="yellow"))
                continue
        else:
            question, row, sources = clean(a.question), {}, []
            if a.file:
                row.update(file=Path(a.file).resolve(),kind="video" if a.video else "image")
        summary=row.pop("verified_summary",None)
        if not sources and not continuing and (interactive or a.chat or a.adapter):
            reading = interpret(question)
            if reading != question and interactive:
                ui.print(Text("  Понял как: " + reading,style="dim"))
            question=reading
        coding=not sources and "file" not in row and wants_code(question,CODE)
        initial=limit if a.tokens else min(limit,2048 if coding else 1024 if sources else 768)
        c["auto_limit"]=limit
        formatted = interactive or a.chat or a.adapter
        if formatted:
            body = ("{{MEDIA}}" if "file" in row else "") + question
            prompt = turn(code_prompt(body) if coding else body)
            if continuing:
                prompt += clean(last_reply)
            budget = c["context"] - limit
            if "file" in row:
                budget -= 1152
            if len(proc.tokenizer.encode(system + prompt)) > budget:
                if not interactive:raise ValueError("Запрос превышает лимит контекста.")
                ui.print("  [yellow]Слишком длинный запрос. Сократите текст.[/]")
                continue
            context = [] if sources else history[:-1] if continuing else history.copy()
            while context and len(proc.tokenizer.encode(system + "".join(context) + prompt)) > budget:
                context.pop(0)
            row["q"] = system + "".join(context) + prompt
        else:
            row["q"] = question
        can_retry = not continuing and not coding and interactive and not fallback and not sources and bool(query(q,mode,True))
        if interactive and not can_retry:
            ui.print("\n  [bold bright_green]Kerlen[/]")
        preview = Live(Text("  Думаю…", style="dim"), console=ui, transient=True,
                       refresh_per_second=8) if status else nullcontext()
        try:
            with preview as live:
                stream = None
                if live:
                    stream = None if can_retry or sources else Preview(live)
                    if interactive and not coding:
                        stream = Progress(live, stream)
                result = {"answer":summary} if summary else generate(model, proc, row, c, initial, chat=False,
                                  streamer=stream)
        except RepeatedAnswer:
            ui.print("  Ответ остановлен из-за повторов. Попробуйте уточнить вопрос.")
            continue
        except KeyboardInterrupt:
            if not interactive:
                raise
            ui.print("  Ответ остановлен. История сохранена.")
            continue
        except (ValueError, OSError, IndexError, RuntimeError) as exc:
            if not interactive:raise
            ui.print(Text(f"Не удалось обработать запрос: {exc}",style="yellow"))
            continue
        reply = result["answer"]
        if can_retry and UNSURE.search(reply):
            retry=q
            continue
        if can_retry:ui.print("\n  [bold bright_green]Kerlen[/]")
        if sources:
            reply=re.sub(r"https?://\S+","",reply)
            reply=re.sub(r"\[(\d+)\]",lambda m:m[0] if 1<=int(m[1])<=len(sources) else "",reply)
        if continuing:
            reply=last_reply+reply
            history.pop()
        last_media="file" in row
        last_question=question
        last_reply=reply
        previous=sources
        if a.json:
            print(json.dumps(result, ensure_ascii=False))
        else:
            if ui.is_terminal or sources:
                ui.print(Text(reply) if sources else render(reply))
            else:
                with ui.capture() as output:
                    ui.print(Markdown(reply.strip()))
                print("\n".join(line.rstrip() for line in output.get().splitlines()))
        if result.get("truncated") and not a.json:
            hint = " Введите /continue." if interactive and not sources and not last_media else ""
            ui.print(Text("  Достигнут лимит ответа."+hint,style="yellow"))
        if not interactive:
            return
        if blocks(reply):ui.print("  [dim]/save имя.расширение — сохранить код в exports[/]")
        for i,url in enumerate(sources,1):
            ui.print(Text(f"  [{i}] {url}",style="cyan"))
        history.append(exchange(clean(q) if sources else question, clean(reply)))
        while len(history)>1 and sum(map(len,history))>c["context"]*5:
            history.pop(0)
        ui.print()


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        ui.print()
    except Exception as exc:
        errors.print(Text(f"Ошибка запуска или генерации: {exc}", style="red"))
        raise SystemExit(1)
