"""Local response budgets and explicit source export."""
from pathlib import Path
import re

CODE = re.compile(r"(?i)\b(?:html|css|javascript|typescript|python|sql|java|rust|golang|php|js|код\w*|скрипт\w*|программ[ауые]|игр[ау]|code|script|game|function|функци[яию])\b")
FENCE = re.compile(r"(?ms)^[ \t]*\x60{3}([\w+#.-]*)[^\n]*\n(.*?)^[ \t]*\x60{3}[ \t]*$")

def code_prompt(question):
    extra = "Write complete runnable code in fenced blocks with language labels. No placeholders. Finish the code before any explanation."
    if re.search(r"\bhtml\b",question,re.I):
        extra += (" Return one standalone HTML document in one html fence. Use inline CSS and plain JavaScript, "
                  "no external dependencies. Include body and closing script, body and html tags. "
                  "Use concise readable code. For games include visible initial state, controls, score and restart.")
    return question+"\n["+extra+"]"

def blocks(reply):
    found=[(lang.lower(),body) for lang,body in FENCE.findall(reply) if body.strip()]
    if not found and reply.count(chr(96)*3)%2==0:
        doc=re.search(r"(?is)(?:<!doctype html>\s*)?<html\b.*?</html>",reply)
        if doc:found=[("html",doc[0])]
    return found

def save(reply,arg,folder=Path("exports")):
    parts=arg.split()
    if not parts or len(parts)>2 or not re.fullmatch(r"[\w-][\w.-]{0,95}\.[a-zA-Z0-9]{1,10}",parts[0]):
        raise ValueError("Пример: /save snake.html или /save main.py 2")
    name=parts[0]
    if Path(name).is_reserved() or name.lower().endswith((".exe",".lnk",".com",".scr",".dll")):
        raise ValueError("Выберите другое имя.")
    items=blocks(reply)
    if not items:raise ValueError("В последнем ответе нет завершённого блока кода.")
    if len(parts)==1 and len(items)>1:raise ValueError(f"Блоков: {len(items)}. Укажите номер после имени файла.")
    index=int(parts[1]) if len(parts)>1 else 1
    if not 1<=index<=len(items):raise ValueError("Нет такого блока.")
    body=items[index-1][1]
    if name.lower().endswith((".html",".htm")) and re.search(r"(?i)<html\b",body) and "</html>" not in body.lower():
        raise ValueError("HTML не завершён.")
    folder.mkdir(exist_ok=True)
    if folder.resolve()!=folder.absolute():raise ValueError("Каталог экспорта не должен быть ссылкой.")
    dest=folder/name
    with dest.open("x",encoding="utf-8",newline="\n") as f:f.write(body)
    return dest.resolve()
