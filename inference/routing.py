"""Local-only router: never receives the transcript, files or generated search terms."""
import re

PRIVATE = re.compile(r"(?i)(?:[/\\@_=<>#{}:;|]|https?|\bwww\.|\d{6,}|[\d ()+-]{10,}|\b(?:парол\w*|ключ\w*|секрет\w*|адрес\w*|телефон\w*|номер\w*|паспорт\w*|переписк\w*|файл\w*|мне|меня|мо[яйиёе]\w*|наш\w*|твой|тебя|ты|my|our|your|password|token|key|secret|private|email|address|file|kerlen)\b)")
LOCAL = re.compile(r"(?i)^(?:hi|hello|привет|здравствуй\w*|напиши|придумай|сочини|переведи|реши|посчитай|объясни своими словами|write|imagine|translate|solve|calculate)\b|^[\d\s.,+*/()−×-]+$")
CURRENT = re.compile(r"(?i)\b(?:экономическ\w* (?:ситуаци\w*|обстановк\w*|прогноз\w*)|миров\w+ экономик\w*|инфляци\w*|курсы? валют|ставк\w+ (?:цб|фрс)|нынешн\w*|последн\w+ событи\w*|на данный момент|economic (?:situation|outlook)|global economy|exchange rate|inflation|recent|currently)\b")
GLOBAL = re.compile(r"(?i)(?:миров\w+ экономик|экономическ\w+ (?:ситуаци|обстановк|прогноз)\w* (?:в мире|мир[ае])|экономик\w* (?:в мире|мира)|global economy|world economy|global economic outlook)")
FACT = re.compile(r"(?i)^(?:кто (?:так|был|сейчас|создал|написал|основал|изобрёл|изобрел)|что (?:такое|за |известно|произошло)|где |когда |расскажи (?:мне )?(?:о |об |про )|найди |поищи |проверь |who |what (?:is|are|was)|where |when |tell me about |search |look up )|\b(?:сегодня|сейчас|актуальн\w*|новости|последн\w+ верси\w*|погод\w*|стоимость|стоит|цена|today|news|latest|current|weather)\b")
UNSURE = re.compile(r"(?i)не знаю|не уверен|нет достоверных|нет точных|не располагаю|недостаточно информации|не удалось установить|не могу найти|не могу предоставить|нет (?:доступа|информации|данных)|не могу (?:сказать|подтвердить|ответить)|неизвестно|don't know|do not know|not sure|cannot verify|no information")

def query(text,mode,uncertain=False):
    text=re.sub(r"(?i)^расскажи мне ","расскажи ",text.strip())
    text=re.sub(r"(?i)^tell me about ","what is ",text)
    if not text or mode=="off" or text.startswith("/") or len(text)>150 or PRIVATE.search(text) or re.search(r"(?i)\b(?:я|мой|токен\w*|паспорт\w*|данные|личн\w*|приватн\w*|secret\w*|token\w*|private\w*|you|i|me)\b|[\n\r]|[a-zA-Z0-9]{28,}",text):
        return ""
    if mode=="auto" and (LOCAL.search(text) or not (FACT.search(text) or CURRENT.search(text) or GLOBAL.search(text) or uncertain)):
        return ""
    text=re.split(r"[,!?\n]|[.]\s",text,1)[0].strip(" .")
    text=re.sub(r"(?i)^(?:пожалуйста +)?(?:найди|поищи|проверь|search for|look up) +","",text)
    if not 1<=len(text.split())<=14 or not re.search("[a-zа-яё]{3}",text,re.I):
        return ""
    return text
