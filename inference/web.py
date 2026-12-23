"""Isolated, explicit internet requests. Only the argument after /web or /url enters this process."""
import html
from datetime import date
from inference.routing import GLOBAL
import ipaddress
import json
import re
import socket
import subprocess
import sys
from html.parser import HTMLParser
from urllib.parse import urlencode, urlsplit, quote, parse_qs
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
import unicodedata


def fetch(url,timeout=7):
    u = urlsplit(url)
    if (u.scheme != "https" or not u.hostname or u.port not in (443, None)
            or u.username is not None or "\\" in url or any(ord(x)<32 for x in url)):
        raise ValueError("Разрешены только публичные HTTPS-страницы без логина.")
    host = u.hostname.encode("idna").decode()
    if not re.fullmatch(r"[a-zA-Z0-9.-]+", host) or "." not in host:
        raise ValueError("Нужен публичный домен.")
    addr = socket.getaddrinfo(host,443,socket.AF_INET,socket.SOCK_STREAM)[0][4][0]
    if not ipaddress.ip_address(addr).is_global or ipaddress.ip_address(addr).is_multicast:
        raise ValueError("Локальные адреса запрещены.")
    path = quote(u.path or "/", safe="/%:@-._~")
    if u.query:
        path += "?" + quote(u.query, safe="&=%+:,/?")
    cmd=["curl.exe","-q","--silent","--show-error","--globoff","--noproxy","*",
         "--proto","=https","--resolve",f"{host}:443:{addr}","--max-filesize","3000000",
         "--max-time",str(timeout),"-A","Kerlen/1.0 (desktop research client)",
         "-w","\n%{http_code} %{content_type}",f"https://{host}{path}"]
    r=subprocess.run(cmd,capture_output=True,timeout=timeout+2)
    if r.returncode:raise ValueError(f"Ошибка загрузки страницы (curl {r.returncode}).")
    data,_,status=r.stdout.rpartition(b"\n")
    if not status.startswith(b"200 "):
        raise ValueError("HTTP "+status[:3].decode()+" — укажите прямой адрес без перенаправления.")
    if not status.startswith((b"200 text/",b"200 application/json")):
        raise ValueError("Нужна текстовая страница.")
    return data.decode("utf8","replace")


class Extract(HTMLParser):
    def __init__(self):
        super().__init__()
        self.skip=0
        self.parts=[]
    def handle_starttag(self,tag,attrs):
        if tag in {"style","script","nav","footer","svg","noscript"}:self.skip+=1
    def handle_endtag(self,tag):
        if tag in {"style","script","nav","footer","svg","noscript"}:self.skip=max(0,self.skip-1)
    def handle_data(self,data):
        if not self.skip:self.parts.append(data)


def wiki(mode,arg):
    if mode=="url":
        parser=Extract()
        parser.feed(fetch(arg))
        text=" ".join(" ".join(parser.parts).split())
        if not text:raise ValueError("Страница не содержит доступного текста.")
        return [[arg,text[:2200]]]
    lang="ru" if re.search("[а-яё]",arg,re.I) else "en"
    host=f"https://{lang}.wikipedia.org"
    params=dict(action="query",generator="search",gsrsearch=arg,gsrlimit=3,
                prop="extracts",exintro=1,explaintext=1,exchars=620,format="json",formatversion=2)
    result=json.loads(fetch(host+"/w/api.php?"+urlencode(params)))
    pages=sorted(result.get("query",{}).get("pages",[]),key=lambda x:x["index"])
    return [[host+"/?curid="+str(x["pageid"]),x["title"]+" — "+x["extract"]]
            for x in pages if x.get("extract")]



def search(engine,q):
    try:
        if engine=="wiki":
            return wiki("web",re.sub(r"(?i)^(?:кто так(?:ой|ая)|что такое|who is|what is) +","",q))
        if engine=="bing":
            doc=ET.fromstring(fetch("https://www.bing.com/search?format=rss&q="+quote(q)))
            return [x.findtext("link") for x in doc.findall(".//item") if x.findtext("link")]
        page=fetch("https://html.duckduckgo.com/html/?q="+quote(q))
        links=re.findall(r'result__a" href="([^"]+)',page)
        return [parse_qs(urlsplit(html.unescape(x)).query).get("uddg",[x])[0] for x in links]
    except Exception:
        return []


def domain(url):
    host=urlsplit(url).hostname or ""
    n=3 if host.endswith((".co.uk",".com.au",".com.br",".co.jp")) else 2
    return ".".join(host.split(".")[-n:])


def words(s):
    s=unicodedata.normalize("NFD",s.casefold()).replace("\u0301","")
    return set(re.findall(r"[a-zа-яё0-9]{3,}",unicodedata.normalize("NFC",s)))


def extract(url):
    try:
        parser=Extract()
        raw=fetch(url,5)
        parser.feed(raw)
        match=re.search(r'(?:datePublished|published_time|pubdate)[^<>]{0,40}?(\d{4}-\d\d-\d\d)',raw,re.I)
        if match:parser.parts.insert(0,"["+match[1]+"]")
        return " ".join(" ".join(parser.parts).split())
    except Exception:
        return ""


def passage(text,terms):
    if len(text)<65:return ""
    scored=[]
    for part in re.split(r"(?<=[.!?])\s+",text[:95000]):
        for i in range(0,len(part),480):
            chunk=part[i:i+480]
            hits=len(terms & words(chunk))
            if hits and len(chunk)>=45:
                scored.append((hits,chunk))
    scored.sort(key=lambda t:-t[0])
    out=[]
    for _,chunk in scored:
        if chunk not in out:out.append(chunk)
        if len(" ".join(out))>=420:break
    return " ".join(out)[:650]


def outlook(arg,pool):
    # Discover new releases on each run. Supplement with dated reading links until they expire.
    today=date.today()
    query=f"мировая экономика прогноз роста ВВП {today.year} МВФ ОЭСР"
    results=list(pool.map(lambda e:search(e,query),["ddg","bing"]))
    urls=["https://www.interfax.ru/business/1133377","https://www.bfm.ru/news/620692"]
    for url in results[0]+results[1]:
        if url.startswith("https://") and domain(url) in {"imf.org","worldbank.org","oecd.org","interfax.ru","rbc.ru","kommersant.ru","bfm.ru","tass.ru","ria.ru"} and ".pdf" not in url and url not in urls:
            urls.append(url)
        if len(urls)>=8:break
    dated=[]
    for url,text in zip(urls,pool.map(extract,urls)):
        if not text.startswith("["):continue
        try:stamp=date.fromisoformat(text[1:11])
        except ValueError:continue
        if not 0<=(today-stamp).days<=150:continue
        excerpts=[]
        text=text.rsplit("Все новости »",1)[-1]
        for sentence in re.split(r"(?<=[.!?])\s+",text):
            m=re.search(r"миров\w* (?:экономик\w*|ВВП)|глобальн\w* (?:экономик\w*|ВВП)|global (?:GDP|growth|economy)",sentence,re.I)
            if not m or not re.search(r"\d[%]|процент|percent|прогноз",sentence,re.I):continue
            if len(sentence)>380:sentence=sentence[max(0,m.start()-110):m.start()+190]
            excerpts.append(sentence)
        if excerpts:dated.append((stamp,url,str(stamp)+" — "+" ".join(excerpts)[:720]))
    sources={}
    for stamp,url,excerpt in sorted(dated,reverse=True):
        sources.setdefault(domain(url),[url,excerpt])
    if len(sources)<2:raise ValueError("Недостаточно свежих датированных публикаций для сравнения.")
    return list(sources.values())[:3]


def lookup(mode,arg):
    if mode=="url":return wiki(mode,arg)
    if mode!="web" or not arg or len(arg)>180:raise ValueError("Нужен короткий запрос.")
    with ThreadPoolExecutor(8) as pool:
        if GLOBAL.search(arg):return outlook(arg,pool)
        results=list(pool.map(lambda e:search(e,arg),["ddg","bing","wiki"]))
        terms=words(arg)-set("кто что где как такой такая такое такие когда почему это про для сейчас сегодня расскажи найти найди покажи who what when the how about and are this latest".split())
        if not terms:terms=words(arg)
        evidence=[]
        if re.match(r"(?i)^(кто так|что так|who is |what is )",arg) or len(terms)<=2:
            for url,text in results[2]:
                if words(text) & terms:
                    evidence.append([url,text])
                    terms.update(words(text.split(" — ")[0]))
                    break
        links=[]
        seen={domain(u) for u,_ in evidence}
        for u in results[0]+results[1]:
            try:
                d=domain(u)
                if (not u.startswith("https://") or not d or d in seen or len(u)>400
                    or d in {"youtube.com","tiktok.com","twitch.tv","pinterest.com","instagram.com","facebook.com","kick.com"}
                    or re.search(r"[\s<>\x00-\x1f]",u)):continue
                seen.add(d)
                links.append(u)
            except ValueError:continue
            if len(links)>=8:break
        for url,text in zip(links,pool.map(extract,links)):
            chunk=passage(text,terms)
            if chunk and not re.search(r"фриспин|промокод|бонус|free spins|casino bonus",chunk,re.I) and not any(len(words(chunk)&words(t))/max(1,len(words(chunk)|words(t)))>.72 for _,t in evidence):
                evidence.append([url,chunk])
    if len(evidence)<2:
        raise ValueError("Не удалось прочитать два разных источника по теме. Попробуйте уточнить запрос.")
    def agreement(pair):
        other=set().union(*(words(t) for u,t in evidence if u!=pair[0]))
        return len((words(pair[1])-terms)&other)
    evidence.sort(key=lambda pair:(domain(pair[0])=="wikipedia.org",agreement(pair)),reverse=True)
    if len(terms)>1:
        evidence=[pair for pair in evidence if len(words(pair[1]) & terms)>=min(2,len(terms)) or agreement(pair)>=3]
    if len(evidence)<2:raise ValueError("Недостаточно совпадений между источниками.")
    return evidence[:3]


if __name__=="__main__":
    try:
        mode,arg=json.load(sys.stdin)
        print(json.dumps(lookup(mode,arg)))
    except Exception as exc:
        print(json.dumps({"error":str(exc)}))




