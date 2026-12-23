"""Conservative, offline reading of noisy text. Never used to build network queries."""
import re
from functools import lru_cache

WORDS = re.compile(r"(?<![\w-])(?:[а-яё]{5,22}|[a-z]{5,22})(?![\w-])", re.I)
LITERAL = re.compile(r"""(?i)(?:[\x60"«»“”=/\\@#{}_]|\w\.\w|https?:|^\s*[-+*]|[\r\n]|\b(?:дословно|посимвольно|буквально|цитата|никнейм|verbatim|exactly|spell|username)\b)""")
NAME = re.compile(r"(?i)\b(?:кто так\w*|имя|фамилия|под ником|зовут|названи\w*|называется|бренд|who is|called|named)\s+$")
CHAT = set("здарова здаров здаровчик приветки привееет ваще вообще щас кароч короч пжлст кринж имхо вроде сорян спс рофл лол жиза чилл вайб погнали офигеть ничоси блин фигня жесть краш извиняюсь kerlen python javascript openai wanna gonna gotta dunno kinda bruh".split())
META = re.compile(r"(?i)^(?:что (?:значит|означает|такое)|в ч[её]м (?:смысл|разница)|объясни (?:смысл|слово)|как понять|переведи|what does|what is|meaning of|translate)\b")
CREATE = re.compile(r"(?i)\b(?:напиш\w*|сдела\w*|разработа\w*|реализ\w*|созда\w*|исправ\w*|передела\w*|сгенерир\w*|write|build|create|make|fix|implement|develop|generate)\b")
PLATFORM = re.compile(r"(?i)\b(?:на питон[еа]?|на пайтоне|на джаве|на си\+\+|in python)\b")


@lru_cache(maxsize=2)
def lexicon(ru):
    from spellchecker import SpellChecker
    import pymorphy3
    return SpellChecker(language="ru" if ru else "en",distance=1), pymorphy3.MorphAnalyzer() if ru else None


@lru_cache(maxsize=2048)
def guess(word):
    if word in CHAT or len(set(word))<3 or re.search(r"(.)\1\1",word):
        return word
    ru = "а" <= word[0] <= "я" or word[0]=="ё"
    freq,morph=lexicon(ru)
    def known(w):
        return bool(freq[w] or (morph and morph.word_is_known(w)))
    if known(word):return word
    swaps={word[:i]+word[i+1]+word[i]+word[i+2:] for i in range(len(word)-1)}
    valid=[w for w in swaps if known(w)]
    if len(valid)==1:return valid[0]
    if valid:return word
    options=sorted(((freq[w],w) for w in freq.candidates(word) or () if len(w)>=4),reverse=True)
    if options and options[0][0]>=180 and (len(options)==1 or options[0][0]>20*options[1][0]):
        return options[0][1]
    if morph and len(word)>=6:
        deletions={word[:i]+word[i+1:] for i in range(1,len(word)) if word[i]==word[i-1]}
        valid=[w for w in deletions if morph.word_is_known(w)]
        if len(valid)==1:return valid[0]
    return word


def interpret(text):
    if not text or len(text)>350 or text.startswith("/") or LITERAL.search(text):return text
    definition = re.search(r"(?i)\b(?:значит|означает|смысл слова|что такое|переведи слово|define|meaning of|what does|what is)\s+",text)
    def fix(m):
        if definition and m.start()>=definition.end():return m[0]
        w=m[0]
        if w.isupper() or not (w.islower() or (m.start()==0 and w.istitle())) or NAME.search(text[:m.start()]):
            return w
        corrected=guess(w.lower())
        return corrected.capitalize() if w.istitle() else corrected
    return WORDS.sub(fix,text)


def wants_code(text,detector):
    if META.search(text) or re.search(r"(?i)без кода|не пиши код|как ты понимаешь|no code|without code|объясни фразу|перескажи",text):return False
    return bool((CREATE.search(text) and (detector.search(text) or PLATFORM.search(text)))
                or re.match(r"(?i)^(?:код для|пример кода|code for|python script)\b",text))

