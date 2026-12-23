from unittest import TestCase
from unittest.mock import patch
from inference.routing import query,UNSURE
from inference.commands import request,corroborated_alias
from inference.web import lookup
import json

class Search(TestCase):
    def test_local(self):
        for text in ["привет","2 + 5","/photo test.jpg","/video test.mp4","где мой паспорт","что такое user@example.com","проверь ключ abc","что такое D:\\secret.txt","напиши стих"]:
            self.assertFalse(query(text,"auto",True))
        self.assertFalse(query("кто такой меллстрой","off",True))

    def test_fallback(self):
        q="Теорема Пифагора"
        self.assertFalse(query(q,"auto"))
        self.assertEqual(query(q,"auto",bool(UNSURE.search("Я не знаю ответа."))),q)

    @patch("inference.commands.subprocess.run")
    def test_payload(self,run):
        run.return_value.returncode=0
        run.return_value.stdout=json.dumps([["https://a.org","a"],["https://b.org","b"]])
        q=query("найди Марс, и напиши ответ подробно","auto")
        request("/web "+q)
        self.assertEqual(json.loads(run.call_args.kwargs["input"]),["web","Марс"])

    def test_disagree(self):
        self.assertIsNone(corroborated_alias("кто такой X",[["a","Xyz — настоящее имя — Пётр Иванов, актёр"],["b","Xyz актёр Илья Петров"]]))

    @patch("inference.web.search",return_value=[])
    def test_empty(self,_):
        with self.assertRaises(ValueError):lookup("web","тест")
