from unittest import TestCase
from inference.language import interpret, wants_code
from inference.output import CODE

class Language(TestCase):
    def test_typos(self):
        for text,expected in [
            ("напиши мне змйеку на питоне","напиши мне змейку на питоне"),
            ("раскажи про океан","расскажи про океан"),
            ("Привте","Привет"),
            ("a computre","a computer"),
            ("исправь ошипку","исправь ошибку")]:
            with self.subTest(text=text):self.assertEqual(interpret(text),expected)

    def test_preserve(self):
        for text in ["нейронка","кринжа","хавчик","внатуре","чилить","что означает превет",
                     "кто такой донк","кто такой меллстрой","Это Kerlen","/web змйеку",
                     "ошипку.txt","исправь «ошипку»","Прочти: user_id=42","мой никнейм привте",
                     "сегодня я в замке","что значит питон","сделай змейку на питоне"]:
            with self.subTest(text=text):self.assertEqual(interpret(text),text)

    def test_intent(self):
        for text in ["что такое код","что такое Python","почему питон не ядовит",
                     "покажи слово игра","как ты понимаешь просьбу напиши мне змйеку на питоне? Перескажи без кода."]:
            self.assertFalse(wants_code(interpret(text),CODE))
        self.assertTrue(wants_code(interpret("напиши мне змйеку на питоне"),CODE))

