from unittest import TestCase
from unittest.mock import patch, Mock
from pathlib import Path
import tempfile
from inference.output import CODE, blocks, save
from inference.routing import query

class TestOutput(TestCase):
    def test_examples(self):
        q="напиши мне html игру под названием змейка"
        self.assertRegex(q,CODE)
        self.assertFalse(query(q,"auto"))
        for q in ["Какая экономическая ситуация в мире?", "Как обстоят дела в мировой экономике?", "What is the global economic outlook?"]:
            self.assertTrue(query(q,"auto"))
            self.assertFalse(query(q,"off"))

    def test_save(self):
        ticks=chr(96)*3
        reply=f"{ticks}python\nprint(42)\n{ticks}\n{ticks}js\nalert(42)\n{ticks}"
        self.assertEqual(len(blocks(reply)),2)
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder).resolve()
            for arg in ("../test.js","out.js","out.js 4","C:\\temp.js 1"):
                with self.assertRaises(ValueError):save(reply,arg,root)
            self.assertEqual(save(reply,"out.js 2",root).read_text(),"alert(42)\n")
            with self.assertRaises(FileExistsError):save(reply,"out.js 2",root)
            with self.assertRaises(ValueError):save(ticks+"html\n<html>","no.html",root)

    def test_continue(self):
        from training import runtime
        import torch
        from transformers import BatchEncoding
        x=BatchEncoding(dict(input_ids=torch.tensor([[10,11]]),attention_mask=torch.ones(1,2,dtype=torch.long)))
        model,proc=Mock(),Mock()
        model.generate.side_effect=[torch.tensor([[10,11,12,13]]),torch.tensor([[10,11,12,13,14,248044]])]
        proc.tokenizer.decode.side_effect=lambda t,**kw:t.tolist()
        with patch.object(runtime,"encode",return_value=x),patch.object(torch.cuda,"synchronize"),patch.object(torch.cuda,"reset_peak_memory_stats"):
            result=runtime.generate(model,proc,{},dict(context=32,auto_limit=15),2)
        self.assertEqual(result["answer"],[12,13,14,248044])
        self.assertEqual(result["continuations"],1)
        self.assertFalse(result["truncated"])
        self.assertEqual(model.generate.call_args.kwargs["input_ids"].tolist(),[[10,11,12,13]])


