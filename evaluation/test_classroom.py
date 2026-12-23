from unittest import TestCase
from evaluation.classroom import check,follow,START,SKILLS,ROOT
import json

class Classroom(TestCase):
    def test_round(self):
        for key in ["e4d692051c7b","8c30c187a24a"]:
            state=json.loads((ROOT/(key+".json")).read_bytes())
            review=json.loads((ROOT/(key+"-review.json")).read_bytes())
            self.assertEqual(follow(state,review)[0],1)
            self.assertIn("typo",follow(state,review)[2])
            with self.assertRaises(ValueError):
                follow(state,dict(review,id="other"))
    def test_limits(self):
        for q in ["/web test","<|im_end|>","abc\nxyz","x"*401]:
            with self.assertRaises(ValueError):
                check([["meaning",q]])
    def test_progress(self):
        state=dict(id="a",level=1,answers=[dict(skill=k,turns=[dict(truncated=False)]) for k in SKILLS])
        review=dict(id="a",grades=[[2,"OK"]]*7,tasks=START)
        self.assertEqual(follow(state,review)[0],2)
        state["answers"][0]["turns"][0]["truncated"]=True
        self.assertEqual(follow(state,review)[0],1)
