"""Synthetic checks for the streaming parser, scorer and paired QA analysis."""
import json
from io import BytesIO
import unittest
from unittest.mock import patch

from scale_run import prepare_choice, request, score
from scale_stats import exact_p, holm, paired, summarize


class ScaleTests(unittest.TestCase):
    def test_final_answer(self):
        row=dict(task="gsm",gold="-3021")
        self.assertTrue(score(row, r"result: \boxed{-3,021}", False)["correct"])
        self.assertTrue(score(row, "Answer: -3021.", False)["correct"])
        self.assertFalse(score(row, "partial -3021", True)["parsed"])
        self.assertFalse(score(row, "not -3021.5", False)["parsed"])
        mc=dict(task="lb",gold="A")
        self.assertTrue(score(mc, "A).", False)["correct"])
        self.assertTrue(score(mc, "A) This follows because", True)["correct"])
        self.assertFalse(score(mc, "Analysis of options A and D", True)["parsed"])
        self.assertFalse(score(mc, "A or B", False)["parsed"])
        self.assertTrue(score(mc,"ab"*9,True)["loop"])

    def test_choice_cue(self):
        ids=[0,128803,8158,270,2502,3022,305,3287,270,3417,339,52,99,128804,128799,271]
        row=dict(task="lb",cap=32)
        prepare_choice(row,ids)
        self.assertEqual((len(ids),ids[6:8],row["cap"]),(16,[52,99],8))
        with self.assertRaises(ValueError):
            prepare_choice(row,ids)

    @patch("scale_run.urlopen")
    def test_stream(self, open_url):
        def event(text, tokens, reason):
            out=dict(text=text,meta_info=dict(prompt_tokens=16,completion_tokens=tokens,
                                             finish_reason=dict(type=reason) if reason else None))
            return b"data: "+json.dumps(out).encode()+b"\n\n"
        prompt=json.dumps(dict(ids=[0,128803,8158,270,2502,3022,305,3287,270,3417,339,
                                    52,99,128804,128799,271],uid="test",cap=32,task="lb",gold="C"))
        s=event("(",1,None)+event("(C)",3,"stop")
        open_url.return_value=BytesIO(s+b"data: [DONE]\n\n")
        row=request(prompt,"http://localhost/generate",0)
        self.assertTrue(row["correct"])
        self.assertEqual(row["tokens"],3)
        self.assertAlmostEqual(row["e2e_s"],row["ttft_s"]+row["tpot_ms"]*.002)
        open_url.return_value=BytesIO(s)
        with self.assertRaises(RuntimeError):
            request(prompt,"http://localhost/generate",0)

    def test_matching(self):
        row=dict(uid="x",digest="z",n=8192,order=0,task="gsm",kind="math",cap=512,gold="1",
                 limited=False,correct=True,parsed=True,reason="stop",pred="1",tokens=2,
                 answer="1",loop=False)
        wrong={**row,"answer":"2","pred":"2","correct":False}
        pairs=list(paired([row,wrong,row],[wrong,row,row]))
        s=summarize(pairs)
        self.assertEqual((s["lost"],s["won"],s["delta_pp"],s["same_text"]),(1,1,0,1))
        self.assertEqual(s["lost_if_correct_pct"],50.)
        self.assertEqual(s["won_if_wrong_pct"],100.)
        for key in ("uid","digest","n","cap","gold","kind","order"):
            with self.assertRaises(ValueError):
                list(paired([row],[{**row,key:None}]))

    def test_pvalues(self):
        self.assertEqual(exact_p(0,0),1.)
        self.assertEqual(exact_p(8,0),1/128)
        self.assertEqual(exact_p(1,8),exact_p(8,1))
        cases=[{"p":.8},{"p":.01},{"p":.012}]
        holm(cases)
        self.assertEqual([r["p_holm"] for r in cases],[.8,.03,.03])


if __name__=="__main__":
    unittest.main()
