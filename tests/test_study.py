import unittest
from scripts.paired_effects import paired
from scripts.validation_scores import analyze


class StudyTests(unittest.TestCase):
    def test_matched_question_and_decomposition(self):
        start=dict(a=1,b=0)
        rows=paired(start,dict(a=1,b=1),[dict(b=1,a=0), start,start],dict(b=0,a=1))
        self.assertEqual([r["id"] for r in rows],["a","b"])
        for r in rows:
            self.assertAlmostEqual(r["example_gain"]+r["selection_gain"],r["total_gain"])
            self.assertEqual(r["replay_gain"],0)
        with self.assertRaises(ValueError):
            paired(start,start,[start,start,dict(a=1,c=0)],start)
        with self.assertRaises(ValueError):
            paired(start,start,[start,start],start)

    def test_mcnemar_and_invalid(self):
        d=analyze([("A","unknown","A"),("B","A","B"),("B","B","B")],["A","B"],100)
        self.assertEqual(d["wins"],2)
        self.assertEqual(d["losses"],0)
        self.assertEqual(d["accuracy_mcnemar_p"],.5)
        self.assertEqual(d["baseline"]["matrix"],[[0,0,1],[1,1,0]])
        self.assertEqual(d["rules"]["macro_f1"],1)
        self.assertAlmostEqual(d["effects"]["accuracy"][0],2/3)

    def test_unchanged(self):
        d=analyze([("A","A","A"),("B","B","B")],["A","B"],100)
        self.assertEqual(d["accuracy_mcnemar_p"],1)
        self.assertEqual(d["effects"]["macro_f1"],[0,0,0])
