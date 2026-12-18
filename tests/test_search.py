import unittest
from types import SimpleNamespace as Record

from pydantic import ValidationError

from app.dspy_runner import _search_details
from app.models import ExperimentConfig
from scripts.replay_copro import alternative


class SearchTests(unittest.TestCase):
    def test_depth_default_and_bounds(self):
        base = dict(dataset_id="ds-a", prompt={"instruction": "task"})
        self.assertEqual(ExperimentConfig(**base).copro_depth, 1)
        for n in (1, 4, 10):
            self.assertEqual(ExperimentConfig(**base, copro_depth=n).copro_depth, n)
        for n in (True, "2", 0, 2.5, 11):
            with self.assertRaises(ValidationError):
                ExperimentConfig(**base, copro_depth=n)

    def test_copro_history_and_train_only_selection(self):
        program = Record(total_calls=4, candidate_programs=[
            dict(instruction=t, score=q, depth=k, prefix="A:")
            for t, q, k in (("root", 90, 0), ("late", 75, 3), ("first", 75, 2), ("low", 50, 0))
        ])
        history = _search_details(program, "dspy_copro")
        self.assertEqual(history["split"], "train")
        root = Record(evaluation_summary={"signature_instructions": "root"})
        result = Record(evaluation_summary={"search": history})
        chosen = alternative(Record(lineage_tree=[root, result]))
        self.assertEqual((chosen["instruction"], chosen["score"], chosen["depth"]), ("first", .75, 3))

    def test_gepa_preserves_dev_scale_and_parents(self):
        sig = Record(instructions="new", fields={"answer": Record(json_schema_extra={"prefix":"A:"})})
        p = Record(predict=Record(signature=sig))
        stats = Record(candidates=[p], total_metric_calls=18, num_full_val_evals=1,
                       val_aggregate_scores=[0.75], parents=[[None]], discovery_eval_counts=[0])
        history = _search_details(Record(detailed_results=stats), "dspy_gepa")
        self.assertEqual((history["split"], history["metric_calls"]), ("dev", 18))
        self.assertEqual(history["candidates"][0], dict(instruction="new", prefix="A:", score=.75,
                                                        parents=[None], discovered_at=0))
        self.assertIsNone(_search_details(p, "dspy_bootstrap"))
        self.assertIsNone(_search_details(p, "dspy_gepa"))
