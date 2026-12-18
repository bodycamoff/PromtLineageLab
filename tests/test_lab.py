from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from jsonschema import validate

from app.config import settings
from app.datasets import parse_dataset_bytes, split_dataset
from app.evaluation import evaluate_rows, score_prediction
from app.experiment_runner import _recompute_results_after_lineage_change, _split_hash
from app.main import app
from app.models import DatasetRow, ExperimentConfig, ExperimentRecord, PromptVersionNode
from app.ollama_client import GenerationResult
from app.prompting import expert_prompt, format_input
from app.utils import atomic_write_json

ROOT = Path(__file__).resolve().parents[1]


class DatasetTests(unittest.TestCase):
    def test_examples(self):
        for name, kind, size in [("rucos_tiny.json", "extractive_qa", 4),
                                 ("terra_tiny.csv", "rte", 8), ("danetqa_tiny.csv", "yes_no_qa", 16)]:
            with self.subTest(file=name):
                rows, _, task = parse_dataset_bytes(name, (ROOT / "examples" / name).read_bytes())
                self.assertEqual((task, len(rows)), (kind, size))
                if task == "rte":
                    self.assertEqual(format_input(rows[0], task_type=task).count("Гипотеза:"), 1)
                if task == "extractive_qa":
                    self.assertEqual(rows[0].candidate_answers, ["Полюс"])
                    self.assertNotIn("Северный", rows[0].candidate_answers)
                    self.assertIn("Северный", rows[0].candidates)

    def test_bad_rows(self):
        for bad in [None, "", [], [None]]:
            with self.subTest(value=bad), self.assertRaisesRegex(ValueError, "Запись 1"):
                parse_dataset_bytes("d.jsonl", json.dumps(dict(text="p", question="q", answer=bad)).encode())

    def test_semicolon_and_numeric_answers(self):
        src = b"passage;question;answer\np;q;1"
        rows, _, kind = parse_dataset_bytes("d.csv", src, task_type="extractive_qa")
        self.assertEqual(rows[0].answer, "1")
        self.assertEqual(parse_dataset_bytes("d.csv", src)[0][0].answer, "yes")

    def test_hash_and_seed(self):
        rows, _, task = parse_dataset_bytes("d.csv", (ROOT / "examples/danetqa_tiny.csv").read_bytes())
        def fingerprint():
            parts = split_dataset(rows, train_size=4, dev_size=4, test_size=8, seed=42)
            return _split_hash(task, *parts)
        before = fingerprint()
        self.assertEqual(before, fingerprint())
        rows[0].passage += "!"
        self.assertNotEqual(before, fingerprint())


class ExperimentTests(unittest.TestCase):
    def test_no_score_for_exceptions(self):
        row = DatasetRow(passage="p", question="q", answer="yes")
        def predict(example):
            if example.question == "q":
                raise RuntimeError("answer yes")
            return GenerationResult("yes", 1)
        kwargs = dict(task_type="yes_no_qa", labels=["yes", "no"], split="test")
        with self.assertRaises(RuntimeError):
            evaluate_rows([row], predict, **kwargs)
        metrics, ok, errors = evaluate_rows([row, row.model_copy(update={"question": "q2"})], predict, **kwargs)
        self.assertEqual((metrics.primary_score, metrics.error_count), (0.5, 1))
        self.assertEqual(errors[0].split, "test")
        self.assertTrue(errors[0].inference_error)
        self.assertNotEqual(ok[0].row_id, errors[0].row_id)

    def test_reference_alias(self):
        score = score_prediction(gold="Евросоюз", gold_candidates=["ЕС"], predicted_text="ЕС",
                                 task_type="extractive_qa", labels=[])
        self.assertEqual(score[1:], (True, 1.0, 1.0))

    def test_selection_ignores_test(self):
        config = ExperimentConfig(dataset_id="example", prompt=expert_prompt())
        record = ExperimentRecord(experiment_id="id", run_id="run", config=config)
        for i, op in enumerate(["manual_user_prompt", "dspy_bootstrap"]):
            record.lineage_tree.append(PromptVersionNode(
                node_id=str(i), generation=i, mutation_operator=op, mutation_reason="test",
                prompt_text="test", components=config.prompt,
                metrics={"score_dev": 1-i, "score_test": i}))
        _recompute_results_after_lineage_change(record)
        self.assertEqual(record.results.best_node_id, "0")
        self.assertEqual(record.results.optimizer_score_test, 1)
        self.assertEqual(record.results.optimized_score_test, 0)

    def test_windows_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "out.json"
            orig = Path.replace
            with patch.object(Path, "replace", autospec=True, side_effect=[PermissionError(), None]) as move:
                atomic_write_json(dest, {"n": 1})
                self.assertEqual(move.call_count, 2)
                orig(*move.call_args.args)
            self.assertEqual(json.loads(dest.read_text()), {"n": 1})

    def test_api_roundtrip_and_manual_child(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(settings, "promptlab_data_dir", Path(tmp)), \
                patch.object(settings, "promptlab_mock_ollama", True), TestClient(app) as client:
            atomic_write_json(settings.dataset_index_path, [])
            data = {"mapping": json.dumps(dict(passage="довод", question="тезис", answer="связь"))}
            files = {"file": ("a.tsv", (ROOT / "examples/arguments_tiny.tsv").read_bytes())}
            res = client.post("/api/datasets", data=data, files=files)
            self.assertEqual(res.status_code, 200, res.text)
            ds = res.json()["dataset_id"]
            doc = client.get(f"/api/datasets/{ds}/export").json()
            validate(doc, json.loads((ROOT / "app/schemas/dataset.schema.json").read_text(encoding="utf-8")))
            self.assertEqual(doc["task_type"], "argument_relation")
            repeat = client.post("/api/datasets", files={"file": ("d.json", json.dumps(doc))})
            self.assertEqual(repeat.json()["dataset_id"], ds)
            payload = dict(dataset_id=ds, task_type="argument_relation", optimizer="none",
                           sync_neo4j=False, train_size=4, dev_size=4, test_size=0, prompt={"instruction": "A"})
            self.assertEqual(client.post("/api/experiments", json={**payload, "test_size": 8}).status_code, 422)
            with patch("app.main.executor.submit", side_effect=lambda func, eid: func(eid)):
                exp = client.post("/api/experiments", json=payload).json()["experiment_id"]
            url = f"/api/experiments/{exp}"
            record = client.get(url).json()
            self.assertEqual(record["status"], "succeeded")
            self.assertIsNone(record["results"]["improvement_test"])
            response = client.post(url + "/manual-child", json={
                "parent_node_id": record["results"]["best_node_id"], "prompt": {"instruction": "B"}})
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(len(client.get(url + "/graph").json()["edges"]), 1)
            self.assertEqual(response.json()["split_hash"], record["split_hash"])
