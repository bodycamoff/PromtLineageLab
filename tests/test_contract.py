import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from jsonschema import validate

from app.config import settings
from app.contract import DatasetV2
from app.conversion import Plan, convert, read_table, summary
from app.datasets import runtime_rows, split_dataset
from app.dspy_runner import _metric_factory
from app.evaluation import evaluate_rows, score_prediction
from app.main import app
from app.ollama_client import GenerationResult
from app.prompting import components_to_prompt, expert_prompt, format_input
from app.utils import atomic_write_json

ROOT = Path(__file__).resolve().parents[1]
CSV = """code,body,verdict,when,secret
101,Great,+,train,hidden1
102,Good,+,validation,hidden2
103,Poor,-,dev,hidden3
104,Bad,-,test,hidden4
""".encode()


def plan(**overrides):
    params = dict(
        name="Reviews", kind="classification", description="Выберите класс.", primary="macro_f1",
        columns=[dict(source="code", role="id"), dict(source="body", name="review", role="input"),
                 dict(source="verdict", role="reference"), dict(source="when", role="split"),
                 dict(source="secret", role="metadata")],
        aliases={"+": "positive", "-": "negative"},
    )
    return Plan.model_validate({**params, **overrides})


def document(**overrides):
    return convert(*read_table("a.csv", CSV), plan(**overrides))


class ContractTests(unittest.TestCase):
    def test_schema(self):
        schema = json.loads((ROOT / "app/schemas/dataset-v2.schema.json").read_text(encoding="utf-8"))
        self.assertEqual(schema, DatasetV2.model_json_schema())
        validate(document().model_dump(), schema)
        from jsonschema import Draft202012Validator
        external = Draft202012Validator(schema)
        invalid = document().model_dump()
        invalid["task"]["metrics"]["primary"] = "json_exact"
        self.assertFalse(external.is_valid(invalid))
        bad_names = document().model_dump()
        bad_names["examples"][0]["inputs"][" review"] = "duplicate"
        with self.assertRaisesRegex(ValueError, "пробелы"):
            DatasetV2.model_validate(bad_names)

    def test_single_input_and_split(self):
        doc = document()
        self.assertEqual(doc.task.output.labels, ["positive", "negative"])
        self.assertEqual(summary(doc)["distribution"]["dev"], {"positive": 1, "negative": 1})
        rows = runtime_rows(doc)
        parts = split_dataset(rows, train_size=3, dev_size=1, test_size=0, seed=99)
        self.assertEqual([[e.example_id for e in sp] for sp in parts], [["101"], ["102", "103"], ["104"]])
        text = format_input(rows[0], task_type="classification")
        self.assertEqual(text, "review:\nGreat")
        self.assertEqual(text, summary(doc)["sample"][0]["input"])
        self.assertNotIn("hidden", components_to_prompt(expert_prompt(), rows[0], task_type="classification"))

    def test_typed_inputs(self):
        cols = [dict(source=k, name=k, type=t, role="input") for k, t in
                [("A","string"), ("B","boolean"), ("C","json"), ("D","number")]]
        cols += [dict(source="E", role="reference"), dict(source="F", role="reference")]
        data = b'{"A":"x","B":"yes","C":{"k":1},"D":"3.5","E":"NY","F":"New York"}'
        cfg = plan(columns=cols, kind="text", primary="exact_match", aliases={}, percentages=[0, 100, 0])
        with self.assertRaisesRegex(ValueError, "Запись 1"):
            convert(*read_table("d.jsonl",data), cfg)
        doc = convert(*read_table("d.jsonl",data.replace(b"yes",b"true")), cfg)
        self.assertEqual(doc.examples[0].inputs, dict(A="x", B=True, C={"k":1}, D=3.5))
        self.assertEqual(doc.examples[0].references, ["NY", "New York"])

    def test_duplicate_id_input_or_group(self):
        for key, value in [("id", "101"), ("inputs", {"review":" GREAT  "}), ("group","a")]:
            data = document().model_dump()
            data["examples"][0]["group"] = "a"
            data["examples"][1][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                DatasetV2.model_validate(data)

    def test_validation(self):
        with self.assertRaises(ValueError):
            document(primary="token_f1")
        with self.assertRaises(ValueError):
            document(labels=["x", "negative"])
        with self.assertRaises(ValueError):
            document(columns=plan().columns + [dict(source="verdict",name="leak",role="input")])
        with self.assertRaises(ValueError):
            convert(*read_table("a.csv", CSV.replace(b"Great",b"")), plan())
        with self.assertRaises(ValueError):
            convert(*read_table("a.csv", CSV.replace(b"validation",b"private")), plan())

    def test_groups_and_seed(self):
        cols = plan().model_dump()["columns"]
        cols[3]["role"] = "group"
        raw = CSV.replace(b"validation",b"dev")
        doc = convert(*read_table("x.csv", raw), plan(columns=cols))
        self.assertEqual(doc.examples[1].split, doc.examples[2].split)
        self.assertEqual(doc, convert(*read_table("x.csv", raw), plan(columns=cols)))
        self.assertEqual(set(ex.split for ex in doc.examples), {"train", "dev", "test"})
        with self.assertRaises(ValueError):
            plan(columns=cols, percentages=[120, 10, -30])

    def test_structured(self):
        source = b'[{"source":"test","result":{"k":[1,2],"b":true}}]'
        cfg = plan(kind="structured", primary="json_exact", aliases={}, percentages=[0,100,0],
                   columns=[dict(source="source", role="input", name="doc"),dict(source="result",role="reference")])
        row = runtime_rows(convert(*read_table("s.json", source), cfg))[0]
        for text, expect in [('{"k":[1,2],"b":true}',True),('{"k":[2,1],"b":true}',False),("bad",False)]:
            self.assertEqual(score_prediction(gold=row.answer, predicted_text=text, labels=[],
                                              task_type="structured")[1], expect)

    def test_primary_and_dspy(self):
        doc = document()
        labels = doc.task.output.labels
        rows = runtime_rows(doc)[1:3]
        scores, _, _ = evaluate_rows(rows,lambda _: GenerationResult("positive",1),
            task_type="classification", labels=labels, split="dev", primary_metric="macro_f1")
        self.assertEqual(scores.accuracy, .5)
        self.assertAlmostEqual(scores.primary_score, 1/3)
        metric = _metric_factory("classification", labels, primary_metric="macro_f1")
        self.assertEqual(metric(rows[0],rows[0]),1)
        self.assertEqual(metric(rows[0],rows[1]),0)


    def test_dspy_bootstrap_offline(self):
        from app.dspy_runner import run_dspy_optimizer
        from app.models import ExperimentConfig
        from dspy.utils import DummyLM
        doc = document()
        lm = DummyLM({k: {"answer": v} for k,v in
                      zip(["Great", "Good", "Poor", "Bad"], ["positive"]*2 + ["negative"]*2)})
        cfg = ExperimentConfig(dataset_id="local", task_type=doc.task.type, optimizer="dspy_bootstrap",
                               labels=doc.task.output.labels, primary_metric="macro_f1",
                               prompt={"instruction": doc.task.description})
        parts = split_dataset(runtime_rows(doc), train_size=1, dev_size=2, test_size=1, seed=42)
        with patch.object(settings, "promptlab_mock_ollama", False), \
             patch("app.dspy_runner._configure_lm", return_value=(lm, "dummy")):
            root, child = run_dspy_optimizer(cfg, *parts, "test")
        self.assertEqual(child.mutation_operator, "dspy_bootstrap", child.execution_feedback)
        self.assertEqual(root.metrics["score_dev"], 1)
        self.assertEqual(child.metrics["score_dev"], 1)
        self.assertNotIn("hidden", str(lm.history))
        self.assertIn("review:", str(lm.history))

    def test_ambiguous_json(self):
        for data in (b'{"x":1,"x":2}', b'{"x":NaN}', b'{"x":1e999}'):
            with self.assertRaisesRegex(ValueError, "Строка JSONL 2"):
                read_table("table.jsonl", b'{"x":2}\n' + data)
        self.assertFalse(score_prediction(gold='{"a": 2}', predicted_text='{"a":1,"a":2}',
                                          task_type="structured", labels=[])[1])

    def test_aliases_rucos_and_v1(self):
        passage = {"text": "New York"}
        qa = {"query": "city?", "answers": [{"text":"NY"}, {"text":"New York"}]}
        data = json.dumps([dict(passage=passage, qas=[qa])]).encode()
        rows, columns = read_table("source.json", data)
        self.assertTrue(rows[0]["source_idx"])
        self.assertEqual(rows[0]["answer"], ["NY", "New York"])
        self.assertNotIn("candidate_answers", columns)
        old = dict(schema_version="1.0.0",task_type="extractive_qa",rows=[
            dict(passage="city",question="name?",answer="NY",candidate_answers=["NY","New York"])])
        self.assertEqual(read_table("old.json", json.dumps(old).encode())[0][0]["answer"],rows[0]["answer"])

    def test_portable_example(self):
        cfg = Plan.model_validate_json((ROOT/"examples/reviews.mapping.json").read_bytes())
        doc = convert(*read_table("reviews.csv",(ROOT/"examples/reviews.csv").read_bytes()),cfg)
        self.assertEqual(doc,read_table("reviews.json",(ROOT/"examples/reviews.v2.json").read_bytes()))


class WizardTests(unittest.TestCase):
    def test_separate_files(self):
        files = {"train_file": ("train.csv", b"body,verdict\nA,+"),
                 "file": ("dev.csv", b"verdict,body\n-,B"),
                 "test_file": ("test.jsonl", b'{"body":"C","verdict":"+"}')}
        cfg = plan(columns=[dict(source="body",name="text",role="input"),
                            dict(source="verdict",role="reference"),dict(source="split",role="split")])
        with TestClient(app) as client:
            self.assertEqual(client.get("/openapi.json").status_code,200)
            def send(action):
                return client.post("/api/datasets/convert",files=files,
                                   data={"action":action,"plan":cfg.model_dump_json()})
            self.assertTrue(send("inspect").json()["separate"])
            self.assertEqual(send("preview").json()["sizes"],dict(train=1,dev=1,test=1))
            cfg.columns[2].role = "metadata"
            self.assertEqual(send("preview").status_code,422)
            files["file"] = ("dev.csv",b"other,body\n-,B")
            self.assertEqual(send("inspect").status_code,422)


    def test_api_to_experiment(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(settings, "promptlab_data_dir",Path(tmp)), \
                patch.object(settings,"promptlab_mock_ollama",True), TestClient(app) as client:
            atomic_write_json(settings.dataset_index_path, [])
            def send(action, source=CSV, cfg=None):
                return client.post("/api/datasets/convert", files={"file":("a.csv",source)},
                                   data={"action":action,"plan":(cfg or plan()).model_dump_json()})
            self.assertEqual(send("inspect").json()["count"],4)
            self.assertEqual(send("preview").json()["sizes"],dict(train=1,dev=2,test=1))
            self.assertEqual(send("save",CSV.replace(b"Great", b"")).status_code,422)
            self.assertEqual(client.get("/api/datasets").json(),[])
            saved = send("save").json()
            ds = saved["dataset_id"]
            exported = client.get(f"/api/datasets/{ds}/export").json()
            self.assertEqual(exported, document().model_dump())
            self.assertEqual(send("save").json()["dataset_id"],ds)
            reloaded = client.post("/api/datasets", files={"file":("copy.json",json.dumps(exported))})
            self.assertEqual(reloaded.json()["dataset_id"],ds)
            payload=dict(dataset_id=ds,prompt=dict(instruction="Classify"),optimizer="none",sync_neo4j=False)
            with patch("app.main.executor.submit",side_effect=lambda func, eid:func(eid)):
                eid=client.post("/api/experiments",json=payload).json()["experiment_id"]
            exp = client.get("/api/experiments/"+eid).json()
            self.assertEqual(exp["status"],"succeeded",exp["error"])
            self.assertEqual(exp["config"]["dev_size"],2)
            self.assertEqual(exp["config"]["primary_metric"],"macro_f1")
            self.assertIn("{review}",exp["lineage_tree"][0]["prompt_text"])
            self.assertNotIn("{passage}",exp["lineage_tree"][0]["prompt_text"])
            self.assertEqual(len(client.get("/api/experiments/"+eid+"/graph").json()["nodes"]),1)
            self.assertEqual(client.get("/datasets").status_code,200)
