from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Iterable

from app.config import settings
from app.models import DatasetInfo, ExperimentRecord
from app.utils import atomic_write_json


class JsonStore:
    """Simple file-based storage for alpha MVP.

    It is intentionally boring and inspectable: every dataset and experiment can be
    opened as a normal JSON/JSONL file from the data/ directory.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        settings.datasets_dir.mkdir(parents=True, exist_ok=True)
        settings.experiments_dir.mkdir(parents=True, exist_ok=True)
        if not settings.dataset_index_path.exists():
            atomic_write_json(settings.dataset_index_path, [])

    def list_datasets(self) -> list[DatasetInfo]:
        with self._lock:
            raw = json.loads(settings.dataset_index_path.read_text(encoding="utf-8"))
            return [DatasetInfo.model_validate(item) for item in raw]

    def save_dataset_info(self, info: DatasetInfo) -> None:
        with self._lock:
            datasets = self.list_datasets()
            datasets = [d for d in datasets if d.dataset_id != info.dataset_id]
            datasets.append(info)
            datasets.sort(key=lambda d: d.created_at, reverse=True)
            atomic_write_json(settings.dataset_index_path, [d.model_dump() for d in datasets])

    def get_dataset_info(self, dataset_id: str) -> DatasetInfo:
        for dataset in self.list_datasets():
            if dataset.dataset_id == dataset_id:
                return dataset
        raise KeyError(f"Dataset not found: {dataset_id}")

    def dataset_path(self, dataset_id: str) -> Path:
        return settings.datasets_dir / f"{dataset_id}.jsonl"

    def document_path(self, dataset_id: str) -> Path:
        return settings.datasets_dir / f"{dataset_id}.json"

    def save_document(self, info: DatasetInfo, data: dict) -> DatasetInfo:
        with self._lock:
            for saved in self.list_datasets():
                if saved.content_hash == info.content_hash and self.document_path(saved.dataset_id).exists():
                    return saved
            atomic_write_json(self.document_path(info.dataset_id), data)
            self.save_dataset_info(info)
            return info

    def experiment_path(self, experiment_id: str) -> Path:
        return settings.experiments_dir / f"{experiment_id}.json"

    def save_experiment(self, record: ExperimentRecord) -> None:
        with self._lock:
            atomic_write_json(self.experiment_path(record.experiment_id), record.model_dump())

    def get_experiment(self, experiment_id: str) -> ExperimentRecord:
        path = self.experiment_path(experiment_id)
        if not path.exists():
            raise KeyError(f"Experiment not found: {experiment_id}")
        with self._lock:
            record = ExperimentRecord.model_validate_json(path.read_text(encoding="utf-8"))
            # Old Windows builds could leave a newer failed record in the staging file.
            tmp = path.with_suffix(".json.tmp")
            if record.status in {"queued", "running"} and tmp.exists() and tmp.stat().st_mtime >= path.stat().st_mtime:
                try:
                    staged = ExperimentRecord.model_validate_json(tmp.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    return record
                if staged.status == "failed" and staged.experiment_id == record.experiment_id and staged.run_id == record.run_id:
                    return staged
            return record

    def list_experiments(self) -> list[ExperimentRecord]:
        records: list[ExperimentRecord] = []
        for path in sorted(settings.experiments_dir.glob("*.json"), reverse=True):
            try:
                records.append(self.get_experiment(path.stem))
            except Exception:
                continue
        records.sort(key=lambda r: r.timestamp, reverse=True)
        return records


store = JsonStore()
