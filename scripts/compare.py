"""Compare optimizer outputs on paired examples from a single experiment protocol."""
import argparse
from statistics import mean

from app.storage import store


def predictions(node, split, cfg):
    rows = [r for r in node.correct_predictions + node.error_samples if r.split == split]
    values = {r.row_id: r for r in rows}
    if not rows or None in values or len(values) != len(rows):
        raise ValueError(f"{node.node_id} — нет полных парных данных или есть повторы")
    if any(r.inference_error for r in rows):
        raise ValueError(f"{node.node_id} — есть ошибки вызовов модели")
    measured = mean(r.score for r in rows)
    if cfg.primary_metric == "macro_f1":
        from app.metrics import macro_f1
        measured = macro_f1([r.gold for r in rows], [r.parsed_pred for r in rows], cfg.labels)
    if abs(measured - node.metrics[f"score_{split}"]) > 1e-8:
        raise ValueError(f"{node.node_id} — среднее по ответам расходится с метрикой")
    return values


def compare(records, split):
    reference = records[0]
    if not reference.split_hash:
        raise ValueError("Нужны новые записи с хешем разбиения")
    baseline = None
    reference_golds = None
    if not getattr(reference.config, f"{split}_size"):
        raise ValueError(f"В этом протоколе нет выборки {split}")
    for record in records:
        cfg = record.config
        fields = {"primary_metric", "model", "prompt", "task_type", "labels", "max_tokens", "temperature",
                  "train_size", "dev_size", "test_size"}
        if (record.split_hash != reference.split_hash
                or cfg.model_dump(include=fields) != reference.config.model_dump(include=fields)):
            raise ValueError("Различаются данные или настройки исходной программы")
        if record.status != "succeeded" or not record.results.optimizer_node_id:
            raise ValueError(f"Нет успешного результата DSPy для {record.experiment_id}")
        root = record.lineage_tree[0]
        if root.evaluation_summary.get("adapter") != reference.lineage_tree[0].evaluation_summary.get("adapter"):
            raise ValueError("Различаются адаптеры модели")
        candidate = next((n for n in record.lineage_tree if n.node_id == record.results.optimizer_node_id), None)
        if candidate is None or candidate.mutation_operator != cfg.optimizer:
            raise ValueError("Невозможно идентифицировать кандидата оптимизатора")
        before = predictions(root, split, cfg)
        after = predictions(candidate, split, cfg)
        if before.keys() != after.keys() or len(before) != getattr(cfg, f"{split}_size"):
            raise ValueError("Неполные пары ответов")
        golds = {k: r.gold for k, r in before.items()}
        if reference_golds is None:
            reference_golds = golds
        if golds != reference_golds or golds != {k: r.gold for k, r in after.items()}:
            raise ValueError("Различаются ID или эталоны примеров")
        current = {k: r.parsed_pred for k, r in before.items()}
        if baseline is not None and current != baseline:
            print(f"Внимание, исходные ответы в {record.experiment_id} отличаются от первого запуска")
        if baseline is None:
            baseline = current
        changes = [after[k].score - r.score for k, r in before.items()]
        delta = candidate.metrics[f"score_{split}"] - root.metrics[f"score_{split}"]
        wins = sum(d > 0 for d in changes)
        losses = sum(d < 0 for d in changes)
        print(f"{record.experiment_id} {cfg.optimizer:16} {split} n={len(changes)} "
              f"{root.metrics[f'score_{split}']:.4f} -> {candidate.metrics[f'score_{split}']:.4f} "
              f"delta={delta:+.4f} better={wins} worse={losses} same={len(changes)-wins-losses}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ids", nargs="+")
    parser.add_argument("--split", choices=["dev", "test", "both"], default="both")
    args = parser.parse_args()
    records = [store.get_experiment(eid) for eid in args.ids]
    splits = ["dev", "test"] if args.split == "both" else [args.split]
    if args.split == "both" and all(not r.config.test_size for r in records):
        splits = ["dev"]
    for split in splits:
        compare(records, split)
