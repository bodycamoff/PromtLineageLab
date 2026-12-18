"""Import routes shared by the React wizard and local scripts."""
import csv
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import ValidationError

from app.contract import DatasetV2, load_json
from app.conversion import Plan, convert, inspect, read_parts, read_table, summary
from app.datasets import save_v2

router = APIRouter()
APP = Path(__file__).parent


@router.get("/datasets", include_in_schema=False)
def wizard():
    return FileResponse(APP / "static" / "converter" / "index.html")


@router.get("/api/datasets/schema/v2")
def schema():
    return DatasetV2.model_json_schema()


@router.get("/api/datasets/demo")
def demo(name: str = "reviews.csv"):
    if name not in {"reviews.csv", "arguments_tiny.tsv", "rucos_tiny.json"}:
        raise HTTPException(404, "Нет такого примера")
    return FileResponse(APP.parent / "examples" / name, filename=name)


MINI = APP.parent / "data" / "russian-mini"
MINI_NAMES = ("RuReviews", "RuCoS", "TERRa", "RCB", "PARus", "ruOpenBookQA", "MathLogicQA", "ruMMLU")


@router.get("/api/datasets/mini")
def mini_catalog():
    return [name for name in MINI_NAMES if (MINI / (name + ".csv")).is_file()
            and (MINI / "settings" / (name + ".json")).is_file()]


@router.get("/api/datasets/mini/{name}")
def mini(name: str):
    if name == "reviews":
        folder = APP.parent / "examples"
        return {"csv": (folder / "reviews.csv").read_text(encoding="utf-8-sig"),
                "plan": Plan.model_validate_json((folder / "reviews.mapping.json").read_bytes())}
    if name not in MINI_NAMES:
        raise HTTPException(404, "Нет такого набора")
    try:
        plan = Plan.model_validate_json((MINI / "settings" / f"{name}.json").read_bytes())
        csv_text = (MINI / f"{name}.csv").read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        raise HTTPException(404, "Мини-набор отсутствует. Подготовьте его через scripts.russian_mini.") from None
    return {"plan": plan, "csv": csv_text}


@router.post("/api/datasets/convert")
def convert_file(
    file: UploadFile = File(...), action: str = Form("inspect"), plan: str | None = Form(None),
    train_file: UploadFile | None = File(None), test_file: UploadFile | None = File(None),
):
    filename = file.filename or "dataset.csv"
    if action not in {"inspect", "preview", "save"}:
        raise HTTPException(400, "Неизвестное действие")
    try:
        separate = bool(train_file or test_file)
        if separate:
            parts = [("train", train_file), ("dev", file), ("test", test_file)]
            table = read_parts((key, f.filename or "data.csv", f.file.read()) for key, f in parts if f)
            filename = ", ".join(f"{key}={f.filename}" for key, f in parts if f)
        else:
            table = read_table(filename, file.file.read())
        mapping = None
        if isinstance(table, DatasetV2):
            doc = table
            if plan:
                raise ValueError("Файл 2.0 уже содержит настройки задачи")
            if action == "inspect":
                return {"document": summary(doc)}
        else:
            rows, columns = table
            if action == "inspect":
                return dict(inspect(rows, columns), separate=separate)
            if not plan:
                raise ValueError("Заполните настройки преобразования")
            mapping = Plan.model_validate(load_json(plan))
            if separate and not any(c.source == "split" and c.role == "split" for c in mapping.columns):
                raise ValueError("Сохраните выборки исходных файлов")
            doc = convert(rows, columns, mapping)
        if action == "preview":
            return summary(doc)
        return save_v2(doc, filename, mapping.model_dump() if mapping else None)
    except ValidationError as exc:
        problems = []
        for err in exc.errors(include_input=False)[:5]:
            path = ".".join(map(str, err["loc"]))
            problems.append(f"{path} {err['msg'].removeprefix('Value error, ')}".strip())
        raise HTTPException(422, "\n".join(problems)) from exc
    except UnicodeDecodeError as exc:
        raise HTTPException(422, "Сохраните файл в кодировке UTF-8") from exc
    except RecursionError as exc:
        raise HTTPException(422, "Слишком много вложенных уровней JSON") from exc
    except (ValueError, TypeError, csv.Error) as exc:
        raise HTTPException(422, str(exc)) from exc
