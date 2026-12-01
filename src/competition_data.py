"""Competition data, exact-match scoring and submission format."""

import json
import re
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
INPUT_COLUMNS = ["skill", "skill_title", "statement"]
_INTEGER = r"(?:[0-9]+|[0-9]{1,3}(?:[ \u00a0\u202f][0-9]{3})+)"
_DECIMAL = re.compile(rf"[+-]?(?:{_INTEGER}(?:[.,][0-9]+)?|[.,][0-9]+)")
_FRACTION = re.compile(rf"([+-]?{_INTEGER})\s*/\s*([+-]?{_INTEGER})")


def load_split(data_dir: Path = ROOT / "data") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return training rows, validation inputs, and scoring labels, all indexed by string ID."""
    data = pd.read_csv(data_dir / "train.csv", dtype=str, keep_default_na=False)
    data = data.set_index("id", verify_integrity=True).sort_index()
    ids = (ROOT / "src" / "validation_ids.txt").read_text(encoding="utf-8").splitlines()
    valid = data.loc[ids]
    train = data.drop(ids)
    for column in ("steps", "hints", "typical_errors"):
        train[column] = train[column].map(json.loads)
    return train, valid[INPUT_COLUMNS].copy(), valid[["skill", "answer"]].copy()


def canonical_answer(value: str | None) -> str | None:
    """Normalize one numeric candidate. Preserve the distinction between 0.5 and 1/2."""
    if value is None:
        return None
    token = str(value).strip().replace("−", "-")
    fraction = _FRACTION.fullmatch(token)
    if fraction:
        numerator, denominator = (int("".join(part.split())) for part in fraction.groups())
        return str(Fraction(numerator, denominator)) if denominator else None
    if not _DECIMAL.fullmatch(token):
        return None
    number = Decimal("".join(token.split()).replace(",", "."))
    if not number:
        return "0"
    fixed = format(number, "f")
    return fixed.rstrip("0").rstrip(".") if "." in fixed else fixed


def _align_predictions(ids: pd.Index, predictions: pd.Series) -> pd.Series:
    same_ids = ids.symmetric_difference(predictions.index).empty
    if not (ids.is_unique and predictions.index.is_unique and same_ids):
        raise ValueError("Predictions must have exactly one entry for each expected ID.")
    return predictions.reindex(ids).map(canonical_answer)


def score_predictions(targets: pd.DataFrame, predictions: pd.Series) -> pd.DataFrame:
    """Score ID-indexed numeric candidates. An unparseable answer is incorrect."""
    result = targets[["skill", "answer"]].copy()
    result["answer"] = result["answer"].map(canonical_answer)
    if result["answer"].isna().any():
        raise ValueError("A reference answer is missing or invalid.")
    result["prediction"] = _align_predictions(result.index, predictions)
    result["correct"] = result["answer"].eq(result["prediction"]).fillna(False)
    return result


def write_submission(predictions: pd.Series, path: Path, data_dir: Path = ROOT / "data") -> None:
    """Write numeric candidates in sample order. Use zero for a failed model response."""
    sample = pd.read_csv(
        data_dir / "sample_submission.csv", usecols=["id"], dtype=str, keep_default_na=False
    )
    answers = _align_predictions(pd.Index(sample["id"]), predictions)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    answers.fillna("0").rename("answer").to_csv(path, index_label="id")
