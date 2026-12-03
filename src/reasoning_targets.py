"""Collect worked solutions from frozen Gemma on the fitting partition."""
import argparse
import hashlib
import json
import operator
import re
import sqlite3
from contextlib import closing
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import pandas as pd

from .competition_data import INPUT_COLUMNS, ROOT, canonical_answer, load_split
from .inference import LocalModel, extract_answer, make_prompt, pilot_rows, predict, run_version


def target_folder():
    digest = hashlib.sha256(Path(__file__).read_bytes())
    digest.update(run_version().encode())
    return ROOT / "runs" / "part2" / "solutions" / digest.hexdigest()[:16]


NUMBER = r"[−-]?\d+(?:[.,]\d+)?"
RELATIONS = {"<": operator.lt, ">": operator.gt, "≤": operator.le, "≥": operator.ge}
OPERATIONS = {"+": operator.add, "-": operator.sub, "−": operator.sub,
              "*": operator.mul, "×": operator.mul, "·": operator.mul,
              "/": operator.truediv, ":": operator.truediv, "÷": operator.truediv}


def numeric_value(token):
    return Fraction(Decimal(token.replace(",", ".").replace("−", "-")))


def consistent_work(work, steps):
    # Check only explicit numerical claims in a teacher reply, on fitting data.
    for m in re.finditer(rf"(?<![\d.,])({NUMBER})\s*([<>≤≥])\s*({NUMBER})(?![\d.,]\d)", work):
        before, after = work[:m.start()].rstrip(), work[m.end():].lstrip()
        if before.endswith(tuple("+-−*×·/÷^")) or after.startswith(tuple("+-−*×·/÷^%")):
            continue
        if not RELATIONS[m[2]](numeric_value(m[1]), numeric_value(m[3])):
            return False
    equation = rf"\s*({NUMBER})\s*([+−*×·/:÷-])\s*({NUMBER})\s*=\s*({NUMBER})\s*[.]?\s*"
    for line in work.splitlines():
        m = re.fullmatch(equation, line)
        if m:
            a, b, c = (numeric_value(m[i]) for i in (1, 3, 4))
            if (m[2] in "/:÷" and b == 0) or OPERATIONS[m[2]](a, b) != c:
                return False
    values = {canonical_answer(s) for s in re.findall(rf"{NUMBER}(?:/\d+)?", work)}
    return all(canonical_answer(step) in values for step in steps)


def worked_target(record, answer, steps):
    raw = record["raw"].strip()
    if record["truncated"] or record["prediction"] != canonical_answer(answer):
        return None
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    if len(lines) < 2 or not re.match(r"^\**Відповідь\b", lines[-1], re.I):
        return None
    work = "\n".join(lines[:-1])
    if not re.search(r"\d", work) or re.search(r"відповідь\s*:", work, re.I):
        return None
    if canonical_answer(work) is not None or not consistent_work(work, steps):
        return None
    if extract_answer(lines[-1]) != canonical_answer(answer):
        return None
    return f"{work}\nВідповідь: {canonical_answer(answer)}"


def collect(pilot=False):
    train, _, _ = load_split()
    inputs = pilot_rows(train, train.skill.nunique()) if pilot else train[INPUT_COLUMNS]
    folder = target_folder()
    folder.mkdir(parents=True, exist_ok=True)
    engine = None
    results = []
    with closing(sqlite3.connect(folder / "solutions.sqlite")) as db:
        db.execute("CREATE TABLE IF NOT EXISTS solutions (id TEXT PRIMARY KEY, record TEXT NOT NULL)")
        for row in inputs.itertuples():
            uid = row.Index
            cached = db.execute("SELECT record FROM solutions WHERE id=?", (uid,)).fetchone()
            if cached:
                results.append(json.loads(cached[0]))
                continue
            if engine is None:
                engine = LocalModel("gemma")
            prompt, demos = make_prompt("few_shot", uid, row, train)
            hints = "\n".join(train.at[uid, "hints"])
            gold = canonical_answer(train.at[uid, "answer"])
            steps = train.at[uid, "steps"]
            clues = [s for s in steps if Fraction(canonical_answer(s)) != Fraction(gold)]
            if clues:
                hints += "\nПроміжні значення для перевірки: " + ", ".join(clues) + ". Покажи, як їх отримано."
            retry = prompt + "\n\nПідказки до цієї задачі:\n" + hints + (
                "\nЗапиши власне коротке розв’язання з конкретними числами. Перевір кожну дію та порівняння. "
                "Заверши окремим рядком «Відповідь: <число>».")
            record = dict(id=uid, skill=row.skill, demos=demos, attempts=[], target=None)
            for source, message in (("unassisted", prompt), ("hinted", retry)):
                attempt = predict(engine, "few_shot", message)
                record["attempts"].append(dict(source=source, **attempt))
                target = worked_target(attempt, gold, steps)
                if target is not None:
                    record.update(target=target, source=source)
                    break
            with db:
                db.execute("INSERT INTO solutions VALUES (?,?)", (uid, json.dumps(record, ensure_ascii=False)))
            results.append(record)
            if len(results) % 100 == 0:
                print(f"Collected {len(results)}/{len(inputs)}", flush=True)
    frame = pd.DataFrame({"skill": r["skill"], "source": r.get("source", "rejected"),
                          "seconds": sum(a["seconds"] for a in r["attempts"])} for r in results)
    phase = "pilot" if pilot else "full"
    frame.groupby(["skill","source"]).size().rename("count").to_csv(folder / f"{phase}_coverage.csv")
    stats = dict(rows=len(frame), sources=frame.source.value_counts().to_dict(),
                 attempts=sum(len(r["attempts"]) for r in results), seconds=frame.seconds.sum())
    (folder / f"{phase}.json").write_text(json.dumps(stats, indent=2))
    return stats


def accepted_targets(train, pilot):
    expected = pilot_rows(train, train.skill.nunique()).index if pilot else train.index
    with closing(sqlite3.connect(f"file:{target_folder()/'solutions.sqlite'}?mode=ro", uri=True)) as db:
        records = {uid: json.loads(record) for uid, record in db.execute("SELECT id,record FROM solutions")}
    if any(uid not in records for uid in expected):
        raise ValueError("Complete collection on the requested training IDs before fitting.")
    return {uid: records[uid]["target"] for uid in expected if records[uid]["target"] is not None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    print(json.dumps(collect(parser.parse_args().pilot), indent=2))
