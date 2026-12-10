"""Build the fitting-only example libraries and resolve the initial Gemma answers."""
import json
import random
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing

from . import analogy_tools as analogy
from . import math_prompts as prior
from .competition_data import INPUT_COLUMNS, ROOT, load_split
from .inference import make_prompt

RUNS = ROOT / "runs/analogy"
FITTING = RUNS / "1fc7bf15c45f/overnight"
PLANS_DIGEST = "fa3fdff290af8fef2cd7128a7fb553757d6ea8ff29a05af1282151293afe85b6"


def database():
    return sqlite3.connect(RUNS / "generations.sqlite", timeout=60)


def concrete_plans():
    raw = (prior.root() / "full_bank/plans.json").read_bytes()
    if prior.sha(raw) != PLANS_DIGEST:
        raise ValueError("Archived fitting demonstration library changed")
    return json.loads(raw)


def live_pair(session, uid, row, pool, neighbors, plans):
    """Both original recipes, also usable when a public query has no archived predictions."""
    prompt, _ = make_prompt("few_shot", uid, row, pool)
    anchor = prior.text_answer(session, uid, prompt)
    tool = prior.plan_answer(session, uid, row, pool, neighbors, plans)
    a, b = anchor["prediction"], tool["prediction"]
    check = dict(prediction=None, seconds=0.0)
    if a is not None and b is not None and a != b:
        prompt, _ = prior.text_prompt("coached", uid, row, pool, neighbors, {})
        check = prior.text_answer(session, uid, prompt)
    vote = prior.confirm_change(anchor, tool, check)
    return (b if b is not None else a, vote["prediction"],
            tool["seconds"] + (anchor["seconds"] if b is None else 0), vote["seconds"])


def anchors(examples):
    grouped = defaultdict(dict)
    for row in examples.visible.itertuples():
        values = analogy.quantities(row.statement)[0]
        grouped[analogy.signature(row)].setdefault(values, row.Index)
    rng = random.Random(analogy.SEED)
    selected = []
    for ids in grouped.values():
        if len(ids) >= 3:
            shuffled = sorted(ids.values())
            rng.shuffle(shuffled)
            selected.extend(shuffled[:6])
    rng.shuffle(selected)
    return selected


def collect(folder):
    path = folder / "fitting.json"
    if path.exists():
        return
    pool, _, _ = load_split()
    examples = analogy.FittingExamples(pool, concrete_plans())
    ids = anchors(examples)
    records = []
    with closing(database()) as db:
        teacher = prior.Session("mamay", db)
        for n, uid in enumerate(ids, 1):
            row = examples.visible.loc[uid, INPUT_COLUMNS]
            cases = examples.cases(uid, row, {}, training=True)
            result = analogy.checked_call(teacher, uid, row, examples, cases, {}, training=True)
            prompt = examples.tool_prompt(row, cases, {})
            records.append(dict(id=uid, skill=row.skill, shown=cases.shown, feedback=cases.feedback,
                                inner_checks=cases.hidden, prompt=prompt if result["prediction"] is not None else "",
                                **result))
            if n % 50 == 0:
                print(f"Fitting tool calls {n}/{len(ids)}", flush=True)
    prior.save_json(path, records)
    counts = Counter(r["reason"] for r in records)
    print(f"Mamay fitting targets: {dict(counts)} from {len(ids)} anchors.", flush=True)


def accepted(folder):
    return [r for r in json.loads((folder / "fitting.json").read_text()) if r["reason"] == "verified"]


def resolve_text(first, second, text, sample):
    if first == second and first is not None:
        return first
    if text is not None and text in (first, second):
        return text
    if sample is not None and (sample == text or sample in (first, second)):
        return sample
    return first if first is not None else second


if __name__ == "__main__":
    prior.library()
    FITTING.mkdir(parents=True, exist_ok=True)
    collect(FITTING)
