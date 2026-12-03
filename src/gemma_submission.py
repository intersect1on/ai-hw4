"""Run the frozen Part 2 test recipe, or verify its generations against validation."""

import argparse
import hashlib
import json
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

import pandas as pd
from peft import PeftModel

from . import finetune as sft
from .competition_data import INPUT_COLUMNS, ROOT, load_split, write_submission
from .inference import LIMITS, LocalModel, make_prompt, run_version

RUN = sft.experiment()
SUBMISSION = ROOT / "submissions/part2-gemma-step128-few_shot-retry512.csv"


def frozen_recipe():
    selection = json.loads((RUN / "validation/selection.json").read_text())
    checkpoint = ROOT / selection["checkpoint"]
    expected = dict(model="step128", policy="retry512", method="few_shot", generation="greedy",
                    base=sft.BASE, revision=sft.REV)
    if any(selection[k] != v for k, v in expected.items()) or checkpoint != RUN / "train/step-128/adapter":
        raise ValueError("Selection does not match the frozen step-128 recipe.")
    digest = hashlib.sha256((checkpoint/"adapter_model.safetensors").read_bytes()).hexdigest()
    if digest != selection["weight_sha256"] or digest != sft.SUBMISSION_SHA256:
        raise ValueError("Adapter SHA-256 differs from the frozen validation selection.")
    config = (checkpoint / "adapter_config.json").read_bytes()
    adapter = json.loads(config)
    if (adapter["base_model_name_or_path"], adapter["revision"]) != (sft.BASE, sft.REV):
        raise ValueError("Adapter configuration does not match the selected base revision.")
    if run_version() != sft.REFERENCE_RUN or LIMITS["few_shot"] != 256:
        raise ValueError("Fitting data, split, runtime or inference code differs from the selected run.")
    signature = dict(**expected, weights=digest, config=hashlib.sha256(config).hexdigest(),
                     inference=run_version(), runner=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    recipe = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    return checkpoint, digest, recipe


def generate_rows(inputs, train, checkpoint, recipe, database):
    """Save each attempt immediately, including the first pass of a pending retry."""
    engine = None
    output = {}
    with closing(sqlite3.connect(database, timeout=60)) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS attempts (
            recipe TEXT, id TEXT, prompt_hash TEXT, budget INTEGER, payload TEXT,
            PRIMARY KEY(recipe,id,prompt_hash,budget))""")

        def attempt(uid, prompt, demos, budget):
            nonlocal engine
            key = (recipe, uid, hashlib.sha256(prompt.encode()).hexdigest(), budget)
            query = "SELECT payload FROM attempts WHERE recipe=? AND id=? AND prompt_hash=? AND budget=?"
            cached = db.execute(query, key).fetchone()
            if cached:
                return json.loads(cached[0])
            if engine is None:
                engine = LocalModel("gemma")
                engine.model = PeftModel.from_pretrained(engine.model, checkpoint, adapter_name="original_sft").eval()
            record = sft.generate_attempt(engine, prompt, budget)
            record["demos"] = demos
            with db:
                db.execute("INSERT OR IGNORE INTO attempts VALUES (?,?,?,?,?)",
                           (*key, json.dumps(record, ensure_ascii=False)))
            return json.loads(db.execute(query, key).fetchone()[0])

        for count, row in enumerate(inputs[INPUT_COLUMNS].itertuples(), start=1):
            uid = row.Index
            prompt, demos = make_prompt("few_shot", uid, row, train)
            first = attempt(uid, prompt, demos, 256)
            retry = first["truncated"] and first["prediction"] is None
            last = attempt(uid, prompt, demos, 512) if retry else first
            output[uid] = (first, last, retry)
            if count % 50 == 0:
                print(f"{count}/{len(inputs)} test IDs complete", flush=True)
    return output


def verify(train, valid, checkpoint, digest, recipe):
    with closing(sqlite3.connect(f"file:{RUN/'validation/predictions.sqlite'}?mode=ro", uri=True)) as db:
        def stored(key):
            return {uid: json.loads(payload) for uid, payload in db.execute(
                "SELECT id,record FROM predictions WHERE key=?", (key,))}
        key = f"final/few_shot/{digest}"
        first = stored(key)
        retries = stored(key+"/512")
    # One ordinary generation and one complete 256 -> 512 regeneration, both from scratch.
    ordinary = next(uid for uid in sorted(first) if not first[uid]["truncated"] and first[uid]["prediction"] is not None)
    retry_id = min(retries, key=lambda uid: retries[uid]["tokens"])
    inputs = valid.loc[[ordinary, retry_id]]
    with tempfile.TemporaryDirectory() as tmp:
        database = Path(tmp) / "verify.sqlite"
        records = generate_rows(inputs, train, checkpoint, recipe, database)
        for uid, (initial, final, retried) in records.items():
            if retried != (uid in retries):
                raise ValueError(f"Retry decision differs for {uid}")
            for actual, expected in [(initial, first[uid]), (final, retries.get(uid, first[uid]))]:
                for field in ("demos", "raw", "tokens", "truncated", "prediction"):
                    if actual[field] != expected[field]:
                        raise ValueError(f"Saved validation {field} differs for {uid}")
        if generate_rows(inputs, train, checkpoint, recipe, database) != records:
            raise ValueError("Cached replay differed from fresh generations.")
    return dict(ordinary_id=ordinary, retry_id=retry_id, retry_tokens=records[retry_id][1]["tokens"],
                validation_outputs_matched=True, cached_replay_matched=True, adapter_sha256=digest)


def run_test(train, checkpoint, digest, recipe):
    inputs = pd.read_csv(ROOT/"data/test.csv", usecols=["id", *INPUT_COLUMNS], dtype=str,
                         keep_default_na=False).set_index("id", verify_integrity=True)
    sample = pd.read_csv(ROOT/"data/sample_submission.csv", usecols=["id"], dtype=str, keep_default_na=False).id
    if len(sample) != 3561 or not sample.is_unique or not inputs.index.symmetric_difference(sample).empty:
        raise ValueError("Expected all 3,561 unique competition sample IDs in test.csv.")
    folder = RUN / "test"
    folder.mkdir(exist_ok=True)
    output = generate_rows(inputs, train, checkpoint, recipe, folder/"predictions.sqlite")
    answers = pd.Series({uid: final["prediction"] for uid, (_, final, _) in output.items()}, dtype=object)
    SUBMISSION.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=SUBMISSION.parent) as tmp:
        pending = Path(tmp) / SUBMISSION.name
        write_submission(answers, pending)
        written = pd.read_csv(pending, dtype=str, keep_default_na=False)
        if (list(written.columns) != ["id", "answer"] or not written.id.equals(sample)
                or written.answer.tolist() != answers.reindex(sample).fillna("0").tolist()):
            raise ValueError("Submission round-trip or sample order check failed.")
        pending.replace(SUBMISSION)
    return dict(file=str(SUBMISSION.relative_to(ROOT)), rows=len(answers), retries=sum(x[2] for x in output.values()),
                zero_fallbacks=int(answers.isna().sum()), sha256=hashlib.sha256(SUBMISSION.read_bytes()).hexdigest(),
                adapter_sha256=digest, recipe=recipe)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["verify", "test"])
    mode = parser.parse_args().mode
    checkpoint, digest, recipe = frozen_recipe()
    train, valid, _ = load_split()
    if len(train) != 1297 or not train.index.intersection(valid.index).empty:
        raise ValueError("Expected the frozen 1,297-row fitting partition.")
    result = verify(train, valid, checkpoint, digest, recipe) if mode == "verify" else run_test(train, checkpoint, digest, recipe)
    print(json.dumps(result, indent=2))
