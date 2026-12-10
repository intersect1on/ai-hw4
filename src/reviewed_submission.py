"""Generate the frozen step-128 reviewed submission, or replay its validation decisions."""
import argparse
import fcntl
import json
import os
import sqlite3
import tempfile
from collections import Counter
from contextlib import closing
from pathlib import Path
from time import perf_counter

import pandas as pd

from . import fitting_examples as study
from . import analogy_tools as analogy
from . import disagreement_review as review
from . import gemma_submission as legacy
from . import math_prompts as search
from .competition_data import INPUT_COLUMNS, ROOT, load_split, score_predictions, write_submission
from .inference import extract_answer, make_prompt

RUNS = ROOT / "runs/reviewed_submission"
FILENAME = "part2-gemma-step128-reviewed.csv"
WINNER = "83860a5d1b5e"
COLUMNS = ["incumbent", "rechecked", "reviewed", "route"]


def digest(value):
    return search.sha(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode())


def readonly(path):
    return closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True))


class ReviewedGemma:
    def __init__(self, train):
        _, adapter, self.old_recipe = search.selected_adapter()
        programs = (search.root() / "full_bank/programs.json").read_bytes()
        self.plans = study.concrete_plans()
        self.programs = json.loads(programs)
        self.formulas = {r["id"]: r["formula"] for r in study.accepted(study.FITTING)}
        self.history = search.historical()
        worked = {i: [r["target"], r["demos"]] for i, r in self.history.items() if r["target"]}
        self.exposed = {i for uid, (_, demos) in worked.items() for i in (uid, *demos)}
        self.train = train
        self.neighbors = search.Neighbors(train)
        self.examples = analogy.FittingExamples(train, self.plans)
        self.prompts = review.Prompts(self.examples.visible, self.plans, self.history)
        frozen = dict(programs=search.sha(programs),
                      formulas=digest(self.formulas), worked=digest(worked))
        if frozen != dict(programs="6db9d23888081f635c87ac9f8077a93eebd54043dad4df44f483262208e75f03",
                          formulas="2b4250f9d6ad95f05e56669e1689a025b14b5ab0e71451c58794fc7c330987f4",
                          worked="7cccd1e99149e90fd60bcc7e540c003c48a1b59c2995ba7e0fe201a6e1cd0741"):
            raise ValueError("The fitting demonstrations differ from the selected validation run")
        if (set(self.history) != set(train.index) or not self.exposed <= set(train.index)
                or not (set(self.programs) | set(self.plans)) <= set(train.index)
                or not set(self.formulas) <= set(self.examples.visible.index)):
            raise ValueError("Unexpected fitting IDs in a demonstration library")
        self.selection = dict(**frozen, review=WINNER, plans=study.PLANS_DIGEST, adapter_sha256=adapter,
                              base=legacy.sft.BASE, revision=legacy.sft.REV, control_recipe=self.old_recipe,
                              runner=digest({name: search.sha(Path(__file__).with_name(name + ".py").read_bytes())
                                             for name in ("reviewed_submission", "disagreement_review", "analogy_tools",
                                                          "math_prompts", "fitting_examples", "expression_reader")}))

    def predict(self, session, uid, row):
        first, second, _, _ = study.live_pair(session, uid, row, self.train, self.neighbors, self.plans)
        if first is not None and first == second:
            return dict(incumbent=first, rechecked=first, reviewed=first, route="agreement")

        cases = self.examples.cases(uid, row, self.formulas)
        tool = analogy.checked_call(session, uid, row, self.examples, cases, self.formulas)
        checked = tool["prediction"]
        if checked is not None:
            return dict(incumbent=checked, rechecked=checked, reviewed=checked, route="already_verified")

        text = analogy.retrieved_answer(session, uid, row, self.examples, cases)["prediction"]
        sample = None
        if text is None or text not in (first, second):
            sample = search.text_answer(session, uid, self.examples.text_prompt(row, cases), draw=2)["prediction"]
        incumbent = study.resolve_text(first, second, text, sample)
        problem = review.Evidence(uid, row, self.examples)
        # The plan call above is already in the raw cache. Recover its actual expression and demo IDs.
        plan = search.plan_answer(session, uid, row, self.train, self.neighbors, self.plans)
        program = search.program_answer(session, uid, row, self.train, self.neighbors, self.programs)
        certified = {name: problem.verify_concrete(candidate) for name, candidate in (("plan", plan), ("program", program))}
        passed = {v["prediction"] for v in certified.values() if v is not None}
        masked, local = {}, {}
        if len(passed) != 1:
            masked = review.masked_attempt(session, uid, problem, self.prompts)
            if masked.get("prediction") is None:
                local = review.calibrate(session, uid, problem, self.examples, self.plans, self.history, self.exposed)
        rechecked, reviewed, route = review.choose(incumbent, certified, masked, local)
        return dict(incumbent=incumbent, rechecked=rechecked, reviewed=reviewed, route=route)


def test_inputs(fitting_ids, validation_ids):
    data = ROOT / "data"
    test = pd.read_csv(data/"test.csv", usecols=["id", *INPUT_COLUMNS], dtype=str, keep_default_na=False).set_index("id")
    sample = pd.read_csv(data/"sample_submission.csv", usecols=["id"], dtype=str, keep_default_na=False).id
    if (len(sample) != 3561 or not sample.is_unique or not test.index.is_unique or set(test.index) != set(sample)
            or set(sample).intersection(fitting_ids) or set(sample).intersection(validation_ids)):
        raise ValueError("Expected all 3,561 unique public sample IDs disjoint from the labeled split")
    return test.loc[sample, INPUT_COLUMNS]


def seed_test_controls(db, session, solver, inputs):
    """Reuse only the original raw reply for the identical prompt, checkpoint, ID and token budget."""
    path = legacy.RUN / "test/predictions.sqlite"
    counts = Counter(first=0, retries=0, complete=0, unparseable=0)
    if not path.is_file():
        return dict(counts)
    with readonly(path) as old:
        attempts = {(uid, key, budget): raw for uid, key, budget, raw in old.execute(
            "SELECT id,prompt_hash,budget,payload FROM attempts WHERE recipe=?", (solver.old_recipe,))}
    with db:
        for row in inputs.itertuples():
            uid = row.Index
            prompt, demos = make_prompt("few_shot", uid, row, solver.train)
            key = search.sha(prompt.encode())
            for budget in (256, 512):
                raw = attempts.get((uid, key, budget))
                if raw is None:
                    break
                reply = json.loads(raw)
                pred = extract_answer(reply["raw"])
                if reply["demos"] != demos or pred != reply["prediction"]:
                    break
                db.execute("INSERT OR IGNORE INTO generations VALUES (?,?,?,?,?)", (session.key, uid, budget, key, raw))
                counts["first" if budget == 256 else "retries"] += 1
                if budget == 512 or pred is not None or not reply["truncated"]:
                    counts["complete"] += 1
                    counts["unparseable"] += pred is None
                    break
    return dict(counts)


def predict_rows(db, session, solver, inputs, identity):
    db.execute("""CREATE TABLE IF NOT EXISTS decisions (
        run TEXT, id TEXT, record TEXT NOT NULL, PRIMARY KEY(run,id))""")
    results = {uid: json.loads(raw) for uid, raw in db.execute("SELECT id,record FROM decisions WHERE run=?", (identity,))}
    start, previous = perf_counter(), len(results)
    print(f"{previous}/{len(inputs)} final decisions already cached.", flush=True)
    if not set(results) <= set(inputs.index):
        raise ValueError("Cached decisions include an unexpected ID")
    try:
        for uid, row in inputs[INPUT_COLUMNS].iterrows():
            if uid in results:
                continue
            result = solver.predict(session, uid, row)
            with db:
                db.execute("INSERT INTO decisions VALUES (?,?,?)", (identity, uid, json.dumps(result)))
            results[uid] = result
            n = len(results)
            if n % 50 == 0 or n == len(inputs):
                remaining = (perf_counter()-start) * (len(inputs)-n) / (n-previous) / 3600
                print(f"{n}/{len(inputs)} complete, {session.new_calls} new calls, estimated {remaining:.1f} h remaining.", flush=True)
    except (KeyboardInterrupt, SystemExit):
        print(f"Saved {len(results)}/{len(inputs)} decisions and all completed generations. Repeat the command to resume.", flush=True)
        raise
    return pd.DataFrame.from_dict(results, orient="index").rename_axis("id").reindex(inputs.index)


def export(frame, data_dir, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    sample = pd.read_csv(data_dir/"sample_submission.csv", usecols=["id"], dtype=str, keep_default_na=False).id
    answers = frame.reviewed
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        pending = Path(tmp)/FILENAME
        write_submission(answers, pending, data_dir)
        actual = pd.read_csv(pending, dtype=str, keep_default_na=False)
        if (list(actual.columns) != ["id","answer"] or not actual.id.equals(sample)
                or actual.answer.tolist() != answers.reindex(sample).fillna("0").tolist()):
            raise ValueError("Submission failed the sample-order or canonical-answer round trip")
        checksum = search.sha(pending.read_bytes())
        dest = out_dir/FILENAME
        if dest.exists() and search.sha(dest.read_bytes()) != checksum:
            dest = dest.with_stem(f"{dest.stem}-{checksum[:12]}")
        pending.replace(dest)
    return dest, checksum


def test(solver, inputs, hours):
    start = perf_counter()
    os.environ["HW4_SEARCH_STOP"] = str(start + hours*3600)
    meta = dict(**solver.selection, test_inputs=search.sha(inputs.to_csv(lineterminator="\n").encode()))
    identity = digest(meta)
    folder = RUNS / identity[:16]
    folder.mkdir(parents=True, exist_ok=True)
    with (RUNS/"run.lock").open("a") as lock, closing(sqlite3.connect(RUNS/"predictions.sqlite", timeout=60)) as db:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another reviewed submission run is active.") from None
        search.save_json(folder/"recipe.json", meta)
        session = search.Session("step128", db)
        reused = seed_test_controls(db, session, solver, inputs)
        print(f"Matched complete Part 2 controls for {reused['complete']}/{len(inputs)} test IDs.", flush=True)
        results = predict_rows(db, session, solver, inputs, identity)
        dest, checksum = export(results, ROOT/"data", ROOT/"submissions")
        summary = dict(file=str(dest.relative_to(ROOT)), rows=len(results), sha256=checksum, recipe=identity,
                       adapter_sha256=meta["adapter_sha256"], routes=dict(Counter(results.route)),
                       zero_fallbacks=int(results.reviewed.isna().sum()), reused_controls=reused,
                       new_generations_this_invocation=session.new_calls, wall_seconds_this_invocation=perf_counter()-start)
        search.save_json(folder/"submission.json", summary)
        print(json.dumps(summary, indent=2), flush=True)


class Replay(search.Session):
    """Measure archived inference time once per distinct call, including fitting-side calibration."""
    def __init__(self, db, anchors):
        super().__init__("step128", db)
        self.anchors = anchors
        self.seen = set()
        self.seconds = Counter()
        self.calls = Counter()

    def ask(self, uid, prompt, budget, draw=None):
        try:
            raw = super().ask(uid, prompt, budget, draw)
        except SystemExit as exc:
            raise RuntimeError(f"Missing archived generation for {uid}, budget {budget}, draw {draw}") from exc
        prompt_hash = search.sha(prompt.encode())
        key = uid, prompt_hash, budget, draw
        if key not in self.seen:
            self.seen.add(key)
            group = "reusable_control" if draw is None and self.anchors.get(uid) == prompt_hash else "other"
            self.seconds[group] += raw["seconds"]
            self.calls[group] += 1
        return raw


def verify(solver, valid, gold, inputs, live):
    # No cache miss may trigger generation before the independent comparison below.
    os.environ["HW4_SEARCH_STOP"] = "0"
    anchors = {uid: search.sha(make_prompt("few_shot", uid, row, solver.train)[0].encode()) for uid,row in valid.iterrows()}
    with closing(sqlite3.connect(":memory:")) as db:
        session = Replay(db, anchors)
        for base in (search.RUNS, study.RUNS, (ROOT / "runs/disagreement_review")):
            with readonly(base/"generations.sqlite") as old, db:
                rows = old.execute("SELECT recipe,id,budget,prompt_sha,payload FROM generations WHERE recipe=? OR recipe GLOB ?",
                                   (session.key, session.key+"/sample-*"))
                db.executemany("INSERT OR IGNORE INTO generations VALUES (?,?,?,?,?)", rows)
        frame = predict_rows(db, session, solver, valid, "validation")
        if not predict_rows(db, session, solver, valid, "validation").equals(frame):
            raise ValueError("Resuming complete per-ID decisions changed the output")
        calls, seconds = dict(session.calls), dict(session.seconds)
    reference = pd.read_csv((ROOT / "runs/disagreement_review")/WINNER/"validate/per_id.csv", dtype=str, keep_default_na=False,
                            usecols=["id",*COLUMNS]).set_index("id")[COLUMNS].sort_index()
    if search.sha(reference.to_csv(lineterminator="\n").encode()) != "47886f98c2c3f78f3b7773d462426094f5b5e66ff7c878fbc799c83135b50ee8":
        raise ValueError("Saved winning validation decisions changed")
    pd.testing.assert_frame_equal(frame[COLUMNS].fillna("").sort_index(), reference, check_dtype=False)
    scores = {name:int(score_predictions(gold, frame[name]).correct.sum()) for name in COLUMNS[:3]}
    if scores != {"incumbent":223,"rechecked":228,"reviewed":229}:
        raise ValueError(f"Unexpected fixed-split scores {scores}")
    with closing(sqlite3.connect(":memory:")) as db:
        control_status = seed_test_controls(db, search.Session("step128", db), solver, inputs)
    result = dict(scores=scores, routes=dict(Counter(frame.route)), unique_validation_calls=calls,
                  validation_generation_seconds=seconds, test_control_cache=control_status)
    if live:
        os.environ.pop("HW4_SEARCH_STOP", None)
        uid = min(reference.index[reference.route.eq("rechecked")])
        with closing(sqlite3.connect(":memory:")) as db:
            session = search.Session("step128", db)
            start = perf_counter()
            rec = solver.predict(session, uid, valid.loc[uid, INPUT_COLUMNS])
            if any(rec[k] != reference.at[uid,k] for k in COLUMNS):
                raise ValueError(f"Live validation prediction or decision path differed on {uid}")
            result["live_validation"] = dict(id=uid, route=rec["route"], generations=session.new_calls, seconds=perf_counter()-start)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["verify","validate","test"])
    cli.add_argument("--hours", type=float, default=9.5)
    cli.add_argument("--live", action="store_true", help="Also regenerate one validation decision from scratch in verify mode.")
    args = cli.parse_args()
    if not 0 < args.hours <= 10 or (args.live and args.mode != "verify"):
        cli.error("Use a budget above zero and at most ten hours. --live applies to verify.")
    train, valid, gold = load_split()
    solver = ReviewedGemma(train)
    if args.mode == "validate":
        RUNS.mkdir(parents=True, exist_ok=True)
        os.environ["HW4_SEARCH_STOP"] = str(perf_counter() + 3600 * args.hours)
        with closing(sqlite3.connect(RUNS / "validation.sqlite")) as db:
            session = search.Session("step128", db)
            frame = predict_rows(db, session, solver, valid, digest(["validation", solver.selection]))
        for name in COLUMNS[:3]:
            print(f"{name}: {score_predictions(gold, frame[name]).correct.sum()}/{len(valid)}")
    elif args.mode == "verify":
        inputs = test_inputs(train.index, valid.index)
        verify(solver, valid, gold, inputs, args.live)
    else:
        test(solver, test_inputs(train.index, valid.index), args.hours)
