"""Completion-only LoRA SFT and paired generation on the fixed HW4 split."""

import argparse
import hashlib
import json
import math
import shutil
import sqlite3
import tempfile
from contextlib import closing, nullcontext
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model

from .competition_data import INPUT_COLUMNS, ROOT, load_split, score_predictions
from .inference import MODELS, LocalModel, extract_answer, make_prompt, pilot_rows, predict
from .reasoning_targets import accepted_targets, target_folder

BASE = "google/gemma-3-4b-it"
REV = MODELS["gemma"][1]
SEED, ACCUM, LR = 42, 8, 2e-5
REFERENCE_RUN = "357173132c45abfc"
SUBMISSION_SHA256 = "63381b354bbd68b47c1b3046293daaa47b39421582dae62bc2637f3f44ea541f"


def experiment():
    digest = hashlib.sha256(Path(__file__).read_bytes())
    digest.update((target_folder().name + version("peft")).encode())
    return ROOT / "runs" / "part2" / digest.hexdigest()[:16]


def training_example(tokenizer, prompt, target):
    user = [{"role": "user", "content": prompt}]
    assistant = {"role": "assistant", "content": target}
    prefix = tokenizer.apply_chat_template(user, add_generation_prompt=True, return_dict=False)
    ids = tokenizer.apply_chat_template(user + [assistant], add_generation_prompt=False, return_dict=False)
    if ids[:len(prefix)] != prefix:
        raise ValueError("Chat template changed at assistant boundary")
    end = ids.index(tokenizer.convert_tokens_to_ids("<end_of_turn>"), len(prefix))
    return torch.tensor(ids[:end+1], dtype=torch.long), len(prefix)


def completion_loss(model, example):
    ids, start = example
    ids = ids.to("mps")
    # Position i predicts token i+1. Project only positions predicting the reply and end of turn.
    target = ids[start:]
    logits = model(input_ids=ids[:-1].unsqueeze(0), use_cache=False, logits_to_keep=len(target)).logits[0]
    return F.cross_entropy(logits.float(), target, reduction="sum")


def attach_lora(engine):
    n = engine.model.config.text_config.num_hidden_layers
    layers = [f"language_model.layers.{i}.self_attn.{projection}"
              for i in range(n-8, n) for projection in ("q_proj", "v_proj")]
    names = [name for name, _ in engine.model.named_modules() if any(name.endswith(x) for x in layers)]
    if len(names) != 16:
        raise ValueError(f"Expected 16 language attention projections, found {len(names)}")
    cfg = LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16, lora_dropout=0.0,
                     target_modules=names, bias="none")
    model = get_peft_model(engine.model, cfg)
    model.peft_config["default"].base_model_name_or_path = BASE
    model.peft_config["default"].revision = REV
    params = [(name, p) for name,p in model.named_parameters() if p.requires_grad]
    if len(params) != 32 or any(".lora_" not in name for name, _ in params):
        raise RuntimeError("Unexpected trainable parameters")
    return model


@torch.inference_mode()
def probe(model, example):
    ids, start = example
    return model(input_ids=ids[:start].unsqueeze(0).to("mps"), use_cache=False,
                 logits_to_keep=1).logits[0,-1].float().cpu()


def fit(pilot=False):
    torch.manual_seed(SEED)
    torch.mps.manual_seed(SEED)
    train, _, _ = load_split()
    if len(train) != 1297:
        raise ValueError("Unexpected training partition")
    targets = accepted_targets(train, pilot)
    ordered = train.loc[list(targets), INPUT_COLUMNS].sample(frac=1, random_state=SEED)
    if pilot:
        ordered = ordered.iloc[:ACCUM]
    steps = math.ceil(len(ordered) / ACCUM)
    if not steps:
        raise ValueError("No worked training solutions passed the filter.")
    folder = experiment() / ("pilot" if pilot else "train")
    folder.mkdir(parents=True, exist_ok=True)
    last = folder / f"step-{steps:03d}"
    if last.is_dir():
        return json.loads((last/"metrics.json").read_text())

    engine = LocalModel("gemma")
    examples = []
    for row in ordered.itertuples():
        prompt, _ = make_prompt("few_shot", row.Index, row, train)
        examples.append(training_example(engine.tokenizer, prompt, targets[row.Index]))
    max_len = max(len(ids) for ids, _ in examples)
    if max_len > 1024:
        raise ValueError(f"Longest training conversation needs {max_len} tokens")
    midpoint = math.ceil(steps/2)
    half = folder / f"step-{midpoint:03d}"
    start = 0
    if half.is_dir():
        model = PeftModel.from_pretrained(engine.model, half/"adapter", is_trainable=True)
        start = midpoint
    else:
        model = attach_lora(engine)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=0)
    elapsed = 0.
    if start:
        optimizer.load_state_dict(torch.load(half/"optimizer.pt", map_location="cpu", weights_only=True))
        elapsed = json.loads((half/"metrics.json").read_text())["training_seconds"]
    if pilot:
        model.eval()
        before = probe(model, examples[0])
    model.train()
    torch.mps.synchronize()
    clock = perf_counter()
    for step in range(start+1, steps+1):
        group = examples[(step-1)*ACCUM:step*ACCUM]
        tokens = sum(len(ids)-boundary for ids,boundary in group)
        optimizer.zero_grad(set_to_none=True)
        total_loss = torch.zeros((),device="mps")
        for example in group:
            loss = completion_loss(model, example) / tokens
            loss.backward()
            total_loss += loss.detach()
        norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        optimizer.step()
        if step in (midpoint, steps):
            torch.mps.synchronize()
            elapsed += perf_counter()-clock
            metrics = dict(step=step, rows=min(step*ACCUM,len(ordered)), training_seconds=elapsed,
                           last_group_loss=total_loss.item(), grad_norm=norm.item(),
                           max_train_tokens=max_len, trainable_parameters=sum(p.numel() for p in params),
                           revision=REV, seed=SEED, rank=8, alpha=16, learning_rate=LR,
                           accumulation=ACCUM, supervised_tokens_in_last_group=tokens, accepted=len(targets))
            checkpoint = folder/f"step-{step:03d}"
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                staging = Path(tmp)/"checkpoint"
                model.save_pretrained(staging/"adapter", save_embedding_layers=False)
                torch.save(optimizer.state_dict(), staging/"optimizer.pt")
                if pilot:
                    model.eval()
                    after = probe(model,examples[0])
                    with model.disable_adapter():
                        disabled = probe(model,examples[0])
                    torch.testing.assert_close(before, disabled, atol=0, rtol=0)
                    metrics["logit_change"] = (after-before).abs().max().item()
                    if not metrics["logit_change"] > 0 or not metrics["grad_norm"] > 0:
                        raise RuntimeError("Pilot optimizer step did not affect the model")
                    torch.save({"enabled":after, "disabled":disabled, "id":ordered.index[0]}, staging/"probe.pt")
                (staging/"metrics.json").write_text(json.dumps(metrics,indent=2))
                staging.rename(checkpoint)
            print(f"Saved {checkpoint.name} after {elapsed:.1f}s",flush=True)
            clock = perf_counter()
    return metrics


def verify_pilot():
    folder = experiment()/"pilot"/"step-001"
    train, _, _ = load_split()
    engine = LocalModel("gemma")
    engine.model = PeftModel.from_pretrained(engine.model, folder/"adapter").eval()
    saved = torch.load(folder/"probe.pt", map_location="cpu", weights_only=True)
    targets = accepted_targets(train, pilot=True)
    uid = saved["id"]
    prompt, _ = make_prompt("few_shot", uid, train.loc[uid, INPUT_COLUMNS], train)
    example = training_example(engine.tokenizer, prompt, targets[uid])
    # Keep these timing queries outside the entire teacher pilot.
    held_out = train.drop(pilot_rows(train, train.skill.nunique()).index)
    inputs = pilot_rows(held_out, 6)
    checks = {}
    for name in ("disabled", "enabled"):
        with engine.model.disable_adapter() if name=="disabled" else nullcontext():
            torch.testing.assert_close(probe(engine.model, example), saved[name], atol=0, rtol=0)
            records = generate_rows(engine, inputs, train, folder/"timing.sqlite", name)
            scored = score_predictions(train.loc[inputs.index], records.prediction)
            checks[name] = dict(rows=len(inputs), seconds=records.seconds.sum(),
                                correct=int(scored.correct.sum()), invalid=int(scored.prediction.isna().sum()))
    result = {"reload_logits_exact":True, "generation":checks}
    (folder/"verification.json").write_text(json.dumps(result,indent=2))
    return result


def generate_attempt(engine, prompt, budget):
    if budget == 256:
        return predict(engine, "few_shot", prompt)
    start = perf_counter()
    raw, tokens, truncated = engine.generate(prompt, budget)
    return dict(raw=raw, tokens=tokens, truncated=truncated, prediction=extract_answer(raw),
                seconds=perf_counter()-start)


def generate_rows(engine, inputs, train, database, key, budget=256):
    with closing(sqlite3.connect(database)) as db:
        db.execute("CREATE TABLE IF NOT EXISTS predictions (key TEXT, id TEXT, record TEXT, PRIMARY KEY(key,id))")
        records = {i:json.loads(r) for i,r in db.execute("SELECT id,record FROM predictions WHERE key=?", (key,))}
        for row in inputs[INPUT_COLUMNS].itertuples():
            if row.Index in records:
                continue
            prompt, demos = make_prompt("few_shot", row.Index, row, train)
            record = dict(demos=demos, **generate_attempt(engine, prompt, budget))
            with db:
                db.execute("INSERT INTO predictions VALUES (?,?,?)",(key,row.Index,json.dumps(record,ensure_ascii=False)))
            records[row.Index] = record
    return pd.DataFrame.from_dict(records,orient="index").loc[inputs.index]


def evaluate():
    train, inputs, gold = load_split()
    root = experiment()
    report = root/"validation"
    report.mkdir(parents=True, exist_ok=True)
    accepted = len(accepted_targets(train, pilot=False))
    steps = math.ceil(accepted / ACCUM)
    paths = {label: root/"train"/f"step-{step:03d}"/"adapter"
             for label,step in (("midpoint", math.ceil(steps/2)), ("final",steps))}
    engine = LocalModel("gemma")
    engine.model = PeftModel.from_pretrained(engine.model, paths["midpoint"], adapter_name="midpoint").eval()
    engine.model.load_adapter(paths["final"], adapter_name="final")
    summary, details = [], []
    for label in ("disabled", "midpoint", "final"):
        if label != "disabled":
            engine.model.set_adapter(label)
        engine.model.eval()
        weight_id = REV if label=="disabled" else hashlib.sha256((paths[label]/"adapter_model.safetensors").read_bytes()).hexdigest()
        with engine.model.disable_adapter() if label=="disabled" else nullcontext():
            frame = generate_rows(engine, inputs, train, report/"predictions.sqlite", f"{label}/few_shot/{weight_id}")
        policies = {"few_shot": frame}
        if label in ("disabled", "final"):
            retried = frame.copy()
            eligible = frame.truncated & frame.prediction.isna()
            if eligible.any():
                with engine.model.disable_adapter() if label=="disabled" else nullcontext():
                    extra = generate_rows(engine, inputs.loc[eligible], train, report/"predictions.sqlite",
                                          f"{label}/few_shot/{weight_id}/512", budget=512)
                for column in ("prediction", "tokens", "truncated", "raw"):
                    retried.loc[eligible, column] = extra[column]
                retried.loc[eligible, "seconds"] += extra.seconds
            policies["few_shot_retry512"] = retried
        for method, result in policies.items():
            detail = score_predictions(gold, result.prediction)
            details.append(detail.assign(adapter=label, method=method))
            summary.append(dict(adapter=label, method=method, correct=int(detail.correct.sum()), total=len(gold),
                                accuracy=detail.correct.mean(), invalid=int(detail.prediction.isna().sum()),
                                truncated=int(result.truncated.sum()), median_tokens=result.tokens.median(),
                                seconds=result.seconds.sum(), delta_vs_211=int(detail.correct.sum())-211))
            print(f"{label}/{method}: {summary[-1]['correct']}/{len(gold)}", flush=True)
    rows = pd.concat(details).reset_index()
    rows.to_csv(report/"per_id.csv",index=False)
    rows.groupby(["adapter","method","skill"]).correct.agg(["sum","size","mean"]).to_csv(report/"per_skill.csv")
    paired = rows.pivot(index="id",columns=["adapter","method"],values="correct")
    refs = ROOT/"runs"/"part1"/"predictions.sqlite"
    baseline = None
    if refs.exists():
        with closing(sqlite3.connect(f"file:{refs}?mode=ro",uri=True)) as db:
            old = db.execute("SELECT id,payload FROM predictions WHERE version=? AND phase='validation' AND method='few_shot' AND model='gemma'",(REFERENCE_RUN,)).fetchall()
        if old:
            baseline = score_predictions(gold,pd.Series({i:json.loads(r)["prediction"] for i,r in old})).correct
            if baseline.sum()!=211:
                raise ValueError("Frozen Part 1 reference mismatch.")
    for entry in summary:
        after = paired[entry["adapter"],entry["method"]]
        for ref,before in (("disabled",paired["disabled",entry["method"]]),("part1",baseline)):
            if before is not None:
                entry[f"fixes_vs_{ref}"] = int((~before & after).sum())
                entry[f"regressions_vs_{ref}"] = int((before & ~after).sum())
    board = pd.DataFrame(summary).sort_values(["correct","seconds"],ascending=[False,True])
    board.to_csv(report/"summary.csv",index=False)
    winner = board[(board.adapter=="final") & (board.method=="few_shot_retry512")].iloc[0]
    checkpoint = paths["final"]
    digest = hashlib.sha256((checkpoint/"adapter_model.safetensors").read_bytes()).hexdigest()
    selected = dict(checkpoint=str(checkpoint.relative_to(ROOT)), model=f"step{steps}", policy="retry512",
                    method="few_shot", generation="greedy", correct=int(winner.correct), total=len(gold),
                    reference_correct=211, base=BASE, revision=REV, weight_sha256=digest)
    (report/"selection.json").write_text(json.dumps(selected, indent=2))
    if digest == SUBMISSION_SHA256:
        shutil.copyfile(ROOT/"MODEL_CARD.md", checkpoint/"README.md")
    return selected


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=["pilot","verify","train","evaluate"])
    stage = parser.parse_args().stage
    result = {"pilot": lambda: fit(True), "verify":verify_pilot, "train":fit, "evaluate":evaluate}[stage]()
    print(json.dumps(result,indent=2))
