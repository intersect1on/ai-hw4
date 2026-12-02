"""Local Gemma inference for the Part 1 notebook."""

import gc
import hashlib
import json
import os
import re
import sqlite3
from contextlib import closing
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch
from tqdm.auto import tqdm
from transformers import AutoTokenizer, Gemma3ForConditionalGeneration

from .competition_data import INPUT_COLUMNS, ROOT, canonical_answer

MODELS = {
    "gemma": ("gemma-3-4b-it", "093f9f388b31de276ce2de164bdc2081324b9767"),
    "mamay": ("mamaylm-4b-it", "d412311be458242624cf1206c0679fa2fd0defdb"),
}
BASELINES = ("direct", "reasoning", "few_shot")
LIMITS = {"direct": 32, "reasoning": 256, "few_shot": 256}
RUNS = ROOT / "runs" / "part1"
FORMAT = "Запиши число без одиниць. Врахуй, що саме запитують. Для десяткового числа став крапку, для звичайного дробу запиши скорочений a/b."
REASON = "Стисло покажи обчислення. Заверши окремим рядком «Відповідь: <число>»."


def run_version():
    digest = hashlib.sha256()
    for path in (Path(__file__), ROOT/"src/competition_data.py",
                 ROOT/"src/validation_ids.txt", ROOT/"data/train.csv"):
        digest.update(path.read_bytes())
    for package in ("torch", "transformers", "tokenizers"):
        digest.update(version(package).encode())
    return digest.hexdigest()[:16]


def pilot_rows(train, count=24):
    shuffled = train.sample(frac=1, random_state=42)
    diverse = shuffled.loc[~shuffled.skill.duplicated()]
    rest = shuffled.drop(diverse.index)
    return pd.concat([diverse, rest]).iloc[:count][INPUT_COLUMNS]


def _grams(text):
    text = " " + " ".join(text.casefold().split()) + " "
    return {text[i:i+3] for i in range(len(text)-2)}


def demonstrations(train, query_id, row):
    candidates = train.loc[train.skill.eq(row.skill) & (train.index != query_id)]
    query = _grams(row.statement)
    def distance(item):
        uid, statement = item
        grams = _grams(statement)
        return (-len(query & grams) / max(len(query | grams), 1), uid)
    ranked = sorted(candidates.statement.items(), key=distance)
    first_id, first_text = ranked[0]
    shape = lambda s: re.sub(r"\d+", "#", s.casefold())
    second_id = next((uid for uid, s in ranked[1:] if shape(s) != shape(first_text)), ranked[1][0])
    return [first_id, second_id]


def make_prompt(method, uid, row, train):
    question = f"Тема: {row.skill_title}\nЗадача: {row.statement}"
    ids = []
    instruction = "Дай тільки числову відповідь." if method == "direct" else REASON
    sections = [instruction + " " + FORMAT]
    if method == "few_shot":
        ids = demonstrations(train, uid, row)
        for example in train.loc[ids].itertuples():
            sections.append(f"Приклад: {example.statement}\nВідповідь: {example.answer}")
    return "\n\n".join(sections + [question]), ids


def extract_answer(output):
    text = output.strip().replace("**Відповідь:**", "Відповідь:").replace("**Відповідь**:", "Відповідь:").replace(r"\(", "").replace(r"\)", "").strip()
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return None
    if lines[-1].startswith("**") and lines[-1].endswith("**"):
        lines[-1] = lines[-1][2:-2].strip()
    marker = re.fullmatch(r"Відповідь\s*:\s*(.+)", lines[-1], flags=re.I)
    if not marker and len(lines) != 1:
        return None
    token = (marker[1] if marker else lines[0]).strip().strip("$").strip()
    if token.startswith("**") and token.endswith("**"):
        token = token[2:-2].strip()
    token = re.sub(r"\\(?:d?frac)\{(-?\d+)\}\{(\d+)\}", r"\1/\2", token)
    boxed = re.fullmatch(r"\\boxed\{([^{}]+)\}", token)
    return canonical_answer((boxed[1] if boxed else token).removesuffix("."))


class LocalModel:
    def __init__(self, name):
        folder, revision = MODELS[name]
        path = Path(os.environ.get("HW4_MODEL_DIR", ROOT / "models")) / folder
        for shard in ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"):
            meta = path / ".cache/huggingface/download" / (shard + ".metadata")
            if meta.exists() and meta.read_text().splitlines()[0] != revision:
                raise ValueError(f"{shard} has a different download revision from {revision}")
        if not torch.backends.mps.is_available():
            raise RuntimeError("The BF16 experiment needs an accessible MPS GPU.")
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = Gemma3ForConditionalGeneration.from_pretrained(
            path, dtype=torch.bfloat16, device_map={"": "mps"}, local_files_only=True
        ).eval()
        parameter = next(self.model.parameters())
        if parameter.device.type != "mps" or parameter.dtype != torch.bfloat16:
            raise RuntimeError("Unexpected model device or dtype")

    @torch.inference_mode()
    def generate(self, prompt, limit):
        inputs = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], add_generation_prompt=True,
            tokenize=True, return_dict=True, return_tensors="pt"
        ).to("mps")
        output = self.model.generate(**inputs, max_new_tokens=limit, do_sample=False)
        new = output[0, inputs.input_ids.shape[1]:].tolist()
        eos = self.model.generation_config.eos_token_id
        stops = eos if isinstance(eos, list) else [eos]
        return self.tokenizer.decode(new, skip_special_tokens=True), len(new), len(new) == limit and new[-1] not in stops


def predict(engine, method, prompt):
    start = perf_counter()
    raw, tokens, truncated = engine.generate(prompt, LIMITS[method])
    return dict(raw=raw, prediction=extract_answer(raw), truncated=truncated,
                tokens=tokens, seconds=perf_counter()-start)


def run_model(name, methods, inputs, train, phase, *, directory=RUNS):
    """Commit each row before proceeding. Fully cached calls never allocate model weights."""
    inputs = inputs[INPUT_COLUMNS]
    directory.mkdir(parents=True, exist_ok=True)
    stamp = run_version()
    result = {}
    engine = None
    try:
        with closing(sqlite3.connect(directory/"predictions.sqlite", timeout=60)) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS predictions (
                version TEXT, phase TEXT, model TEXT, method TEXT, id TEXT, prompt_hash TEXT, payload TEXT,
                PRIMARY KEY(version, phase, model, method, id, prompt_hash))""")
            for method in methods:
                records = []
                for row in tqdm(inputs.itertuples(), total=len(inputs), miniters=50, leave=False, desc=f"{phase} {name}/{method}"):
                    uid = row.Index
                    prompt, demo_ids = make_prompt(method, uid, row, train)
                    key = (stamp, phase, name, method, uid, hashlib.sha256(prompt.encode()).hexdigest())
                    cached = db.execute("""SELECT payload FROM predictions WHERE
                        (version, phase, model, method, id, prompt_hash) = (?,?,?,?,?,?)""", key).fetchone()
                    if cached:
                        record = json.loads(cached[0])
                    else:
                        if engine is None:
                            engine = LocalModel(name)
                        record = predict(engine, method, prompt)
                        record.update(id=uid, demos=demo_ids)
                        with db:
                            db.execute("INSERT OR IGNORE INTO predictions VALUES (?,?,?,?,?,?,?)",
                                       (*key, json.dumps(record, ensure_ascii=False)))
                    records.append(record)
                result[(name, method)] = pd.DataFrame(records).set_index("id")
    finally:
        del engine
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    return result
