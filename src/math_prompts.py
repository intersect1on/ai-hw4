"""Prompts, fitting demonstrations and cached model calls for the reviewed Gemma recipe."""
import hashlib
import json
import os
import re
import sqlite3
from contextlib import closing
from importlib.metadata import version
from itertools import zip_longest
from time import perf_counter

import pandas as pd
import torch
from peft import PeftModel

from . import finetune as sft
from .competition_data import ROOT, canonical_answer, load_split
from .expression_reader import interpret
from .gemma_submission import frozen_recipe
from .inference import FORMAT, MODELS, REASON, LocalModel, extract_answer, run_version
from .reasoning_targets import target_folder

RUNS = ROOT / "runs/strategy_search"
SEED = 1206
CODE = """Запиши один короткий вираз для точного калькулятора мовою Python. Використай числа та зв’язки з умови. Обчислить калькулятор. Виведи тільки вираз без пояснень.
Доступні + - * / // % **, дужки, порівняння, списки, sum, len, min, max, abs, gcd, lcm, sqrt. Для шкільного округлення є round_half_up(число, позиція), де від’ємна позиція округлює ліворуч від коми. Для підрахунку можна використовувати sum з однією змінною зі списку. За замовчуванням відповідь записується цілим або десятковим числом. Для звичайного дробу використай зовні frac(вираз), доступні також numerator і denominator. Зверни увагу, яку саме величину запитано."""


PLAN = """Спочатку визнач, яку саме величину й у якому вигляді просять у задачі. Потім доручи обчислення точному калькулятору. Відповідай у двох рядках:
Мета: коротко словами
Вираз: один вираз Python з числами умови
Калькулятор знає + - * / // % **, порівняння, списки, sum, len, min, max, abs, gcd, lcm, sqrt, numerator, denominator. nearest(x, step) повертає найближче кратне додатному кроку step. У разі однакової відстані округлює від нуля. Дозволено sum з однією змінною зі списку. Зовнішня функція frac(вираз) повертає скорочений звичайний дріб, dec(вираз) — десятковий запис. Звичайне ділення за замовчуванням дає десятковий запис. Не використовуй невідомі змінні, присвоєння чи рівняння."""


def planned_expression(raw):
    """Read the expression the model labelled, even if it then prints its own arithmetic."""
    markers = list(re.finditer(r"(?im)^[ \t]*\**(?:Вираз|Expression)\**[ \t]*:[ \t]*\**", raw))
    if not markers:
        return interpret(raw)
    body = raw[markers[-1].end():].strip()
    if body.startswith("```"):
        fenced = re.match(r"^```(?:python)?[ \t]*\n(.*?)\n```", body, re.S | re.I)
        return interpret(fenced[1] if fenced else body)
    first = body.splitlines()[0].strip() if body else ""
    result = interpret(first)
    if result[0] is not None or "\n" not in body:
        return result
    # A single parenthesized expression may deliberately span multiple lines.
    return interpret(body)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def selected_adapter():
    published = ROOT / "models/hw4-step128"
    if not published.is_dir():
        return frozen_recipe()
    weights = sha((published / "adapter_model.safetensors").read_bytes())
    config = sha((published / "adapter_config.json").read_bytes())
    if (weights != sft.SUBMISSION_SHA256 or run_version() != sft.REFERENCE_RUN
            or config != "71f6d0cc8bf538b0f1316f8e20e0c0d4dbc9a597013508a20339707ce50938e7"):
        raise ValueError("The published adapter or inference environment differs from step 128")
    return published, weights, "762059637dd2784b9423134dd52eb34ca65befdc0f5ec6f7e169a6e6b75331d5"


def historical():
    path = target_folder() / "solutions.sqlite"
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as db:
        return {i: json.loads(r) for i, r in db.execute("SELECT id,record FROM solutions")}


def shape(statement):
    return re.sub(r"\d+", "#", " ".join(statement.casefold().split()))


def grams(text):
    text = f" {text} "
    return {text[i:i+3] for i in range(len(text)-2)}


class Neighbors:
    """Rank same-skill fitting examples using public wording and digit lengths."""
    def __init__(self, pool):
        self.skills = {}
        for uid, row in pool.iterrows():
            pattern = shape(row.statement)
            widths = tuple(map(len, re.findall(r"\d+",row.statement)))
            self.skills.setdefault(row.skill, []).append((uid, pattern, grams(pattern), widths))

    def rank(self, uid, row, allowed=None):
        pattern = shape(row.statement)
        query = grams(pattern)
        widths = tuple(map(len, re.findall(r"\d+",row.statement)))
        ranked = []
        for other, text, words, lengths in self.skills[row.skill]:
            if other == uid or (allowed is not None and other not in allowed):
                continue
            similarity = len(query & words) / max(1,len(query | words))
            distance = sum(abs(a-b) for a,b in zip_longest(widths,lengths,fillvalue=0))
            ranked.append((text != pattern, -similarity, distance, other))
        return [x[-1] for x in sorted(ranked)]


class Session:
    def __init__(self, name, db):
        self.name, self.db, self.engine = name, db, None
        self.checkpoint = None
        if name == "step128":
            self.checkpoint,digest,_ = selected_adapter()
            self.revision = sft.REV + "/" + digest
        else:
            self.revision = MODELS[name][1]
        self.key = f"{run_version()}/{self.revision}/native-greedy-v1"
        if self.checkpoint is not None:
            self.key += "/peft-"+version("peft")
        self.new_calls = 0
        db.execute("""CREATE TABLE IF NOT EXISTS generations
          (recipe TEXT, id TEXT, budget INTEGER, prompt_sha TEXT, payload TEXT,
           PRIMARY KEY(recipe,id,budget,prompt_sha))""")

    def ask(self, uid, prompt, budget, draw=None):
        recipe = self.key
        seed = None
        if draw is not None:
            seed = int(sha(f"{SEED}/{uid}/{draw}/{budget}".encode())[:8],16)
            recipe += f"/sample-t0.6-p0.9-k32/{seed}"
        key = (recipe, uid, budget, sha(prompt.encode()))
        hit = self.db.execute("SELECT payload FROM generations WHERE (recipe,id,budget,prompt_sha)=(?,?,?,?)",key).fetchone()
        if hit:
            return json.loads(hit[0])
        if perf_counter() >= float(os.environ.get("HW4_SEARCH_STOP","inf")):
            raise SystemExit(75)
        if self.engine is None:
            self.engine = LocalModel("gemma" if self.checkpoint else self.name)
            if self.checkpoint:
                self.engine.model = PeftModel.from_pretrained(self.engine.model,self.checkpoint,
                                                            adapter_name="original_sft").eval()
        start = perf_counter()
        if draw is None:
            raw,tokens,truncated = self.engine.generate(prompt,budget)
        else:
            torch.manual_seed(seed)
            torch.mps.manual_seed(seed)
            with torch.inference_mode():
                inputs = self.engine.tokenizer.apply_chat_template(
                    [{"role":"user","content":prompt}],add_generation_prompt=True,
                    tokenize=True,return_dict=True,return_tensors="pt").to("mps")
                output = self.engine.model.generate(**inputs,max_new_tokens=budget,do_sample=True,
                                                     temperature=0.6,top_p=0.9,top_k=32)
                new = output[0,inputs.input_ids.shape[1]:].tolist()
            eos = self.engine.model.generation_config.eos_token_id
            stop = eos if isinstance(eos,list) else [eos]
            raw = self.engine.tokenizer.decode(new,skip_special_tokens=True)
            tokens,truncated = len(new),len(new)==budget and new[-1] not in stop
        record = dict(raw=raw,tokens=tokens,truncated=truncated,seconds=perf_counter()-start)
        if draw is not None:
            record["seed"] = seed
        with self.db:
            self.db.execute("INSERT INTO generations VALUES (?,?,?,?,?)", (*key,json.dumps(record,ensure_ascii=False)))
        self.new_calls += 1
        return record


def bank_ids(pool):
    rows = pool.assign(pattern=pool.statement.map(shape)).sample(frac=1,random_state=SEED)
    anchors = rows.groupby(["skill","pattern"]).head(3).index.tolist()
    hard = [i for i,r in historical().items() if i in pool.index and
            r["attempts"][0]["prediction"] != canonical_answer(pool.at[i,"answer"])]
    return list(dict.fromkeys(anchors + sorted(hard)))


def root():
    return RUNS / "b6886f826a7a"


def save_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2))
    tmp.replace(path)


def library():
    pool, _, _ = load_split()
    folder = root() / "full_bank"
    folder.mkdir(parents=True,exist_ok=True)
    accepted, log = {}, []
    with closing(sqlite3.connect(RUNS/"generations.sqlite",timeout=60)) as db:
        session = Session("gemma",db)
        for uid in bank_ids(pool):
            row = pool.loc[uid]
            intro = CODE + "\n\nЗадача: "+row.statement+"\nПорада до навчального прикладу: "+" ".join(row.hints)
            prompt = intro+"\nВираз:"
            for attempt in (1,2):
                response = session.ask(uid,prompt,128)
                prediction,expr,computed = interpret(response["raw"])
                source_numbers = set(re.findall(r"\d+",row.statement))
                grounded = bool(source_numbers & set(re.findall(r"\d+",expr)))
                ok = (not response["truncated"] and computed and grounded and
                      prediction == canonical_answer(row.answer))
                log.append(dict(id=uid,skill=row.skill,attempt=attempt,accepted=ok,expression=expr,
                                output=prediction,computed=computed,grounded=grounded,seconds=response["seconds"]))
                if ok:
                    accepted[uid]=expr
                    break
                form = "звичайний дріб" if "/" in row.answer else "десятковий дріб" if any(c in row.answer for c in ".,") else "ціле число"
                prompt = (intro+"\nПопередня спроба:\n"+response["raw"]+
                          "\nПеревір обчислення і виправ вираз. Потрібна форма результату: "+form+
                          ". Не записуй готовий результат як константу. Надрукуй лише новий вираз.")
        plans = dict(accepted)
        for uid in bank_ids(pool):
            if uid in accepted:
                continue
            row = pool.loc[uid]
            prompt = PLAN+"\n\nЗадача: "+row.statement+"\nПоради до навчального прикладу: "+" ".join(row.hints)
            response = session.ask(uid,prompt,192)
            prediction,expr,computed = planned_expression(response["raw"])
            grounded = bool(set(re.findall(r"\d+",row.statement)) & set(re.findall(r"\d+",expr)))
            ok = not response["truncated"] and computed and grounded and prediction==canonical_answer(row.answer)
            log.append(dict(id=uid,skill=row.skill,attempt=3,accepted=ok,expression=expr,output=prediction,
                            computed=computed,grounded=grounded,seconds=response["seconds"]))
            if ok:
                plans[uid]=expr
        save_json(folder/"plans.json",plans)
        print(f"Plan-first rescue added {len(plans)-len(accepted)} examples.",flush=True)
        save_json(folder/"programs.json",accepted)
        pd.DataFrame(log).to_csv(folder/"attempts.csv",index=False)
        print(f"Verified examples: {len(accepted)}/{len(set(r['id'] for r in log))}, {session.new_calls} new calls.",flush=True)
    return accepted


def text_prompt(method, uid, row, pool, neighbors, worked):
    if method not in ("worked", "coached"):
        raise ValueError(method)
    ids = neighbors.rank(uid,row,allowed=worked if method=="worked" else None)[:2]
    parts = [REASON+" "+FORMAT]
    for i in ids:
        ex = pool.loc[i]
        body = f"Приклад: {ex.statement}\n"
        if method == "worked":
            body += worked[i]
        else:
            if method == "coached":
                body += "Пояснення до цього прикладу: "+" ".join(ex.hints[1:])+"\n"
            body += "Відповідь: "+ex.answer
        parts.append(body)
    parts.append(f"Тема: {row.skill_title}\nЗадача: {row.statement}")
    return "\n\n".join(parts), ids


def text_answer(session, uid, prompt, draw=None):
    first = session.ask(uid,prompt,256,draw)
    pred = extract_answer(first["raw"])
    retry = pred is None and first["truncated"]
    if retry:
        last = session.ask(uid,prompt,512,draw)
        pred = extract_answer(last["raw"])
    return dict(prediction=pred, seconds=first["seconds"]+(last["seconds"] if retry else 0),
                retry=retry, first_prediction=extract_answer(first["raw"]),
                prompt_sha=sha(prompt.encode()))


def program_answer(session, uid, row, pool, neighbors, programs):
    ids = neighbors.rank(uid,row,programs)[:2]
    sections = [CODE] + [f"Приклад: {pool.at[i,'statement']}\nВираз: {programs[i]}" for i in ids]
    sections.append(f"Тема: {row.skill_title}\nЗадача: {row.statement}\nВираз:")
    prompt = "\n\n".join(sections)
    response = session.ask(uid,prompt,128)
    answer,expr,computed = interpret(response["raw"])
    usable = computed and not response["truncated"]
    return dict(prediction=answer if usable else None, expression=expr, computed=computed,
                seconds=response["seconds"], demos=ids, prompt_sha=sha(prompt.encode()))


def plan_prompt(uid,row,pool,neighbors,plans):
    # The closest annotated example can teach the requested quantity and answer form
    # even when this skill has no verified expression in the bank.
    ids = neighbors.rank(uid,row)[:1]
    solved = neighbors.rank(uid,row,plans)
    ids += [i for i in solved if i not in ids][:1]
    sections = [PLAN]
    for i in ids:
        demo = pool.loc[i]
        part = (f"Навчальний приклад: {demo.statement}\nПорада для цього прикладу: {demo.hints[1]} "
                f"{demo.hints[2]}\nЧислова відповідь прикладу: {demo.answer}")
        if i in plans:
            part += "\nПеревірений вираз прикладу: "+plans[i]
        sections.append(part)
    sections.append(f"Нова задача: {row.statement}")
    return "\n\n".join(sections), ids


def plan_answer(session,uid,row,pool,neighbors,plans):
    prompt,ids = plan_prompt(uid,row,pool,neighbors,plans)
    first = session.ask(uid,prompt,192)
    answer,expr,computed = planned_expression(first["raw"])
    elapsed = first["seconds"]
    retry = answer is None or not computed or first["truncated"]
    if retry:
        repair = (prompt+"\n\nПопередня спроба:\n"+first["raw"]+
                  "\nКалькулятор не отримав результату обчислення. Перепиши розв’язок як один допустимий вираз "
                  "із конкретними числами. Останній рядок почни з «Вираз:».")
        second = session.ask(uid,repair,192)
        answer,expr,computed = planned_expression(second["raw"])
        if second["truncated"]:
            answer=None
        elapsed+=second["seconds"]
    return dict(prediction=answer if computed else None,seconds=elapsed,retry=retry,
                expression=expr,computed=computed,demos=ids,prompt_sha=sha(prompt.encode()))


def confirm_change(anchor, proposal, check):
    """Keep the control unless an independent reply confirms a different proposal."""
    a, b = anchor["prediction"], proposal["prediction"]
    disagree = a is not None and b is not None and a != b
    changed = a is None or (disagree and check["prediction"] == b)
    elapsed = anchor["seconds"] + proposal["seconds"] + (check["seconds"] if disagree else 0)
    return dict(prediction=b if changed else a, seconds=elapsed, disagreement=disagree)
