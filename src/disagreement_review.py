"""Review conflicting model answers using independently checked fitting examples."""
import tokenize

from . import analogy_tools as tools
from . import math_prompts as search
from .competition_data import INPUT_COLUMNS, canonical_answer
from .expression_reader import interpret
from .inference import make_prompt

METHODS = ("plan", "two_examples", "worked")
MASKED = """У новій задачі числа замінено буквами. Прочитай умову, визнач запитану величину і спосіб запису відповіді з прикладів. Спочатку назви мету одним рядком, потім напиши один рядок «Формула: вираз». Використай букви з умови для її даних. Обчислення виконає точний калькулятор.
Доступні + - * / // % **, sum, len, min, max, gcd, lcm, numerator, denominator. nearest(x, step) округлює до кратного кроку, половини від нуля. Зовнішня frac(x) або frac(x, y) повертає скорочений звичайний дріб. Звичайне ділення повертає десятковий запис. Збережи саме запитану форму."""


def slot_expression(expression, values):
    """Relabel input literals in Gemma's own expression for replay on other examples."""
    slots = {}
    for slot, value in zip(tools.SLOTS, values):
        slots[value] = None if value in slots else slot
    parts = []
    changed = False
    for kind, token in tools.formula_tokens(expression):
        if kind == tokenize.NUMBER and canonical_answer(token) in slots:
            name = slots[canonical_answer(token)]
            if name is None:
                return None
            kind, token = tokenize.NAME, name
            changed = True
        parts.append((kind, token))
    return tokenize.untokenize(parts).strip() if changed else None


class Evidence:
    def __init__(self, uid, row, examples):
        self.row, self.rows = row, examples.rows
        self.values, self.symbols = tools.quantities(row.statement)
        cases = examples.cases(uid, row, {})
        self.visible = cases.shown + cases.feedback + cases.hidden
        self.blind = cases.audit
        self.ids = self.visible + self.blind

    def eligible(self, demos=()):
        if len(self.ids) < 4 or not self.blind:
            return False
        # A legacy prompt can have used one of today's reserved fitting examples.
        # Require a reserved input tuple that this specific candidate never saw.
        shown = {tools.quantities(self.rows.at[i, "statement"])[0] for i in demos}
        independent = any(tools.quantities(self.rows.at[i, "statement"])[0] not in shown for i in self.blind)
        return independent and len({canonical_answer(self.rows.at[i, "answer"]) for i in self.ids}) >= 2

    def verify_concrete(self, result):
        predicted = result["prediction"]
        if not predicted or not self.eligible(result["demos"]):
            return None
        original, _, computed = interpret(result["expression"])
        formula = slot_expression(result["expression"], self.values)
        if (not computed or original != predicted or not formula
                or tools.calculate(formula, self.values) != original
                or tools.mismatch(formula, self.ids, self.rows) is not None):
            return None
        return dict(prediction=original, formula=formula, expression=result["expression"])


class Prompts:
    def __init__(self, pool, plans, historical):
        self.pool = pool
        self.neighbors = search.Neighbors(pool)
        allowed = set(pool.index)
        self.plans = {i: expr for i, expr in plans.items() if i in allowed}
        self.worked = {i: rec["target"] for i, rec in historical.items()
                       if i in allowed and rec["target"] and set(rec["demos"]) <= allowed}

    def predict(self, session, name, uid, row):
        if name == "plan":
            return search.plan_answer(session, uid, row, self.pool, self.neighbors, self.plans)
        if name == "worked":
            prompt, demos = search.text_prompt(name, uid, row, self.pool, self.neighbors, self.worked)
        elif name == "two_examples":
            prompt, demos = make_prompt("few_shot", uid, row, self.pool)
        else:
            raise ValueError(name)
        return dict(**search.text_answer(session, uid, prompt), demos=demos)


def masked_attempt(session, uid, problem, prompts):
    if not problem.eligible():
        return dict(prediction=None, attempts=0)
    # Prefer fully worked, visible fitting examples. The query's numbers are never shown.
    demos = sorted(problem.visible, key=lambda i: i not in prompts.worked)[:3]
    parts = [MASKED]
    for i in demos:
        row = prompts.pool.loc[i]
        work = prompts.worked.get(i, row.hints[2])
        parts.append(f"Приклад: {row.statement}\nРозв'язання: {work}\nЧислова відповідь прикладу: {row.answer}")
    forms = [f"{slot} — " + ("десятковий запис" if any(c in m[0] for c in ".,") else "ціле число")
             for slot, m in zip(tools.SLOTS, tools.NUMBER.finditer(problem.row.statement))]
    parts.append(f"Нова задача: {problem.symbols}\nЗапис величин: {', '.join(forms)}")
    prompt = "\n\n".join(parts)
    trace = dict(prediction=None, demos=demos, attempts=0, formulas=[])
    for draw in (None, 12):
        response = session.ask(uid, prompt, 144, draw)
        formula = tools.read_formula(response["raw"]) if not response["truncated"] else ""
        trace["formulas"].append(formula)
        trace["attempts"] += 1
        answer = tools.calculate(formula, problem.values)
        wrong = tools.mismatch(formula, problem.visible, problem.rows) if answer is not None else None
        if answer is not None and wrong is None:
            if tools.mismatch(formula, problem.blind, problem.rows) is None:
                trace["prediction"] = answer
            return trace
        if draw is None:
            feedback = "Калькулятор не отримав допустимого виразу з буквами."
            if wrong is not None:
                row = prompts.pool.loc[wrong]
                feedback = f"Навчальний контрприклад: {row.statement}\nПідказка: {row.hints[2]}\nВідповідь прикладу: {row.answer}"
            prompt += f"\n\nПопередня спроба: {response['raw']}\n{feedback}\nВиправ загальну формулу."
    return trace


def calibrate(session, uid, problem, examples, plans, historical, exposed):
    """Select only methods that solved every local control, with identical demos available at deployment."""
    controls = sorted(problem.visible, key=lambda i: (i in exposed, search.sha(f"1209/{i}".encode())))[:4]
    trace = dict(prediction=None, ids=controls, unseen_by_adapter=sum(i not in exposed for i in controls),
                 scores={}, proposals={})
    if len(controls) < 3 or len({canonical_answer(examples.visible.at[i, "answer"]) for i in controls}) < 2:
        return trace
    withheld = {problem.values, *(tools.quantities(examples.visible.at[i, "statement"])[0] for i in controls)}
    family = tools.signature(problem.row)
    excluded = [row.Index for row in examples.visible.itertuples()
                if tools.signature(row) == family and tools.quantities(row.statement)[0] in withheld]
    pool = examples.visible.drop(index=excluded)
    if pool.skill.eq(problem.row.skill).sum() < 2:
        return trace
    prompts = Prompts(pool, plans, historical)
    for name in METHODS:
        hits = tried = 0
        for i in controls:
            row = examples.visible.loc[i, INPUT_COLUMNS]
            value = prompts.predict(session, name, i, row)["prediction"]
            tried += 1
            if value != canonical_answer(examples.visible.at[i, "answer"]):
                break
            hits += 1
        trace["scores"][name] = dict(correct=hits, tried=tried)
        if hits == len(controls):
            trace["proposals"][name] = prompts.predict(session, name, uid, problem.row)["prediction"]
    choices = set(trace["proposals"].values())
    if len(choices) == 1 and None not in choices:
        trace["prediction"] = choices.pop()
    return trace


def choose(incumbent, certified, masked, calibrated):
    values = {item["prediction"] for item in certified.values() if item is not None}
    replay = next(iter(values)) if len(values) == 1 else None
    for source, value in (("rechecked", replay), ("masked", masked.get("prediction")),
                          ("calibrated", calibrated.get("prediction"))):
        if value is not None:
            return replay or incumbent, value, source
    return replay or incumbent, incumbent, "incumbent"
