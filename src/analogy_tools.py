"""Retrieve fitting analogues and check a fresh model-authored tool call on other inputs."""
import io
import re
import tokenize
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from string import ascii_lowercase

from .competition_data import canonical_answer
from .expression_reader import interpret
from .inference import FORMAT, REASON, make_prompt
from .math_prompts import Neighbors, sha, shape, text_answer

SEED = 1208
NUMBER = re.compile(r"[0-9]+(?:[.,][0-9]+)?")
SLOTS = ascii_lowercase[:16]
TOOL = """Напиши одну універсальну формулу для точної перевірки задачі з іншими числами.
Букви a, b, c, … позначають числові величини у порядку появи в умові; xs — список усіх цих значень. Знаки між величинами залишаються в умові. Використовуй букви замість поточних чисел. Визнач за змістом, яку саме величину і в якій формі вимагають. Перевір свій спосіб на наведених прикладах.
Калькулятор підтримує + - * / // % **, порівняння, sum, len, min, max, abs, gcd, lcm, sqrt, numerator, denominator та sum з однією змінною у списку. nearest(x, step) округлює до найближчого кратного кроку; на половині — від нуля. Ділення дає десятковий результат. Зовнішня функція frac(x) повертає скорочений звичайний дріб. Для чисельника або знаменника поверни саме запитану частину.
Виведи лише один рядок «Формула: вираз». Без підстановки чисел нової задачі, присвоєнь чи готової відповіді."""
TEXT = """Розв’яжи нову задачу за наведеними схожими навчальними прикладами. Зістав, що саме треба знайти і як записано відповіді. Числа в новій задачі інші."""


@lru_cache(maxsize=8192)
def quantities(statement):
    """Lexical bindings only. The model supplies every operation and the output form."""
    matches = list(NUMBER.finditer(statement))
    if len(matches) > len(SLOTS):
        return (), statement
    values = tuple(canonical_answer(m[0]) for m in matches)
    names = iter(SLOTS)
    return values, NUMBER.sub(lambda _: next(names), statement)


def bindings(values):
    return ", ".join(f"{name}={value}" for name, value in zip(SLOTS, values))


def signature(row):
    return row.skill, shape(row.statement), len(quantities(row.statement)[0])


@dataclass(frozen=True)
class Cases:
    texts: tuple
    shown: tuple
    feedback: tuple
    hidden: tuple
    audit: tuple


class FittingExamples:
    def __init__(self, fitting, concrete=None):
        self.rows = fitting
        families = defaultdict(lambda: defaultdict(list))
        for row in fitting.itertuples():
            values, _ = quantities(row.statement)
            families[signature(row)][values].append(row.Index)
        self.audit = {}
        excluded = set()
        for family, by_values in families.items():
            # Split unique input tuples, independent of labels. Keep at least three for authoring.
            order = sorted(by_values, key=lambda v: sha(repr((SEED, family, v)).encode()))
            count = max(0, min(len(order) - 3, max(2, min(4, len(order) // 5))))
            reserved = order[:count]
            self.audit[family] = tuple(sorted(by_values[v])[0] for v in reserved)
            excluded.update(uid for v in reserved for uid in by_values[v])
        self.visible = fitting.drop(index=list(excluded))
        self.neighbors = Neighbors(self.visible)
        self.concrete = {i: f for i, f in (concrete or {}).items() if i in self.visible.index}
        for i, expression in self.concrete.items():
            value, _, computed = interpret(expression)
            if not computed or value != canonical_answer(self.visible.at[i, "answer"]):
                raise ValueError(f"Archived fitting demonstration failed verification for {i}")

    def cases(self, uid, row, bank, training=False):
        family = signature(row)
        current = quantities(row.statement)[0]
        seen = {(family, current)}
        ranked = []
        matched = []
        for other in self.neighbors.rank(uid, row):
            demo = self.visible.loc[other]
            key = signature(demo), quantities(demo.statement)[0]
            if key in seen:
                continue
            seen.add(key)
            ranked.append(other)
            if key[0] == family:
                matched.append(other)
        # A solved example illustrates the interface; it must be a visible fitting example.
        taught = next((i for i in matched if i in bank), None)
        if taught is None:
            taught = next((i for i in matched if i in self.concrete), None)
        if taught is not None:
            matched.remove(taught)
            matched.insert(0, taught)
        count = min(4, max(0, len(matched) - 1))
        audit = () if training else tuple(i for i in self.audit.get(family, ())
                                         if quantities(self.rows.at[i, "statement"])[0] != current)
        return Cases(tuple(ranked[:6]), tuple(matched[:count]), tuple(matched[count:count+1]),
                     tuple(matched[count+1:]), audit)

    def text_prompt(self, row, cases):
        parts = [TEXT + " " + REASON + " " + FORMAT]
        for uid in cases.texts:
            demo = self.visible.loc[uid]
            parts.append(f"Приклад: {demo.statement}\nСпосіб: {demo.hints[1]}\nВідповідь: {demo.answer}")
        parts.append(f"Нова задача: {row.statement}")
        return "\n\n".join(parts)

    def tool_prompt(self, row, cases, bank):
        values, symbolic = quantities(row.statement)
        parts = [TOOL, f"Умова в позначеннях: {symbolic}"]
        illustrated = False
        concrete_count = 0
        for uid in cases.shown:
            demo = self.visible.loc[uid]
            args = bindings(quantities(demo.statement)[0])
            part = f"Приклад: {demo.statement}\n{args} → {demo.answer}\nПідказка до прикладу: {demo.hints[1]}"
            if uid in bank and not illustrated:
                part += "\nПеревірена формула цього прикладу: " + bank[uid]
                illustrated = True
            elif uid in self.concrete and concrete_count < 2:
                part += "\nПеревірений числовий вираз саме цього прикладу: " + self.concrete[uid]
                concrete_count += 1
            parts.append(part)
        parts.append(f"Нова задача: {row.statement}\n{bindings(values)}\nНапиши формулу з буквами.")
        return "\n\n".join(parts)


def read_formula(raw):
    markers = list(re.finditer(r"(?im)^[ \t]*[*]*(?:формула|вираз|formula|expression)[*]*\s*:[ \t]*[*]*", raw))
    body = raw[markers[-1].end():] if markers else raw
    lines = [line.strip() for line in body.strip().splitlines() if line.strip()]
    if lines and lines[0].startswith(chr(96) * 3):
        lines = lines[1:]
    if not lines or (not markers and len(lines) > 1 and lines[-1] != chr(96) * 3):
        return ""
    return re.sub(r"^(?:return\s+|(?:result|answer)\s*=\s*)", "", lines[0].strip(chr(96)).strip())


@lru_cache(maxsize=2048)
def formula_tokens(formula):
    if not formula or len(formula) > 600:
        return ()
    try:
        return tuple((tok.type, tok.string) for tok in tokenize.generate_tokens(io.StringIO(formula).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return ()


def formula_sides(formula):
    return tuple(part.strip() for part in re.split(r"(?<![=!<>])=(?!=)", formula))


def bound_value(expression, values):
    # Literal subscripts are aliases for a slot. Dynamic indexes go to the bounded parser and fail.
    try:
        expression = re.sub(r"\bxs\s*\[\s*(-?[0-9]{1,2})\s*\]",
                            lambda m: SLOTS[:len(values)][int(m[1])], expression)
    except IndexError:
        return None
    substitutions = dict(zip(SLOTS, values))
    substitutions["xs"] = "[" + ",".join(values) + "]"
    parts = []
    used = False
    for kind, token in formula_tokens(expression):
        if kind == tokenize.NAME and token in substitutions:
            parts.append((tokenize.NUMBER, substitutions[token]))
            used = True
        else:
            parts.append((kind, token))
    if not used or not values:
        return None
    return interpret(tokenize.untokenize(parts))[0]


def calculate(formula, values):
    """A model-written equality is usable only if both expressions independently give the same answer."""
    sides = formula_sides(formula)
    if len(sides) > 2:
        return None
    result = bound_value(sides[0], values)
    if result is None or (len(sides) == 2 and result != bound_value(sides[1], values)):
        return None
    return result


def mismatch(formula, ids, rows):
    for uid in ids:
        value = calculate(formula, quantities(rows.at[uid, "statement"])[0])
        if value != canonical_answer(rows.at[uid, "answer"]):
            return uid
    return None


def checked_call(session, uid, row, examples, cases, bank, training=False):
    """Only shown/feedback cases may trigger repair. Blind checks can only accept or abstain."""
    prompt = examples.tool_prompt(row, cases, bank)
    visible_tests = cases.shown + cases.feedback
    blind_tests = cases.hidden + ((uid,) if training else cases.audit)
    record = dict(prediction=None, formula="", first_formula="", first_failure=None, reason="few_analogues",
                  attempts=0, seconds=0.0, prompt_sha=sha(prompt.encode()), feedback_id=None)
    if (not cases.shown or not cases.feedback or not blind_tests
            or (not training and (not cases.audit or len(visible_tests + blind_tests) < 4))):
        return record
    rows = examples.rows
    all_tests = visible_tests + blind_tests
    query = quantities(row.statement)[0]
    question = prompt
    for attempt in range(2):
        response = session.ask(uid, question, 96, draw=None if attempt == 0 else 1)
        formula = read_formula(response["raw"])
        proposed = None if response["truncated"] else calculate(formula, query)
        record.update(formula=formula, attempts=attempt+1, seconds=record["seconds"]+response["seconds"])
        if attempt == 0:
            record["first_formula"] = formula
        wrong = mismatch(formula, visible_tests, rows) if proposed is not None else None
        if proposed is not None and wrong is None:
            # The query's own label is available here only for fitting target verification.
            if mismatch(formula, blind_tests, rows) is not None:
                record["reason"] = "blind_check_failed"
            elif len({canonical_answer(rows.at[i, "answer"]) for i in all_tests}) < 2:
                record["reason"] = "constant_evidence"
            else:
                record.update(prediction=proposed, reason="verified", model_formula=formula,
                              formula=formula_sides(formula)[0])
            return record
        record["reason"] = "wrong_on_examples" if wrong is not None else "unusable_expression"
        if attempt == 0:
            record["first_failure"] = record["reason"]
            detail = "Калькулятор не отримав допустимого виразу. Використай визначені букви та функції."
            if wrong is not None:
                vals = quantities(rows.at[wrong, "statement"])[0]
                detail = (f"Навчальний контрприклад: {rows.at[wrong, 'statement']}\n"
                          f"{bindings(vals)}. Твій вираз дає {calculate(formula, vals)}, "
                          f"правильна відповідь прикладу: {rows.at[wrong, 'answer']}.\n"
                          f"Підказка саме до цього прикладу: {rows.at[wrong, 'hints'][2]}")
                record["feedback_id"] = wrong
            question = (prompt + "\n\nПопередня спроба:\n" + response["raw"] + "\n" + detail
                        + "\nЗміни операцію або порядок дій там, де виникла помилка. Поверни лише «Формула: вираз».")
    return record


def retrieved_answer(session, uid, row, examples, cases):
    prompt = examples.text_prompt(row, cases)
    answer = text_answer(session, uid, prompt)
    if answer["prediction"] is None:
        backup, _ = make_prompt("few_shot", uid, row, examples.visible)
        other = text_answer(session, uid, backup)
        answer = dict(prediction=other["prediction"], seconds=answer["seconds"]+other["seconds"])
    return answer

