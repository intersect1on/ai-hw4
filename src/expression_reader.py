"""Interpret a single model-authored numerical expression, without executing Python."""
import ast
import math
import operator
import re
from fractions import Fraction

from .competition_data import canonical_answer


BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
          ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
          ast.Mod: operator.mod, ast.Pow: operator.pow}
COMPARE = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
           ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge}


def integer(x):
    if int(x) != x:
        raise ValueError("integer required")
    return int(x)


def half_up(x, places=0):
    places = integer(places)
    if abs(places) > 18:
        raise ValueError("precision")
    scale = Fraction(10) ** places
    return (1 if x >= 0 else -1) * (abs(x) * scale + Fraction(1, 2)).__floor__() / scale


def nearest(x, step):
    """Round to a multiple of a positive increment, with halves away from zero."""
    if step <= 0:
        raise ValueError("positive increment required")
    return half_up(x / step) * step


def root(x):
    a, b = math.isqrt(x.numerator), math.isqrt(x.denominator)
    if a*a*x.denominator != b*b*x.numerator:
        raise ValueError("non-rational square root")
    return Fraction(a, b)


FUNCS = {
    "abs": abs, "min": min, "max": max, "sum": sum, "len": len, "int": int,
    "gcd": lambda *xs: math.gcd(*(integer(x) for x in xs)),
    "lcm": lambda *xs: math.lcm(*(integer(x) for x in xs)),
    "floor": math.floor, "ceil": math.ceil, "sqrt": root,
    "round": lambda x, n=0: round(x, integer(n)) if abs(integer(n)) <= 18 else None,
    "round_half_up": half_up, "nearest": nearest,
    "F": Fraction, "Fraction": Fraction, "frac": Fraction,
    "dec": Fraction, "float": Fraction,
    "numerator": lambda x: x.numerator, "denominator": lambda x: x.denominator,
}


def interpret(raw):
    """Return canonical output, expression and whether it contained computation."""
    expression = raw.strip()
    fenced = re.fullmatch(r"```(?:python)?\s*\n(.*?)\n```", expression, re.S | re.I)
    if fenced:
        expression = fenced[1].strip()
    expression = re.sub(r"^(?:(?:Вираз|Відповідь|Expression)\s*:|(?:answer|result)\s*=)\s*",
                        "", expression, flags=re.I).strip().strip("`")
    try:
        if len(expression) > 900:
            raise ValueError("too long")
        tree = ast.parse(expression, mode="eval").body
        nodes = list(ast.walk(tree))
        if len(nodes) > 160:
            raise ValueError("too complex")

        def read(node, env):
            if isinstance(node, ast.Constant) and type(node.value) in (int, float):
                literal = ast.get_source_segment(expression, node)
                if len(literal) > 48 or not re.fullmatch(r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)", literal):
                    raise ValueError("unsupported literal")
                result = Fraction(literal)
            elif isinstance(node, ast.Name) and node.id in env:
                return env[node.id]
            elif isinstance(node, (ast.List, ast.Tuple)) and len(node.elts) <= 48:
                return [read(item, env) for item in node.elts]
            elif isinstance(node, (ast.GeneratorExp, ast.ListComp)) and len(node.generators) == 1 and not env:
                loop = node.generators[0]
                if not isinstance(loop.target, ast.Name) or not isinstance(loop.iter, (ast.Tuple, ast.List)):
                    raise ValueError("expected a literal list")
                values = []
                for item in read(loop.iter, env):
                    local = {loop.target.id: item}
                    if all(read(cond, local) for cond in loop.ifs):
                        values.append(read(node.elt, local))
                return values
            elif isinstance(node, ast.UnaryOp) and type(node.op) in (ast.USub, ast.UAdd):
                x = Fraction(read(node.operand, env))
                result = -x if isinstance(node.op, ast.USub) else x
            elif isinstance(node, ast.BinOp) and type(node.op) in BINARY:
                a, b = Fraction(read(node.left, env)), Fraction(read(node.right, env))
                if isinstance(node.op, ast.Pow) and (abs(b) > 16 or b.denominator != 1):
                    raise ValueError("exponent")
                result = BINARY[type(node.op)](a, b)
            elif isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in COMPARE:
                result = int(COMPARE[type(node.ops[0])](read(node.left, env), read(node.comparators[0], env)))
            elif isinstance(node, ast.Attribute) and node.attr in ("numerator","denominator"):
                result = FUNCS[node.attr](Fraction(read(node.value, env)))
            elif isinstance(node, ast.Call) and not node.keywords and len(node.args) <= 48:
                fn = node.func
                name = fn.id if isinstance(fn, ast.Name) else None
                if (isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name) and fn.value.id=="math"
                        and fn.attr in {"gcd","lcm","sqrt","floor","ceil"}):
                    name = fn.attr
                if name not in FUNCS:
                    raise ValueError("unsupported function")
                result = FUNCS[name](*(read(arg, env) for arg in node.args))
            else:
                raise ValueError("unsupported syntax")
            result = Fraction(result)
            if max(result.numerator.bit_length(), result.denominator.bit_length()) > 192:
                raise ValueError("result too large")
            return result

        if isinstance(tree, ast.Call) and isinstance(tree.func, ast.Name) and tree.func.id=="print" and len(tree.args)==1 and not tree.keywords:
            tree = tree.args[0]
        number = Fraction(read(tree, {}))
        fraction = isinstance(tree, ast.Call) and isinstance(tree.func, ast.Name) and tree.func.id in {"frac","F","Fraction"}
        answer = str(number)
        if not fraction and number.denominator != 1:
            denominator = number.denominator
            twos = fives = 0
            while denominator % 2 == 0:
                denominator //= 2
                twos += 1
            while denominator % 5 == 0:
                denominator //= 5
                fives += 1
            places = max(twos, fives)
            if denominator != 1 or places > 36:
                raise ValueError("non-terminating decimal; request a fraction")
            digits = str(abs(number.numerator) * 2**(places-twos) * 5**(places-fives)).zfill(places+1)
            answer = ("-" if number < 0 else "") + digits[:-places]+"."+digits[-places:]
        computed = any(isinstance(n, (ast.BinOp,ast.Compare,ast.Attribute)) or
                       isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and
                       (n.func.id not in {"dec","float","frac","F","Fraction","print"} or len(n.args)>1)
                       for n in nodes)
        return canonical_answer(answer), expression, computed
    except (ValueError, TypeError, SyntaxError, ArithmeticError, RecursionError, AttributeError):
        return None, expression, False
