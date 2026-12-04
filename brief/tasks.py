"""Procedural multi-step problems with one checkable answer each.

Every family is a function ``(rng, level) -> (question, answer, answer_type)`` with ``level`` in 1..4.
The number of steps a problem needs grows with the level. Standard library only, so the same code makes
the committed eval sets and fresh items on any machine.

TRAIN_FAMILIES and EVAL_FAMILIES are disjoint on purpose: training data is drawn only from the first,
the headline eval only from the second.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import hashlib
import io
import itertools
import random
from collections.abc import Callable

LEVELS = (1, 2, 3, 4)
ANSWER_LINE = "Finish with a last line of the form `Answer: <value>`."

NAMES = [
    "Ana",
    "Ben",
    "Chloe",
    "Dev",
    "Elif",
    "Farid",
    "Grace",
    "Hugo",
    "Ines",
    "Jonas",
    "Kira",
    "Liam",
    "Mina",
    "Noor",
    "Omar",
    "Priya",
    "Quinn",
    "Rosa",
    "Sven",
    "Tara",
]
ITEMS = ["marbles", "stickers", "books", "coins", "pencils", "stamps", "cards", "shells", "beads", "tokens"]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


# ------------------------------------------------------------------------------------------------ train
def arith_chain(rng: random.Random, level: int):
    name, item = rng.choice(NAMES), rng.choice(ITEMS)
    cur = rng.randint(12, 60)
    lines = [f"{name} starts with {cur} {item}."]
    for _ in range(2 * level + 1):
        ops = ["add", "sub"]
        if cur < 400:
            ops += ["double", "triple"]
        if cur % 2 == 0 and cur > 8:
            ops.append("half")
        if cur % 4 == 0 and cur > 16:
            ops.append("quarter")
        op = rng.choice(ops)
        if op == "add":
            a = rng.randint(3, 45)
            cur += a
            lines.append(f"Then {name} gets {a} more.")
        elif op == "sub":
            a = rng.randint(2, max(2, min(40, cur - 3)))
            cur -= a
            lines.append(f"Then {name} gives away {a}.")
        elif op == "double":
            cur *= 2
            lines.append(f"Then the number of {item} doubles.")
        elif op == "triple":
            cur *= 3
            lines.append(f"Then the number of {item} triples.")
        elif op == "half":
            cur //= 2
            lines.append(f"Then {name} loses half of them.")
        else:
            cur -= cur // 4
            lines.append(f"Then {name} sells a quarter of them.")
    lines.append(f"How many {item} does {name} have at the end?")
    return " ".join(lines), str(cur), "int"


def _add_months(d: dt.date, months: int) -> dt.date:
    total = d.year * 12 + (d.month - 1) + months
    return d.replace(year=total // 12, month=total % 12 + 1)


def date_offset(rng: random.Random, level: int):
    d = dt.date(rng.randint(2019, 2031), rng.randint(1, 12), rng.randint(1, 28))
    lines = [f"Start from {d.isoformat()}, which is a {WEEKDAYS[d.weekday()]}."]
    for _ in range(level + 1):
        kind = rng.choice(["days", "days", "weeks", "months"])
        if kind == "months" and d.day > 28:
            kind = "weeks"  # a month move from the 29th to the 31st has no single answer
        back = rng.random() < 0.4
        word = "back" if back else "forward"
        if kind == "days":
            n = rng.randint(3, 90)
            d += dt.timedelta(days=-n if back else n)
        elif kind == "weeks":
            n = rng.randint(2, 12)
            d += dt.timedelta(weeks=-n if back else n)
        else:
            n = rng.randint(1, 9)
            d = _add_months(d, -n if back else n)  # the day is <= 28 here, so every month has it
        lines.append(f"Move {word} {n} {kind}.")
    if rng.random() < 0.5:
        lines.append("What is the resulting date? Give it as YYYY-MM-DD.")
        return " ".join(lines), d.isoformat(), "date"
    lines.append("What day of the week is the resulting date?")
    return " ".join(lines), WEEKDAYS[d.weekday()], "str"


def code_trace(rng: random.Random, level: int):
    xs = [rng.randint(1, 20) for _ in range(3 + 2 * level)]
    m = rng.choice([2, 3, 4])
    r = rng.randrange(m)
    c = rng.randint(2, 4)
    src = [f"xs = {xs}", f"acc = {rng.randint(0, 9)}"]
    if level >= 3:
        src.append("cnt = 0")
    src.append("for i, x in enumerate(xs):")
    src.append(f"    if x % {m} == {r}:")
    src.append(f"        acc += x * {c}")
    if level >= 3:
        src.append("        cnt += 1")
    if level >= 2:
        src.append("    elif i % 2 == 0:")
        src.append("        acc -= i")
    src.append("    else:")
    src.append(f"        acc += {rng.randint(1, 5)}")
    if level >= 4:
        src.append(f"    if acc > {rng.randint(40, 90)}:")
        src.append(f"        acc -= {rng.randint(10, 30)}")
    src.append("print(acc * cnt)" if level >= 3 else "print(acc)")
    code = "\n".join(src)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(code, {"__builtins__": {"enumerate": enumerate, "print": print}})  # noqa: S102 - our own source
    q = f"What does this Python program print?\n\n```python\n{code}\n```"
    return q, out.getvalue().strip(), "int"


def set_count(rng: random.Random, level: int):
    a_name, b_name, c_name = rng.sample(["tea", "coffee", "juice", "milk", "soda", "cocoa"], 3)
    if level <= 2:
        only_a, only_b, both, neither = (rng.randint(3, 25) for _ in range(4))
        total, a, b = only_a + only_b + both + neither, only_a + both, only_b + both
        base = f"In a group of {total} people, {a} like {a_name}, {b} like {b_name}, and {both} like both."
        if level == 1:
            return f"{base} How many like neither?", str(neither), "int"
        return f"{base} How many like exactly one of the two?", str(only_a + only_b), "int"
    reg = {k: rng.randint(1, 12) for k in ["a", "b", "c", "ab", "ac", "bc", "abc", "none"]}
    total = sum(reg.values())
    a = reg["a"] + reg["ab"] + reg["ac"] + reg["abc"]
    b = reg["b"] + reg["ab"] + reg["bc"] + reg["abc"]
    c = reg["c"] + reg["ac"] + reg["bc"] + reg["abc"]
    base = (
        f"In a group of {total} people, {a} like {a_name}, {b} like {b_name} and {c} like {c_name}. "
        f"{reg['ab'] + reg['abc']} like both {a_name} and {b_name}, "
        f"{reg['ac'] + reg['abc']} like both {a_name} and {c_name}, "
        f"{reg['bc'] + reg['abc']} like both {b_name} and {c_name}, "
        f"and {reg['abc']} like all three."
    )
    if level == 3:
        return f"{base} How many like none of the three?", str(reg["none"]), "int"
    return f"{base} How many like exactly one of the three?", str(reg["a"] + reg["b"] + reg["c"]), "int"


def table_agg(rng: random.Random, level: int):
    cats = rng.sample(["fruit", "dairy", "bakery", "snacks", "drinks"], 3)
    goods = rng.sample(["A1", "B2", "C3", "D4", "E5", "F6", "G7", "H8", "J9", "K10", "L11", "M12"], 3 + 2 * level)
    rows = [(g, rng.choice(cats), rng.randint(1, 12), rng.randint(2, 15)) for g in goods]
    rows[0] = (rows[0][0], cats[0], rows[0][2], rows[0][3])
    rows[1] = (rows[1][0], cats[1], rows[1][2], rows[1][3])
    table = "| item | category | quantity | unit price |\n|---|---|---|---|\n" + "\n".join(
        f"| {g} | {c} | {q} | {p} |" for g, c, q, p in rows
    )

    def total(cat, min_q=0):
        return sum(q * p for _, c, q, p in rows if c == cat and q >= min_q)

    if level == 1:
        q, ans = f"What is the total cost (quantity times unit price) of all {cats[0]} items?", total(cats[0])
    elif level == 2:
        t = rng.randint(3, 7)
        q = f"What is the total cost (quantity times unit price) of the {cats[0]} items with quantity at least {t}?"
        ans = total(cats[0], t)
    elif level == 3:
        q = (
            f"What is the total cost (quantity times unit price) of all {cats[0]} items minus the total cost "
            f"of all {cats[1]} items?"
        )
        ans = total(cats[0]) - total(cats[1])
    else:
        t = rng.randint(3, 7)
        q = (
            f"Take the total cost (quantity times unit price) of the {cats[0]} items with quantity at least {t}, "
            f"and subtract the total cost of all {cats[1]} items. What is the result?"
        )
        ans = total(cats[0], t) - total(cats[1])
    return f"{table}\n\n{q}", str(ans), "int"


def base_mod(rng: random.Random, level: int):
    kind = rng.choice(["to_base", "from_base", "mod"])
    if kind == "to_base":
        b = rng.choice([2, 3, 5, 7, 8])
        n = rng.randint(10 * 4**level, 40 * 4**level)
        digits, x = "", n
        while x:
            digits, x = str(x % b) + digits, x // b
        return f"Write the decimal number {n} in base {b}.", digits, "str"
    if kind == "from_base":
        b = rng.choice([2, 3, 5, 7, 8])
        s = "".join(str(rng.randrange(b)) for _ in range(2 + 2 * level))
        s = str(rng.randrange(1, b)) + s
        return f"The number {s} is written in base {b}. What is it in decimal?", str(int(s, b)), "int"
    m = rng.randint(7, 19)
    a = rng.randint(2, 9)
    e = rng.randint(2 + 2 * level, 4 + 4 * level)
    c = rng.randint(1, 50)
    return f"What is ({a}^{e} + {c}) mod {m}?", str((pow(a, e) + c) % m), "int"


# ------------------------------------------------------------------------------------------------- eval
def _clue_holds(clue, pos) -> bool:
    kind, x, y, k = clue
    if kind == "imm_left":
        return pos[x] + 1 == pos[y]
    if kind == "left":
        return pos[x] < pos[y]
    if kind == "not_adjacent":
        return abs(pos[x] - pos[y]) != 1
    if kind == "between":
        return abs(pos[x] - pos[y]) == k + 1
    if kind == "end":
        return pos[x] in (0, len(pos) - 1)
    return pos[x] not in (0, len(pos) - 1)  # not_end


def _clue_text(clue) -> str:
    kind, x, y, k = clue
    return {
        "imm_left": f"{x} stands immediately to the left of {y}.",
        "left": f"{x} stands somewhere to the left of {y}.",
        "not_adjacent": f"{x} and {y} do not stand next to each other.",
        "between": f"Exactly {k} {'person stands' if k == 1 else 'people stand'} between {x} and {y}.",
        "end": f"{x} stands at one of the two ends.",
        "not_end": f"{x} does not stand at either end.",
    }[kind]


def logic_order(rng: random.Random, level: int):
    people = rng.sample(NAMES, 3 + level)
    order = people[:]
    rng.shuffle(order)
    pos = {p: i for i, p in enumerate(order)}
    perms = [dict(zip(perm, range(len(people)), strict=True)) for perm in itertools.permutations(people)]

    def true_clue():
        x, y = rng.sample(people, 2)
        kind = rng.choice(["imm_left", "left", "left", "not_adjacent", "between", "end", "not_end"])
        if kind in ("imm_left", "left") and pos[x] > pos[y]:
            x, y = y, x
        clue = (kind, x, y, abs(pos[x] - pos[y]) - 1)
        return clue if _clue_holds(clue, pos) and not (kind == "between" and clue[3] < 1) else None

    clues, alive = [], perms
    while len(alive) > 1:
        clue = true_clue()
        if clue is None or clue in clues:
            continue
        narrowed = [p for p in alive if _clue_holds(clue, p)]
        if len(narrowed) < len(alive):
            clues.append(clue)
            alive = narrowed
    for clue in clues[:]:  # drop clues the rest already imply
        rest = [c for c in clues if c != clue]
        if sum(all(_clue_holds(c, p) for c in rest) for p in perms) == 1:
            clues = rest
    rng.shuffle(clues)
    ask = rng.randrange(len(people))
    q = (
        f"{len(people)} people stand in a line, left to right: {', '.join(sorted(people))}. "
        + " ".join(_clue_text(c) for c in clues)
        + f" Who stands in position {ask + 1}, counting from the left starting at 1?"
    )
    return q, order[ask], "str"


def schedule(rng: random.Random, level: int):
    start = rng.randint(5 * 60, 20 * 60)
    lines = [f"A trip starts at {start // 60:02d}:{start % 60:02d}."]
    t = start
    for i in range(level + 1):
        ride = rng.randint(25, 215)
        t += ride
        lines.append(
            f"Leg {i + 1} takes {ride // 60} h {ride % 60} min." if ride >= 60 else f"Leg {i + 1} takes {ride} min."
        )
        if i < level:
            wait = rng.randint(8, 55)
            t += wait
            lines.append(f"Then there is a {wait} min wait.")
    if level >= 3:
        shift = rng.choice([-5, -3, -2, 2, 3, 6])
        t += shift * 60
        lines.append(
            f"The destination's clocks are {abs(shift)} hours {'ahead of' if shift > 0 else 'behind'} "
            "the starting point's."
        )
        lines.append(
            "What is the local time at the destination on arrival? Ignore the date. Give it as HH:MM, 24-hour."
        )
    else:
        lines.append("What time does the trip end? Ignore the date. Give it as HH:MM, 24-hour.")
    t %= 24 * 60
    return " ".join(lines), f"{t // 60:02d}:{t % 60:02d}", "time"


def grid_walk(rng: random.Random, level: int):
    x = y = 0
    heading = 0  # 0 north, 1 east, 2 south, 3 west
    dx, dy = (0, 1, 0, -1), (1, 0, -1, 0)
    lines = ["A robot stands at (0, 0) on a grid and faces north. East is +x and north is +y. It does this, in order:"]
    steps = 2 * level + 2
    for i in range(steps):
        kind = "move" if i in (0, steps - 1) else rng.choice(["move", "move", "left", "right", "around"])
        if kind == "move":
            k = rng.randint(1, 9)
            x, y = x + dx[heading] * k, y + dy[heading] * k
            lines.append(f"{i + 1}. Move forward {k}.")
        elif kind == "left":
            heading = (heading - 1) % 4
            lines.append(f"{i + 1}. Turn left 90 degrees.")
        elif kind == "right":
            heading = (heading + 1) % 4
            lines.append(f"{i + 1}. Turn right 90 degrees.")
        else:
            heading = (heading + 2) % 4
            lines.append(f"{i + 1}. Turn around.")
    lines.append("Where is the robot at the end? Give the position as (x, y).")
    return "\n".join(lines), f"({x}, {y})", "coord"


def ledger(rng: random.Random, level: int):
    people = rng.sample(NAMES, 3 if level <= 2 else 4)
    have = {p: rng.randint(10, 40) for p in people}
    lines = ["; ".join(f"{p} has {n} coins" for p, n in have.items()) + "."]
    for _ in range(2 * level + 1):
        a, b = rng.sample(people, 2)
        kind = rng.choice(["give", "give", "half", "outside"])
        if kind == "half" and have[a] % 2 == 0 and have[a] >= 4:
            have[b] += have[a] // 2
            have[a] //= 2
            lines.append(f"{a} gives half of their coins to {b}.")
        elif kind == "outside" or have[a] < 3:
            n = rng.randint(2, 15)
            have[a] += n
            lines.append(f"{a} finds {n} coins.")
        else:
            n = rng.randint(1, have[a] - 1)
            have[a] -= n
            have[b] += n
            lines.append(f"{a} gives {n} coins to {b}.")
    who = rng.choice(people)
    lines.append(f"How many coins does {who} have at the end?")
    return " ".join(lines), str(have[who]), "int"


def seq_next(rng: random.Random, level: int):
    k = 4 + 2 * level
    kind = rng.choice(["affine", "fib", "parity"])
    if kind == "affine":
        a, p, q = rng.randint(1, 9), rng.choice([2, 3]), rng.randint(-7, 9)
        rule = f"a(1) = {a}, and a(n) = {p} * a(n-1) {'+' if q >= 0 else '-'} {abs(q)} for n > 1"
        k = min(k, 9)
        for _ in range(k - 1):
            a = p * a + q
        return f"A sequence is defined by {rule}. What is a({k})?", str(a), "int"
    if kind == "fib":
        a, b = rng.randint(1, 9), rng.randint(1, 9)
        rule = f"a(1) = {a}, a(2) = {b}, and a(n) = a(n-1) + a(n-2) for n > 2"
        for _ in range(k - 2):
            a, b = b, a + b
        return f"A sequence is defined by {rule}. What is a({k})?", str(b), "int"
    a = rng.randint(5, 60)
    rule = f"a(1) = {a}. For n > 1: if a(n-1) is even, a(n) = a(n-1) / 2; if a(n-1) is odd, a(n) = 3 * a(n-1) + 1"
    for _ in range(k - 1):
        a = a // 2 if a % 2 == 0 else 3 * a + 1
    return f"A sequence is defined by: {rule}. What is a({k})?", str(a), "int"


def unit_rate(rng: random.Random, level: int):
    n_machines = 1 if level == 1 else 2 if level <= 3 else 3
    names = ["Machine A", "Machine B", "Machine C"][:n_machines]
    lines, per_min = [], []
    for name in names:
        every = rng.choice([2, 3, 4, 5, 6])
        rate = rng.randint(2, 9)
        per_min.append(rate)
        lines.append(f"{name} fills {rate * every} bottles every {every} minutes.")
    hours, minutes = rng.randint(1, 3), rng.choice([0, 10, 15, 20, 30, 45])
    total_min = hours * 60 + minutes
    work = [total_min] * n_machines
    span = f"{hours} h {minutes} min" if minutes else f"{hours} h"
    if level >= 3:
        pause = rng.choice([10, 15, 20, 25])
        work[-1] -= pause
        lines.append(
            f"They all start together and run for {span}, but {names[-1]} is stopped for {pause} minutes "
            "in the middle."
        )
    elif n_machines > 1:
        lines.append(f"They both run for {span}.")
    else:
        lines.append(f"It runs for {span}.")
    lines.append("How many bottles are filled in total?")
    return " ".join(lines), str(sum(r * w for r, w in zip(per_min, work, strict=True))), "int"


Family = Callable[[random.Random, int], tuple[str, str, str]]
TRAIN_FAMILIES: dict[str, Family] = {
    "arith_chain": arith_chain,
    "date_offset": date_offset,
    "code_trace": code_trace,
    "set_count": set_count,
    "table_agg": table_agg,
    "base_mod": base_mod,
}
EVAL_FAMILIES: dict[str, Family] = {
    "logic_order": logic_order,
    "schedule": schedule,
    "grid_walk": grid_walk,
    "ledger": ledger,
    "seq_next": seq_next,
    "unit_rate": unit_rate,
}
FAMILIES = {**TRAIN_FAMILIES, **EVAL_FAMILIES}


def make_items(
    families: dict[str, Family],
    seed: int,
    per_cell: int,
    exclude: set[str] | None = None,
    levels: tuple[int, ...] = LEVELS,
) -> list[dict]:
    """``per_cell`` distinct items for each (family, level). ``exclude`` holds prompt hashes to stay clear of.
    ``levels`` past LEVELS make longer problems where a family's size grows with the level."""
    seen = set(exclude or ())
    items = []
    for name, fn in families.items():
        for level in levels:
            rng = random.Random(f"{seed}:{name}:{level}")
            made = tries = 0
            while made < per_cell:
                tries += 1
                if tries > per_cell * 200:
                    raise RuntimeError(f"{name} level {level} cannot make {per_cell} distinct items")
                question, answer, answer_type = fn(rng, level)
                prompt = f"{question}\n\n{ANSWER_LINE}"
                digest = hashlib.sha256(prompt.encode()).hexdigest()[:16]
                if digest in seen:
                    continue
                seen.add(digest)
                items.append(
                    {
                        "id": f"{name}-L{level}-{seed}-{made}",
                        "family": name,
                        "level": level,
                        "prompt": prompt,
                        "answer": answer,
                        "answer_type": answer_type,
                        "hash": digest,
                    }
                )
                made += 1
    return items
