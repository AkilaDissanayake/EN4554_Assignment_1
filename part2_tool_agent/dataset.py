"""Makes the training and test requests from fill-in-the-blank sentence patterns.

The training set and the test set use different sentence patterns, as the
assignment asks. The test set also uses some cities and products that never
appear in training.

Each example has:
  id, split, category, user  : an id, "train" or "test", the request type, the request text
  expected_calls : the tool calls the assistant should make, in order
  answer_numbers : numbers the final answer must contain (within 1%)
  answer_strings : words the final answer must contain (upper/lower case ignored)
  messages       : the full ideal conversation: request, tool calls, tool results,
                   final answer. The model trains on this. (Kept on test rows for reference.)

Request types:
  weather, convert, calc, price : one tool call
  multi_weather : two weather calls at once (two cities)
  price_qty     : two calls one after the other (get_price, then calculator)
  no_tool       : general questions that need no tool
"""
from __future__ import annotations

import json
import os
import random

from agent import SYSTEM_PROMPT, assistant_tool_message, tool_message
from tools import PRICE_DB, WEATHER_DB, run_tool

# How many examples of each type to make.
TRAIN_SIZES = {"weather": 110, "convert": 110, "calc": 110, "price": 90,
               "multi_weather": 40, "price_qty": 40, "no_tool": 100}          # 600
TEST_SIZES = {"weather": 16, "convert": 16, "calc": 16, "price": 12,
              "multi_weather": 8, "price_qty": 8, "no_tool": 24}              # 100

# Only used in the test set, to check the model copes with new names.
HELDOUT_CITIES = ["jaffna", "bangkok", "moscow", "chennai"]
HELDOUT_PRODUCTS = ["zenith monitor stand", "cobalt notebook", "aurora phone case"]

# ----------------------------------------------------------------------------
# Sentence patterns. Train and test never share a pattern.
# A pattern written as (text, "fahrenheit") also asks for that temperature unit.
# ----------------------------------------------------------------------------
T = {
    "weather": {
        "train": ["What's the weather in {city}?", "How's the weather in {city} right now?",
                  "Tell me the current weather in {city}.", "What is the weather like in {city} today?",
                  ("What's the temperature in {city} in fahrenheit?", "fahrenheit")],
        "test": ["Is it hot in {city} at the moment?", "I'm flying to {city} tomorrow - what are conditions like there now?",
                 ("Give me {city}'s current temperature in fahrenheit.", "fahrenheit"),
                 "Should I bring an umbrella in {city}? Check the conditions."],
    },
    "convert": {
        "train": ["Convert {v} {fu} to {tu}.", "How many {tu} are in {v} {fu}?", "What is {v} {fu} in {tu}?"],
        "test": ["Could you turn {v} {fu} into {tu}?", "{v} {fu} equals how many {tu}?",
                 "Please express {v} {fu} in {tu}."],
    },
    "price": {
        "train": ["How much does the {product} cost?", "What's the price of the {product}?",
                  "Is the {product} in stock?", "Look up the {product} for me."],
        "test": ["I'm thinking of buying a {product}; what does it go for?",
                 "Do you have any {product} available, and at what price?", "Price check on the {product}, please."],
    },
    "multi_weather": {
        "train": ["Compare the weather in {c1} and {c2}.", "What's the weather in {c1} and in {c2}?"],
        "test": ["Which is warmer right now, {c1} or {c2}?"],
    },
    "price_qty": {
        "train": ["How much would {n} {product} cost in total?", "What do {n} of the {product} cost altogether?"],
        "test": ["What's the total if I buy {n} units of the {product}?"],
    },
}

# Arithmetic: (sentence pattern, the matching calculator expression)
CALC_TRAIN = [
    ("What is {a} times {b}?", "{a} * {b}"),
    ("Calculate {a} plus {b} minus {c}.", "{a} + {b} - {c}"),
    ("What's {p}% of {a}?", "{a} * {p} / 100"),
    ("Divide {a} by {b}.", "{a} / {b}"),
    ("What is the square root of {sq}?", "sqrt({sq})"),
]
CALC_TEST = [
    ("I need the product of {a} and {b}.", "{a} * {b}"),
    ("If I start with {a}, add {b} and then take away {c}, what do I get?", "{a} + {b} - {c}"),
    ("How much is {p} percent of {a}?", "{a} * {p} / 100"),
    ("{a} split evenly into {b} parts is how much each?", "{a} / {b}"),
    ("Find the root of {sq} (square root) for me.", "sqrt({sq})"),
]

# (from unit, to unit) pairs used in conversion requests.
UNIT_PAIRS = [("km", "mile"), ("mile", "km"), ("kg", "lb"), ("lb", "kg"), ("celsius", "fahrenheit"),
              ("fahrenheit", "celsius"), ("l", "gallon"), ("gallon", "l"), ("m", "ft"), ("ft", "m"),
              ("g", "oz"), ("inch", "cm")]
# How each unit is written in the request text.
UNIT_WORDS = {"km": "kilometers", "mile": "miles", "kg": "kilograms", "lb": "pounds", "celsius": "degrees Celsius",
              "fahrenheit": "degrees Fahrenheit", "l": "liters", "gallon": "gallons", "m": "meters", "ft": "feet",
              "g": "grams", "oz": "ounces", "inch": "inches", "cm": "centimeters"}

# No-tool questions: (question, ideal answer, words a correct answer must contain).
# An empty word list means any non-empty answer counts as correct.
NO_TOOL_TRAIN = [
    ("What is the capital of Japan?", "The capital of Japan is Tokyo.", ["tokyo"]),
    ("Who wrote Romeo and Juliet?", "Romeo and Juliet was written by William Shakespeare.", ["shakespeare"]),
    ("How many days are in a week?", "There are 7 days in a week.", ["7"]),
    ("What colour do you get by mixing blue and yellow?", "Mixing blue and yellow gives green.", ["green"]),
    ("Say hello in French.", "Hello in French is \"Bonjour\".", ["bonjour"]),
    ("What is the chemical symbol for water?", "Water's chemical formula is H2O.", ["h2o"]),
    ("Which planet is known as the Red Planet?", "Mars is known as the Red Planet.", ["mars"]),
    ("What is the largest ocean on Earth?", "The Pacific Ocean is the largest ocean on Earth.", ["pacific"]),
    ("How many legs does a spider have?", "A spider has 8 legs.", ["8"]),
    ("What language is mainly spoken in Brazil?", "The main language of Brazil is Portuguese.", ["portuguese"]),
    ("Give me a synonym for 'happy'.", "A synonym for happy is \"joyful\".", ["joyful"]),
    ("What is the opposite of 'cold'?", "The opposite of cold is hot.", ["hot"]),
    ("Who painted the Mona Lisa?", "The Mona Lisa was painted by Leonardo da Vinci.", ["leonardo"]),
    ("What gas do plants absorb from the air?", "Plants absorb carbon dioxide (CO2) from the air.", ["carbon dioxide"]),
    ("How many continents are there?", "There are 7 continents.", ["7"]),
    ("What does CPU stand for?", "CPU stands for Central Processing Unit.", ["central processing unit"]),
    ("Thanks for your help!", "You're welcome! Let me know if you need anything else.", []),
    ("Hi, who are you?", "Hi! I'm a helpful assistant. I can check weather, store prices, convert units and do calculations.", []),
    ("Write a one-line motto for a coffee shop.", "\"Brewed with care, served with a smile.\"", []),
    ("Tell me a fun fact about octopuses.", "Octopuses have three hearts and blue blood.", ["three hearts"]),
    ("What does a thermometer measure?", "A thermometer measures temperature.", ["temperature"]),
    ("Why do we convert units?", "We convert units so that measurements expressed in different systems can be compared and used together.", []),
    ("What is a calculator used for?", "A calculator is used to perform arithmetic and other mathematical calculations.", []),
    ("Explain what weather means in one sentence.", "Weather is the short-term state of the atmosphere: temperature, rain, wind and clouds at a given time and place.", []),
    ("What is the plural of 'mouse'?", "The plural of mouse is mice.", ["mice"]),
    ("Spell 'necessary' backwards.", "Backwards, 'necessary' is 'yrassecen'.", ["yrassecen"]),
    ("Which animal is known as the king of the jungle?", "The lion is known as the king of the jungle.", ["lion"]),
    ("What is the freezing point of water in Celsius?", "Water freezes at 0 degrees Celsius.", ["0"]),
    ("How many hours are in a day?", "There are 24 hours in a day.", ["24"]),
    ("Recommend a good habit for better sleep.", "Try to go to bed and wake up at the same time every day.", []),
    ("What is the main ingredient in guacamole?", "The main ingredient in guacamole is avocado.", ["avocado"]),
    ("Who was the first person to walk on the Moon?", "Neil Armstrong was the first person to walk on the Moon.", ["armstrong"]),
    ("Translate 'thank you' into Spanish.", "'Thank you' in Spanish is 'gracias'.", ["gracias"]),
    ("What shape has three sides?", "A triangle has three sides.", ["triangle"]),
    ("Name the closest star to Earth.", "The closest star to Earth is the Sun.", ["sun"]),
]
NO_TOOL_TEST = [
    ("Which city is the capital of Italy?", "Rome", ["rome"]),
    ("Who developed the theory of relativity?", "Albert Einstein", ["einstein"]),
    ("How many months have 31 days?", "7", ["7"]),
    ("What do bees make?", "Honey", ["honey"]),
    ("Can you say good morning in German?", "Guten Morgen", ["guten morgen"]),
    ("What is the hardest natural substance?", "Diamond", ["diamond"]),
    ("Which organ pumps blood around the body?", "The heart", ["heart"]),
    ("What is the boiling point of water in Celsius at sea level?", "100", ["100"]),
    ("Write a short greeting for a birthday card.", "", []),
    ("I appreciate it, that's all for now.", "", []),
    ("What does a barometer measure?", "Air pressure", ["pressure"]),
    ("What colour is a ripe banana?", "Yellow", ["yellow"]),
    ("Briefly, what is a unit of measurement?", "", []),
    ("What's the past tense of 'run'?", "Ran", ["ran"]),
    ("Which instrument has 88 keys?", "Piano", ["piano"]),
    ("Name a primary colour.", "", ["red|blue|yellow"]),
    ("What is the largest planet in our solar system?", "Jupiter", ["jupiter"]),
    ("Who discovered penicillin?", "Alexander Fleming", ["fleming"]),
    ("How many sides does a hexagon have?", "6", ["6"]),
    ("What is the capital city of Australia?", "Canberra", ["canberra"]),
    ("Which gas do humans need to breathe to stay alive?", "Oxygen", ["oxygen"]),
    ("What is the opposite of 'ancient'?", "Modern", ["modern"]),
    ("Which ocean lies between Africa and Australia?", "The Indian Ocean", ["indian"]),
    ("How many minutes are in an hour?", "60", ["60"]),
    ("What is the past tense of 'go'?", "Went", ["went"]),
    ("Thanks, you've been very helpful!", "", []),
]

# ----------------------------------------------------------------------------
# Building single examples
# ----------------------------------------------------------------------------
def fmt(x: float) -> str:
    """Write a number neatly: 3.0 -> "3", 12.5 -> "12.5", 3.14159 -> "3.14"."""
    if abs(x - round(x)) < 1e-9:
        return str(int(round(x)))
    return f"{x:.2f}".rstrip("0").rstrip(".")


def title(s: str) -> str:
    """Capitalise each word: "new york" -> "New York"."""
    return " ".join(w.capitalize() for w in s.split())


def _example(ex_id, split, category, user, calls_and_results, final, numbers, strings):
    """Put one example together, including its ideal conversation.

    calls_and_results is a list of steps. Each step is a list of (call, result)
    pairs that the assistant makes at the same time.
    """
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
    expected = []
    for step in calls_and_results:            # each step = list of (call, result) made in parallel
        msgs.append(assistant_tool_message([c for c, _ in step]))
        for c, r in step:
            msgs.append(tool_message(c["name"], r))
            expected.append(c)
    msgs.append({"role": "assistant", "content": final})
    return {"id": ex_id, "split": split, "category": category, "user": user,
            "expected_calls": expected, "answer_numbers": numbers, "answer_strings": strings,
            "messages": msgs}


def _call(name, **args):
    """Make a tool call and run the real tool, so the example holds the true result."""
    c = {"name": name, "arguments": args}
    return c, run_tool(name, args)


def _pick(rng, pool):
    """Pick a random pattern. Returns (text, unit), where unit is None unless the pattern asks for one."""
    t = rng.choice(pool)
    return (t, None) if isinstance(t, str) else t


# One function per request type. Each makes one random example.
def gen_weather(rng, split, i, cities):
    tpl, unit = _pick(rng, T["weather"][split])
    city = rng.choice(cities)
    args = {"city": title(city)} if unit is None else {"city": title(city), "unit": unit}
    c, r = _call("get_weather", **args)
    u = "F" if r["unit"] == "fahrenheit" else "C"
    final = f"It's currently {r['temperature']}°{u} and {r['condition']} in {title(city)}."
    return _example(f"{split}-weather-{i}", split, "weather", tpl.format(city=title(city)), [[(c, r)]],
                    final, [r["temperature"]], [])


def gen_convert(rng, split, i):
    tpl = rng.choice(T["convert"][split])
    fu, tu = rng.choice(UNIT_PAIRS)
    v = rng.choice([rng.randint(1, 250), round(rng.uniform(0.5, 120), 1)])
    c, r = _call("convert_units", value=v, from_unit=fu, to_unit=tu)
    user = tpl.format(v=fmt(v), fu=UNIT_WORDS[fu], tu=UNIT_WORDS[tu])
    final = f"{fmt(v)} {UNIT_WORDS[fu]} is about {fmt(r['result'])} {UNIT_WORDS[tu]}."
    return _example(f"{split}-convert-{i}", split, "convert", user, [[(c, r)]], final, [r["result"]], [])


def gen_calc(rng, split, i):
    tpl, expr_t = rng.choice(CALC_TRAIN if split == "train" else CALC_TEST)
    vals = {"a": rng.randint(12, 9999), "b": rng.randint(2, 99), "c": rng.randint(1, 500),
            "p": rng.choice([5, 7.5, 12, 15, 18, 20, 25, 35, 40]), "sq": rng.randint(4, 99) ** 2}
    expr = expr_t.format(**vals)
    c, r = _call("calculator", expression=expr)
    final = f"The answer is {fmt(r['result'])}."
    return _example(f"{split}-calc-{i}", split, "calc", tpl.format(**vals), [[(c, r)]], final, [r["result"]], [])


def gen_price(rng, split, i, products):
    tpl = rng.choice(T["price"][split])
    p = rng.choice(products)
    c, r = _call("get_price", product=title(p))
    if r["in_stock"] > 0:
        final = f"The {title(p)} costs ${r['price_usd']:.2f} and there are {r['in_stock']} in stock."
    else:
        final = f"The {title(p)} costs ${r['price_usd']:.2f}, but it is currently out of stock."
    return _example(f"{split}-price-{i}", split, "price", tpl.format(product=title(p)), [[(c, r)]],
                    final, [r["price_usd"]], [])


def gen_multi_weather(rng, split, i, cities):
    tpl = rng.choice(T["multi_weather"][split])
    c1, c2 = rng.sample(cities, 2)
    s = [_call("get_weather", city=title(c1)), _call("get_weather", city=title(c2))]
    (_, r1), (_, r2) = s
    warmer = title(c1) if r1["temperature"] >= r2["temperature"] else title(c2)
    final = (f"{title(c1)} is {r1['temperature']}°C and {r1['condition']}, while {title(c2)} is "
             f"{r2['temperature']}°C and {r2['condition']}. {warmer} is warmer.")
    return _example(f"{split}-multi_weather-{i}", split, "multi_weather", tpl.format(c1=title(c1), c2=title(c2)),
                    [s], final, [r1["temperature"], r2["temperature"]], [])


def gen_price_qty(rng, split, i, products):
    tpl = rng.choice(T["price_qty"][split])
    p, n = rng.choice(products), rng.randint(2, 12)
    c1, r1 = _call("get_price", product=title(p))
    c2, r2 = _call("calculator", expression=f"{r1['price_usd']} * {n}")
    total = r2["result"]
    final = f"One {title(p)} costs ${r1['price_usd']:.2f}, so {n} would cost ${total:.2f}."
    return _example(f"{split}-price_qty-{i}", split, "price_qty", tpl.format(n=n, product=title(p)),
                    [[(c1, r1)], [(c2, r2)]], final, [total], [])


def gen_no_tool(rng, split, i, pick=None):
    """`pick` fixes the question (used for the test set, so no question repeats)."""
    q, a, keys = pick or rng.choice(NO_TOOL_TRAIN if split == "train" else NO_TOOL_TEST)
    if split == "train":
        q = rng.choice(["", "", "Quick question: ", "Hey, "]) + q
    return _example(f"{split}-no_tool-{i}", split, "no_tool", q, [], a, [], keys)


def _unique(make, i, seen, tries=500):
    """Call make(i) until it gives a request text not in `seen`, then remember it."""
    for _ in range(tries):
        ex = make(i)
        if ex["user"] not in seen:
            seen.add(ex["user"])
            return ex
    raise RuntimeError("could not make enough different test requests - add more patterns or names")


def build(seed: int = 0):
    """Make the whole training set and test set. The same seed always gives the same data.

    Every test request is different from every other test request and from
    every training request, so all 100 test requests are real, separate checks.
    """
    rng = random.Random(seed)
    all_cities, all_products = list(WEATHER_DB), list(PRICE_DB)
    train_cities = [c for c in all_cities if c not in HELDOUT_CITIES]
    train_products = [p for p in all_products if p not in HELDOUT_PRODUCTS]
    out = {}
    for split, sizes in [("train", TRAIN_SIZES), ("test", TEST_SIZES)]:
        cities = train_cities if split == "train" else all_cities
        products = train_products if split == "train" else all_products
        gens = {"weather": lambda i: gen_weather(rng, split, i, cities),
                "convert": lambda i: gen_convert(rng, split, i),
                "calc": lambda i: gen_calc(rng, split, i),
                "price": lambda i: gen_price(rng, split, i, products),
                "multi_weather": lambda i: gen_multi_weather(rng, split, i, cities),
                "price_qty": lambda i: gen_price_qty(rng, split, i, products),
                "no_tool": lambda i: gen_no_tool(rng, split, i)}
        if split == "train":
            # Repeats are fine in training data.
            rows = [gens[cat](i) for cat, n in sizes.items() for i in range(n)]
        else:
            # Test no-tool questions: drawn without replacement, so none repeats.
            assert len(NO_TOOL_TEST) >= sizes["no_tool"], "need more no-tool test questions"
            picks = rng.sample(NO_TOOL_TEST, sizes["no_tool"])
            gens["no_tool"] = lambda i: gen_no_tool(rng, split, i, picks[i])
            # All other test requests: re-drawn until the text is new.
            seen = {r["user"] for r in out["train"]}
            rows = [_unique(gens[cat], i, seen) for cat, n in sizes.items() for i in range(n)]
        rng.shuffle(rows)
        out[split] = rows
    # Safety checks: no test request appears in training, and no test request repeats.
    train_users = {r["user"] for r in out["train"]}
    assert not any(r["user"] in train_users for r in out["test"]), "test prompt leaked into train"
    assert len({r["user"] for r in out["test"]}) == len(out["test"]), "a test request repeats"
    return out["train"], out["test"]


def save_jsonl(rows, path):
    """Save examples to a file, one JSON object per line."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def load_jsonl(path):
    """Read examples saved with save_jsonl()."""
    with open(path) as f:
        return [json.loads(l) for l in f]


if __name__ == "__main__":
    tr, te = build(0)
    save_jsonl(tr, "data/train.jsonl")
    save_jsonl(te, "data/test.jsonl")
    from collections import Counter
    print("train", len(tr), Counter(r["category"] for r in tr))
    print("test", len(te), Counter(r["category"] for r in te))
