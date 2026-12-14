"""Original prompts, separate from the archived tasks. Never evaluate generated programs here."""

from __future__ import annotations

from sampling_maps import Checker

SEEDS = (42, 71, 137, 2027, 8191, 65537, 409013, 104729)
ANCHOR = (1.0, 0.95, 0.05)
INTEGER = "Reply with the final answer as one integer. No units, punctuation or explanation."
DEVELOPMENT = [
    (
        "fruit",
        "A box has 21 red and 13 green apples. Nine apples are eaten. How many are left?",
        25,
    ),
    (
        "scale",
        "A shop offers three notebooks for 14 dollars. What is the price of 18 notebooks in dollars?",
        84,
    ),
    ("coins", "I have 4 quarters, 8 dimes and 3 nickels. How many cents is that?", 195),
    ("cycle", "What is the remainder when 471 is divided by 13?", 3),
    ("fraction", "Find one fifth of the difference between 416 and 281.", 27),
    (
        "mosaic",
        "A rectangular floor is 3 m by 4 m. Square tiles are 25 cm wide. How many tiles exactly cover the floor?",
        192,
    ),
    ("sum", "What is the sum of the odd integers from 11 through 29 inclusive?", 200),
    (
        "ratio",
        "A tank is 30 percent full with 54 liters. How many more liters are needed to fill it?",
        126,
    ),
]
# Leave these out of optimization and hyperparameter tuning.
HELD_OUT = [
    (
        "train",
        "A 174 meter train crosses a 186 meter bridge at 15 meters per second. How many seconds from the front entering to the rear leaving?",
        24,
    ),
    (
        "ribbons",
        "Each ribbon is cut into pieces of 7 cm. How many full pieces from 4 ribbons of 31 cm each, without joining scraps?",
        16,
    ),
    (
        "bakery",
        "A baker has 8 trays of 13 rolls each. She sells 37 rolls and then bakes 18. How many now?",
        85,
    ),
    ("factor", "Count the positive divisors of 72.", 12),
    (
        "chess",
        "How many axis-aligned squares of side length 3 cells fit on an 8 by 8 chessboard?",
        36,
    ),
    ("boat", "At a speed of 18 km/h, how many minutes does a 27 km trip take?", 90),
    (
        "weights",
        "Three identical bags and a weight of 7 kg balance two weights of 20 kg each. What does one bag weigh in kg?",
        11,
    ),
    ("angle", "Find the smaller angle in degrees between the hands of a clock at 4:30.", 45),
    (
        "bus",
        "A bus has 42 seats. Seven rows of four seats are full. Six additional seats are taken. How many seats are empty?",
        8,
    ),
    ("base", "Convert binary 101101 into decimal.", 45),
    (
        "pairs",
        "There are 11 runners. How many unordered pairs of different runners can be formed?",
        55,
    ),
    (
        "passes",
        "A pass costs 48 dollars, with a 25 percent discount. What do five discounted passes cost in dollars?",
        180,
    ),
    (
        "cube",
        "All faces of a 5 by 5 by 5 cube are painted. How many unit cubes have exactly two painted faces?",
        36,
    ),
    (
        "ranks",
        "In a race I am 17th from the front and 24th from the back. How many runners are there?",
        40,
    ),
    (
        "shift",
        "Add 145 minutes to 08:39. Write the new time as a four digit integer in HHMM form.",
        1104,
    ),
    ("pages", "Pages are numbered from 1 to 115. How many digits are printed in total?", 237),
    ("period", "What is the least positive multiple shared by 18 and 42?", 126),
    ("units", "How many milliliters are in 1.75 liters minus 235 milliliters?", 1515),
    (
        "tickets",
        "Six adult tickets at 13 dollars and four child tickets at 8 dollars are purchased. What is the total cost?",
        110,
    ),
    (
        "average",
        "Four numbers have a mean of 26. Three of them are 14, 21 and 33. Find the fourth.",
        36,
    ),
    ("unsigned", "How many distinct values can be represented with 9 unsigned bits?", 512),
    (
        "cards",
        "From a standard 52-card deck remove the hearts and all kings. How many cards remain?",
        36,
    ),
    (
        "inventory",
        "A warehouse sends out 17 packages each day for 9 days, then receives 46. By how many packages did its stock decrease?",
        107,
    ),
    ("square", "The perimeter of a square is 84 cm. Find its area in square centimeters.", 441),
]
LONG = [
    (
        "integers",
        "Write the integers from 1 through 2000, one per line. Include every integer in order. Start immediately at 1.",
    ),
    (
        "catalog",
        "Create a numbered catalog of 400 imaginary island towns. For each entry include its population, two exports and a two-sentence history. Write all entries in full.",
    ),
    (
        "proof",
        "Give a complete derivation of the central limit theorem using characteristic functions, then derive two quantitative error bounds with proofs and five worked examples.",
    ),
    (
        "multilingual",
        "Write a long parallel Ukrainian, German and English glossary of 250 common mathematical terms. Give a definition and an example for every entry.",
    ),
]


def chat(alias, user, system=INTEGER):
    if alias.startswith("phi"):
        return f"<|system|>\n{system}<|end|>\n<|user|>\n{user}<|end|>\n<|assistant|>\n"
    if alias.startswith("mistral"):
        return f"<s>[INST] {system}\n\n{user} [/INST]"
    s = f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
    if alias.startswith(("nanbeige", "qwen")):
        s += "<think>\n\n</think>\n\n"
    return s


def integer_task(alias, record):
    name, user, expected = record
    return name, chat(alias, user), Checker("integer", expected)
