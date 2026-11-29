"""Four simple tools. Lookups use made-up data, so the model must call the
tool instead of answering from memory.

TOOL_SCHEMAS is what the chat template sees (OpenAI/Qwen function format);
TOOL_FUNCS maps a name to the Python implementation.
"""
from __future__ import annotations

import ast
import math
import operator

# ----------------------------------------------------------------------------
# Fake data
# ----------------------------------------------------------------------------
# Real city names with invented weather (deterministic).
WEATHER_DB = {
    "colombo": (31, "humid and sunny"), "kandy": (26, "light rain"), "galle": (29, "cloudy"),
    "london": (12, "overcast"), "paris": (17, "sunny"), "berlin": (9, "windy"),
    "tokyo": (21, "clear"), "sydney": (24, "partly cloudy"), "new york": (15, "rainy"),
    "dubai": (38, "hot and dry"), "mumbai": (33, "thunderstorms"), "singapore": (30, "humid"),
    "toronto": (4, "snow showers"), "cairo": (35, "sunny"), "oslo": (-2, "snow"),
    "madrid": (22, "clear"), "rome": (20, "sunny"), "seoul": (11, "foggy"),
    "nairobi": (23, "mild"), "lima": (19, "drizzle"), "jaffna": (32, "sunny"),
    "bangkok": (34, "humid"), "moscow": (-5, "freezing fog"), "chennai": (36, "hot"),
}

# Fictional products -> (price in USD, units in stock).
PRICE_DB = {
    "zorblax headphones": (49.99, 12), "nimbus desk lamp": (23.50, 40),
    "quartzline keyboard": (89.00, 5), "glimmer water bottle": (14.25, 120),
    "vortex gaming mouse": (37.80, 0), "lumen smart bulb": (11.99, 300),
    "atlas backpack": (64.00, 18), "ember coffee mug": (9.75, 75),
    "pulse fitness band": (59.90, 22), "echo bluetooth speaker": (42.00, 9),
    "drift office chair": (189.00, 3), "solace pillow": (27.30, 60),
    "terra plant pot": (8.40, 210), "zenith monitor stand": (34.99, 14),
    "cobalt notebook": (4.60, 500), "aurora phone case": (16.80, 85),
}

# unit -> (dimension, factor to base unit). Temperature handled separately.
_UNITS = {
    "km": ("length", 1000.0), "m": ("length", 1.0), "cm": ("length", 0.01),
    "mile": ("length", 1609.344), "ft": ("length", 0.3048), "inch": ("length", 0.0254),
    "kg": ("mass", 1.0), "g": ("mass", 0.001), "lb": ("mass", 0.45359237), "oz": ("mass", 0.028349523125),
    "l": ("volume", 1.0), "ml": ("volume", 0.001), "gallon": ("volume", 3.785411784),
    "celsius": ("temp", None), "fahrenheit": ("temp", None), "kelvin": ("temp", None),
}
UNIT_ALIASES = {
    "kilometer": "km", "kilometers": "km", "kilometre": "km", "kilometres": "km",
    "meter": "m", "meters": "m", "metre": "m", "metres": "m",
    "centimeter": "cm", "centimeters": "cm", "miles": "mile", "mi": "mile",
    "feet": "ft", "foot": "ft", "inches": "inch", "in": "inch",
    "kilogram": "kg", "kilograms": "kg", "kgs": "kg", "gram": "g", "grams": "g",
    "pound": "lb", "pounds": "lb", "lbs": "lb", "ounce": "oz", "ounces": "oz",
    "liter": "l", "liters": "l", "litre": "l", "litres": "l",
    "milliliter": "ml", "milliliters": "ml", "gallons": "gallon",
    "c": "celsius", "°c": "celsius", "f": "fahrenheit", "°f": "fahrenheit", "k": "kelvin",
}


def norm_unit(u: str) -> str:
    u = str(u).strip().lower()
    return UNIT_ALIASES.get(u, u)


# ----------------------------------------------------------------------------
# Implementations
# ----------------------------------------------------------------------------
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
        ast.USub: operator.neg, ast.UAdd: operator.pos}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "sqrt":
        return math.sqrt(_eval(node.args[0]))
    raise ValueError("unsupported expression")


def safe_eval(expression: str) -> float:
    expr = str(expression).replace("^", "**").replace("×", "*").replace("÷", "/")
    return _eval(ast.parse(expr, mode="eval"))


def calculator(expression: str) -> dict:
    try:
        v = safe_eval(expression)
        return {"expression": expression, "result": round(v, 6)}
    except Exception as e:
        return {"error": f"could not evaluate '{expression}': {e}"}


def convert_units(value: float, from_unit: str, to_unit: str) -> dict:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return {"error": f"value must be a number, got {value!r}"}
    f, t = norm_unit(from_unit), norm_unit(to_unit)
    if f not in _UNITS or t not in _UNITS:
        return {"error": f"unknown unit: {from_unit if f not in _UNITS else to_unit}"}
    if _UNITS[f][0] != _UNITS[t][0]:
        return {"error": f"cannot convert {from_unit} to {to_unit}"}
    if _UNITS[f][0] == "temp":
        c = {"celsius": value, "fahrenheit": (value - 32) * 5 / 9, "kelvin": value - 273.15}[f]
        out = {"celsius": c, "fahrenheit": c * 9 / 5 + 32, "kelvin": c + 273.15}[t]
    else:
        out = value * _UNITS[f][1] / _UNITS[t][1]
    return {"value": value, "from_unit": f, "to_unit": t, "result": round(out, 2)}


def get_weather(city: str, unit: str = "celsius") -> dict:
    key = str(city).strip().lower()
    if key not in WEATHER_DB:
        return {"error": f"no weather data for '{city}'"}
    temp_c, cond = WEATHER_DB[key]
    unit = norm_unit(unit) if unit else "celsius"
    temp = round(temp_c * 9 / 5 + 32) if unit == "fahrenheit" else temp_c
    return {"city": city, "temperature": temp, "unit": "fahrenheit" if unit == "fahrenheit" else "celsius",
            "condition": cond}


def get_price(product: str) -> dict:
    key = str(product).strip().lower()
    if key not in PRICE_DB:
        return {"error": f"product '{product}' not found"}
    price, stock = PRICE_DB[key]
    return {"product": product, "price_usd": price, "in_stock": stock}


TOOL_FUNCS = {"calculator": calculator, "convert_units": convert_units,
              "get_weather": get_weather, "get_price": get_price}

TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "calculator",
        "description": "Evaluate an arithmetic expression exactly. Supports + - * / ** % and sqrt().",
        "parameters": {"type": "object", "properties": {
            "expression": {"type": "string", "description": "Arithmetic expression, e.g. '(12.5 * 4) / 3'"}},
            "required": ["expression"]}}},
    {"type": "function", "function": {
        "name": "convert_units",
        "description": "Convert a value between units of length, mass, volume or temperature.",
        "parameters": {"type": "object", "properties": {
            "value": {"type": "number", "description": "The number to convert"},
            "from_unit": {"type": "string", "description": "Source unit, e.g. km, mile, kg, lb, celsius"},
            "to_unit": {"type": "string", "description": "Target unit"}},
            "required": ["value", "from_unit", "to_unit"]}}},
    {"type": "function", "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string", "description": "City name"},
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"], "description": "Temperature unit (default celsius)"}},
            "required": ["city"]}}},
    {"type": "function", "function": {
        "name": "get_price",
        "description": "Look up the current price (USD) and stock of a product in our store.",
        "parameters": {"type": "object", "properties": {
            "product": {"type": "string", "description": "Product name"}},
            "required": ["product"]}}},
]


def run_tool(name: str, arguments: dict) -> dict:
    if name not in TOOL_FUNCS:
        return {"error": f"unknown tool '{name}'"}
    try:
        return TOOL_FUNCS[name](**arguments)
    except TypeError as e:
        return {"error": f"bad arguments for {name}: {e}"}
