#!/usr/bin/env python3
"""Generate varied, reference-comparable Jinja cases from several seeds."""

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEEDS = [42, 1729, 271828, 314159, 8675309, 20260517, 20260608, 0xC0FFEE,
         7, 99, 65537, 1234567, 9876543, 0xBAD5EED, 0x5EED, 0xDEADBEEF]
SEEDS += [0, 1, 2, 3, 5, 11, 23, 101, 0x1234, 0x87654321,
          0xA5A5A5A5, 0x13579BDF, 0x2468ACE0, 0xF00DBABE,
          0xFACEFEED, 0x7FFFFFFF]
SEEDS += [13, 37, 503, 4099, 65539, 0x1020304, 0x31415926, 0x27182818,
          0xDECAFBAD, 0xBADC0FFE, 0x8BADF00D, 0xFEEDFACE, 0xC001D00D,
          0x0BADBEEF, 0x76543210, 0xA1B2C3D4, 0x13572468, 0x24681357,
          0xCAFED00D, 0x1BADB002, 0x600DCAFE, 0x5A5A5A5A, 0x3C3C3C3C,
          0x55AA55AA, 0xAA55AA55, 0x12344321, 0x9E3779B9, 0x7F4A7C15,
          0xD1B54A32, 0x94D049BB, 0x369DEA0F, 0xDB4F0B91]
KINDS = ("numeric", "text", "sequence", "mapping", "records", "slice", "macro", "caller", "equality", "float", "int64", "undefined", "string-filter", "json-options", "int-string", "float-string", "sum", "sum-start", "tuple", "computed-call", "builtin-call", "builtin-alias", "spread", "builtin-null", "sort-values", "sort-records", "minmax-values", "minmax-records", "unique-values", "unique-records", "map-values", "map-records", "select-values", "select-records", "range", "string-loop", "object-build", "utf8-bytes", "method-string", "method-array", "method-mapping", "method-int", "method-float", "method-bool", "method-empty")
TEXTS = ["", "Alpha", "a_b", "  spaced  ", "x-y", "line\nbreak", "ßeta", "😀", "a_a_a", "\u00a0a\u2003b\u202f", "a\u2028b", "a\u2029b"]
NAMES = ["Ada", "Lin", "Kai", "Mina", "Jo", "Uma"]
JSON_STRINGS = ["", "Alpha", "é", "ß", "😀", "line\nbreak", "quote\"slash\\", "\x01", "\x00\b\f\t\r\n", "\u2028", "\u2029", "\u0301", "\u2060"]


def json_value(rng, depth=0):
    """Return a small, shape-varied JSON value for tojson differential cases."""
    choices = ["null", "bool", "int", "float", "string"]
    if depth < 3:
        choices.extend(["array", "object"])
    kind = rng.choice(choices)
    if kind == "null":
        return None
    if kind == "bool":
        return rng.choice([True, False])
    if kind == "int":
        return rng.randint(-10**9, 10**9)
    if kind == "float":
        return rng.choice([-0.0, 0.1, 1.0, 1e-9, 1e21, rng.uniform(-20, 20)])
    if kind == "string":
        return rng.choice(JSON_STRINGS + NAMES)
    if kind == "array":
        return [json_value(rng, depth + 1) for _ in range(rng.randint(0, 4))]
    keys = rng.sample(["a", "z", "nested", "é", "0"], rng.randint(0, 4))
    return {key: json_value(rng, depth + 1) for key in keys}


def make_cases(seed):
    rng = random.Random(seed)
    cases = []
    for _ in range(32):
        kind = rng.choice(KINDS)
        if kind == "numeric":
            x = rng.randint(-10**6, 10**6)
            y = rng.choice([rng.randint(-1000, 1000), rng.uniform(-20, 20)])
            cases.append({"kind": kind, "x": x, "y": y})
        elif kind == "text":
            cases.append({"kind": kind, "value": rng.choice(TEXTS),
                          "format": "{}|{}", "first": rng.choice(NAMES)})
        elif kind == "sequence":
            cases.append({"kind": kind, "numbers": [rng.randint(-50, 50)
                                                       for _ in range(rng.randint(0, 9))]})
        elif kind == "mapping":
            keys = rng.sample(["a", "b", "c", "x", "z", "A", "B"],
                              rng.randint(1, 4))
            cases.append({"kind": kind,
                          "data": {key: rng.choice(NAMES) for key in keys},
                          "reverse": rng.choice([True, False]),
                          "case_sensitive": rng.choice([True, False]),
                          "by": rng.choice(["key", "value"])})
        elif kind == "records":
            rows = [{"name": rng.choice(NAMES), "active": rng.choice([True, False]),
                     "rank": rng.randint(-30, 30)}
                    for _ in range(rng.randint(1, 7))]
            cases.append({"kind": kind, "rows": rows,
                          "reverse": rng.choice([True, False]),
                          "case_sensitive": rng.choice([True, False]),
                          "separator": rng.choice(["", ",", "|", "::"])})
        elif kind == "slice":
            value = rng.choice(["abcdefghijk", "0123456789", "alpha_beta"])
            start = rng.choice([-len(value) - 2, -5, -2, 0, 1, 3, len(value)])
            stop = rng.choice([-len(value) - 2, -4, -1, 0, 2, 5, len(value) + 2])
            step = rng.choice([-3, -2, -1, 1, 2, 3])
            cases.append({"kind": kind, "value": value, "start": start,
                          "stop": stop, "step": step})
        elif kind == "macro":
            cases.append({"kind": kind, "name": rng.choice(NAMES),
                          "suffix": rng.choice(["!", "?", "...", "-"])})
        elif kind == "caller":
            cases.append({"kind": kind, "name": rng.choice(NAMES),
                          "suffix": rng.choice(["!", "?", "...", "-"])})
        elif kind == "computed-call":
            cases.append({"kind": kind, "name": rng.choice(NAMES),
                          "suffix": rng.choice(["!", "?", "...", "-"])})
        elif kind == "builtin-call":
            mapping = {key: rng.choice(NAMES)
                       for key in rng.sample(["a", "b", "c"],
                                             rng.randint(0, 3))}
            case = {"kind": kind, "value": rng.randint(-21, 21),
                    "other": rng.randint(-21, 21),
                    "divisor": rng.choice([-7, -3, -2, -1, 1, 2, 3, 7]),
                    "float": rng.choice([-1.5, -0.0, 0.0, 1.25, 3.5]),
                    "text": rng.choice(TEXTS),
                    "lower": rng.choice(["alpha", "ßeta", "é", "ALPHA"]),
                    "upper": rng.choice(["ALPHA", "ẞETA", "É", "alpha"]),
                    "mapping": mapping,
                    "testname": rng.choice([
                        "boolean", "callable", "odd", "even", "false", "true",
                        "divisibleby", "string", "integer", "float", "number",
                        "iterable", "sequence", "mapping", "lower", "upper", "none",
                        "defined", "undefined", "eq", "equalto", "ge", "gt",
                        "greaterthan", "lt", "lessthan", "ne", "in", "test",
                        "sameas", "escaped", "filter", "madeup"]),
                    "sort": rng.choice([True, False]),
                    "ascii": rng.choice([True, False])}
            container = rng.choice(["array", "array", "string", "mapping",
                                    "undefined"])
            if container == "array":
                case["sequence"] = [rng.choice(TEXTS)
                                    for _ in range(rng.randint(0, 4))]
            elif container == "string":
                case["sequence"] = rng.choice(TEXTS)
            elif container == "mapping":
                case["sequence"] = mapping
            cases.append(case)
        elif kind == "builtin-alias":
            cases.append({"kind": kind,
                          "function": rng.choice(["range", "tojson", "dict",
                                                   "namespace", "test_is_odd",
                                                   "test_is_lower"]),
                          "number": rng.randint(-25, 25),
                          "text": rng.choice(TEXTS + ["alpha", "ßeta", "É"]),
                          "value": json_value(rng),
                          "sort": rng.choice([True, False])})
        elif kind == "spread":
            spread_length = rng.randint(1, 3)
            start = rng.randint(-12, 12)
            step = rng.choice([-4, -2, -1, 1, 2, 4])
            stop = rng.randint(-12, 12)
            range_args = ([rng.randint(-12, 12)] if spread_length == 1 else
                          [start, stop] if spread_length == 2 else
                          [start, stop, step])
            cases.append({"kind": kind,
                          "range_args": range_args,
                          "payload": json_value(rng),
                          "options": {"sort_keys": rng.choice([True, False]),
                                      "ensure_ascii": rng.choice([True, False])},
                          "explicit_sort": rng.choice([True, False]),
                          "split_args": [rng.choice([",", "-", ":"]),
                                         rng.randint(0, 3)],
                          "macro_args": [rng.choice(NAMES)],
                          "macro_kwargs": {"right": rng.choice(["!", "?", "..."])}})
        elif kind == "builtin-null":
            cases.append({"kind": kind, "text": rng.choice(TEXTS),
                          "right": rng.choice([None, False, True, 0, 1,
                                               "x", [], {}, [1], {"x": 1}])})
        elif kind == "equality":
            scalar = lambda: rng.choice([False, True, 0, 1, 2, -1, 0.0, 1.0, 1.5])
            left = [scalar() for _ in range(rng.randint(0, 5))]
            right = [scalar() for _ in range(rng.randint(0, 5))]
            data = {key: scalar() for key in rng.sample(["a", "b", "c"], rng.randint(0, 3))}
            other = {key: scalar() for key in rng.sample(["a", "b", "c"], rng.randint(0, 3))}
            cases.append({"kind": kind, "left": left, "right": right,
                          "data": data, "other": other})
        elif kind == "float":
            values = [0.0, -0.0, 0.1, 1.0, 8.3, 100.0, 0.0001, 0.00001,
                      1e15, 1e16, 1.5e10, -2.5e-7, 5e-324,
                      1.7976931348623157e308,
                      rng.uniform(-1e20, 1e20), rng.uniform(-1e-12, 1e-12)]
            cases.append({"kind": kind, "value": rng.choice(values),
                          "data": [rng.choice(values) for _ in range(rng.randint(1, 5))]})
        elif kind == "int64":
            values = [-9223372036854775808, -999999999999999999,
                      -9007199254740993, -1, 1, 9007199254740993,
                      999999999999999999, 9223372036854775807]
            x = rng.choice(values)
            y = rng.choice([value for value in values if value != 0])
            cases.append({"kind": kind, "x": x, "y": y})
        elif kind == "string-filter":
            cases.append({"kind": kind, "value": rng.choice(TEXTS),
                          "old": rng.choice(["a", "_", " ", "x", "", "é"]),
                          "new": rng.choice(["X", "", "-", "β"]),
                          "count": rng.choice([-2, -1, 0, 1, 2, 5]),
                          "delimiter": rng.choice(["a", "_", " ", "-", "é"]),
                          "maxsplit": rng.choice([-2, -1, 0, 1, 2, 5]),
                          "slice_value": rng.choice(["", "Alpha", "a_b",
                                                     "  spaced  ", "x-y"]),
                          "chars": rng.choice([None, "", " ", "_", "a", "x"]),
                          "start": rng.choice([-8, -3, -1, 0, 1, 3, 8]),
                          "stop": rng.choice([-8, -3, -1, 0, 1, 3, 8]),
                          "step": rng.choice([-3, -2, -1, 1, 2, 3]),
                          "first": rng.choice(NAMES)})
        elif kind == "json-options":
            cases.append({"kind": kind,
                          "value": json_value(rng),
                          "ascii": rng.choice([True, False, 0, 1, -2, 0.0,
                                                2.5, "", "yes", [], [1],
                                                {}, {"enabled": True}, None]),
                          "sorted": rng.choice([True, False, 0, 1, -2, 0.0,
                                                 2.5, "", "yes", [], [1],
                                                 {}, {"enabled": True}, None]),
                          "indent": rng.choice([None, -1, 0, 1, 2, 4, "2",
                                                2147483648, 4294967297]),
                          "separators": rng.choice([
                              None, ",", 1, {}, [], [","], [",", ": "],
                              [",", ":"], [";", " = "], ["|", "->", "extra"],
                              [None, ":"], [True, ":"], [2.5, ":"],
                              [[1, "x"], ":"], [{"a": 1}, ":"]])})
        elif kind == "int-string":
            cases.append({"kind": kind,
                          "value": rng.choice(["", " ", "09", "0x0", "0xff",
                                               "0XFF", "0o17", "0O17", "0b101",
                                               "0B101", "+0xff", "-0x10", "0x",
                                               "0o-1", "--1", "12abc", ".5", "1.",
                                               "-0.5", "1e3", "1e-3", "nan", "inf",
                                               "9223372036854775808", "\u00a042\u00a0",
                                               "\u00851\u0085", "\u200342\u202f",
                                               "\u001c7\u001f", "\u3000-5\u3000"]),
                          "base": rng.choice([0, 2, 8, 10, 16, 36,
                                               0.0, 2.0, 8.0, 10.0, 16.0, 36.0,
                                               False]),
                          "default": rng.choice([-7, 0, 7, 42, False, 2.5])})
        elif kind == "float-string":
            cases.append({"kind": kind,
                          "value": rng.choice(["", "3junk", ".5", "1.", "-0.5",
                                               "1e3", "2e+", "nan", "NaN(foo)",
                                               "inf", "Infinity", "-INF", "0x1.8p2",
                                               "0x10", "0x1.8", "0x", "1e-308",
                                               "1e-320", "1e309", "0x1p-2000",
                                               "0x1p2000"]),
                          "default": rng.choice([-1.5, 0, 0.0, 7.0, 2,
                                                 True, False])})
        elif kind == "sum":
            values = [rng.choice([-9, -2, 0, 1, 3, 8, -1.5, 0.25, 2.5])
                      for _ in range(rng.randint(0, 8))]
            rows = [{"rank": rng.choice([-9, -2, 0, 1, 3, 8, -1.5, 0.25, 2.5])}
                    for _ in range(rng.randint(0, 6))]
            cases.append({"kind": kind, "numbers": values, "rows": rows,
                          "start": rng.choice([-7, 0, 4, -1.5, 0.25, 2.5]),
                          "row_start": rng.choice([-3, 0, 5, -0.5, 1.25])})
        elif kind == "sum-start":
            values = [rng.choice([-9, -2, 0, 1, 3, 8, -1.5, 0.25, 2.5])
                      for _ in range(rng.randint(0, 8))]
            cases.append({"kind": kind, "numbers": values,
                          "start": rng.choice([-7, 0, 4, -1.5, 0.25, 2.5,
                                                True, False])})
        elif kind == "tuple":
            first = rng.randint(-12, 12)
            second = rng.randint(-12, 12)
            cases.append({"kind": kind, "first": first, "second": second,
                          "empty": rng.choice([True, False]),
                          "low": min(first, second),
                          "high": max(first, second)})
        elif kind == "sort-values":
            values = (rng.sample(range(-30, 31), rng.randint(0, 8))
                      if rng.choice([True, False]) else
                      [rng.choice(NAMES) for _ in range(rng.randint(0, 8))])
            cases.append({"kind": kind, "numbers": values,
                          "reverse": rng.choice([True, False]),
                          "case_sensitive": rng.choice([True, False]),
                          "attribute": None})
        elif kind == "sort-records":
            rows = [{"name": rng.choice(NAMES), "rank": rng.randint(-20, 20)}
                    for _ in range(rng.randint(0, 7))]
            cases.append({"kind": kind, "rows": rows,
                          "reverse": rng.choice([True, False]),
                          "case_sensitive": rng.choice([True, False]),
                          "attribute": rng.choice(["rank", "name", None])})
        elif kind == "minmax-values":
            values = (rng.sample(range(-30, 31), rng.randint(0, 8))
                      if rng.choice([True, False]) else
                      [rng.choice(NAMES) for _ in range(rng.randint(0, 8))])
            cases.append({"kind": kind, "numbers": values,
                          "case_sensitive": rng.choice([True, False])})
        elif kind == "minmax-records":
            rows = [{"name": rng.choice(NAMES), "rank": rng.randint(-20, 20)}
                    for _ in range(rng.randint(0, 7))]
            cases.append({"kind": kind, "rows": rows,
                          "case_sensitive": rng.choice([True, False]),
                          "attribute": rng.choice(["rank", "name", None])})
        elif kind == "unique-values":
            cases.append({"kind": kind,
                          "numbers": [rng.choice([None, True, False, 0, 1, 2,
                                                  0.0, 1.0, 1.5, "0", "1",
                                                  "1.0", "A", "a", "ß"])
                                      for _ in range(rng.randint(0, 9))],
                          "case_sensitive": rng.choice([True, False])})
        elif kind == "unique-records":
            rows = [{"name": rng.choice(NAMES + ["a", "A"]),
                     "rank": rng.choice([-2, 0, 1, 1.0, 3, 7])}
                    for _ in range(rng.randint(0, 8))]
            cases.append({"kind": kind, "rows": rows,
                          "case_sensitive": rng.choice([True, False]),
                          "attribute": rng.choice(["rank", "name", None])})
        elif kind == "map-values":
            cases.append({"kind": kind,
                          "texts": [rng.choice(["0", "1", "2", "3", "bad", ".5"])
                                    for _ in range(rng.randint(0, 8))],
                          "default": rng.choice([-4, 0, 6, 10])})
        elif kind == "map-records":
            rows = [{"rank": rng.randint(-10, 10)}
                    for _ in range(rng.randint(0, 8))]
            if rows and rng.choice([True, False]):
                rows[rng.randrange(len(rows))].pop("rank")
            cases.append({"kind": kind, "rows": rows,
                          "attribute": rng.choice(["rank", "missing", None]),
                          "default": rng.choice([-4, 0, 6, 10])})
        elif kind == "select-values":
            values = [rng.choice([None, True, False, rng.randint(-5, 5),
                                  rng.choice(NAMES)])
                      for _ in range(rng.randint(0, 8))]
            cases.append({"kind": kind, "numbers": values,
                          "test": rng.choice(["boolean", "number", "integer",
                                              "float", "string", "none", "true",
                                              "false", "defined", "undefined",
                                              "iterable", "sequence", "mapping"]),
                          "reject": rng.choice([True, False])})
        elif kind == "select-records":
            rows = [{"name": rng.choice(NAMES + ["a", "A"]),
                     "rank": rng.randint(-10, 10)}
                    for _ in range(rng.randint(0, 8))]
            attribute = rng.choice(["rank", "name", "missing"])
            tests = (["odd", "even", "integer", "number", "defined", "undefined"]
                     if attribute == "rank" else
                     (["string", "lower", "upper", "defined", "undefined"]
                      if attribute == "name" else ["defined", "undefined"]))
            cases.append({"kind": kind, "rows": rows, "attribute": attribute,
                          "test": rng.choice(tests),
                          "argument": rng.randint(-3, 3)})
        elif kind == "string-loop":
            cases.append({"kind": kind,
                          "text": rng.choice(TEXTS + ["abc", "é", "😀x", "aé😀"]),
                          "skip": rng.choice(["a", "x", "é", "😀", " "])})
        elif kind == "range":
            argc = rng.randint(1, 3)
            args = [rng.randint(-20, 20)]
            if argc > 1:
                args.append(rng.choice([rng.randint(-20, 20), True, False,
                                        rng.uniform(-20, 20)]))
            if argc > 2:
                args.append(rng.choice([rng.choice([-7, -3, -2, -1, 1, 2, 3, 7]),
                                        True,
                                        rng.choice([-2.5, -1.0, 1.5, 4.0])]))
            cases.append({"kind": kind, "argc": argc,
                          "first": args[0],
                          "second": args[1] if argc > 1 else None,
                          "third": args[2] if argc > 2 else None})
        elif kind == "object-build":
            keys = ["a", "b", "extra", "z"]
            pair_keys = [rng.choice(keys + [0, 1, 2, True, False, None])
                         for _ in range(rng.randint(0, 5))]
            mapping_keys = rng.sample(keys, rng.randint(0, 4))
            scalar = lambda: rng.choice([None, False, True, rng.randint(-9, 9),
                                         rng.choice(NAMES)])
            cases.append({"kind": kind,
                          "pairs": [[key, scalar()] for key in pair_keys],
                          "mapping": {key: scalar() for key in mapping_keys},
                          "extra": scalar(),
                          "tuple_key": [rng.choice([0, 1, 2, "a", "b"]),
                                        rng.choice([0, 1, 2, "x", "y"])],
                          "lookup": rng.choice(pair_keys) if pair_keys else "missing"})
        elif kind == "utf8-bytes":
            cases.append({"kind": kind,
                          "value": rng.choice(["é", "😀a", "aé😀", "ñ", "Aé", "éA", "𐀀x"])})
        elif kind == "method-string":
            cases.append({"kind": kind,
                          "text": rng.choice(["123", "0xff", "bad", "1.5", "", "a\nb", "ßeta"]),
                          "integer": rng.randint(-5, 5),
                          "float_default": rng.choice([-1.5, 0.0, 2.5]),
                          "base": rng.choice([0, 2, 8, 10, 16, 36]),
                          "width": rng.choice([0, 1, 3, "--", True]),
                          "stop": rng.randint(0, 7),
                          "step": rng.choice([-2, -1, 1, 2])})
        elif kind == "method-array":
            values = [rng.randint(-9, 9) for _ in range(rng.randint(0, 7))]
            cases.append({"kind": kind, "numbers": values,
                          "stop": rng.randint(0, len(values)),
                          "step": rng.choice([-2, -1, 1, 2]),
                          "fallback": [rng.randint(0, 5)]})
        elif kind == "method-mapping":
            keys = rng.sample(["a", "b", "x", "z"], rng.randint(0, 4))
            cases.append({"kind": kind,
                          "data": {key: rng.randint(-9, 9) for key in keys},
                          "key": rng.choice(keys) if keys else "missing",
                          "default": rng.randint(-5, 5),
                          "reverse": rng.choice([True, False]),
                          "case_sensitive": rng.choice([True, False]),
                          "by": rng.choice(["key", "value"])})
        elif kind == "method-int":
            cases.append({"kind": kind,
                          "value": rng.choice([-9223372036854775808, -9, -1, 0, 1, 9,
                                                9223372036854775807]),
                          "fallback": rng.randint(-9, 9)})
        elif kind == "method-float":
            cases.append({"kind": kind,
                          "value": rng.choice([-9.5, -1.0, -0.0, 0.0, 1.25, 2.5,
                                                9.5]),
                          "fallback": rng.randint(-5, 5)})
        elif kind == "method-bool":
            cases.append({"kind": kind, "value": rng.choice([True, False])})
        elif kind == "method-empty":
            cases.append({"kind": kind, "receiver": rng.choice(["none", "undefined"])})
        else:
            cases.append({"kind": kind})
    # Ensure every seed exercises dynamic calls through a saved builtin value.
    cases.append({"kind": "builtin-alias",
                  "function": rng.choice(["range", "tojson", "dict",
                                           "namespace", "test_is_odd",
                                           "test_is_lower"]),
                  "number": rng.randint(-25, 25),
                  "text": rng.choice(TEXTS + ["alpha", "ßeta", "É"]),
                  "value": json_value(rng),
                  "sort": rng.choice([True, False])})
    spread_length = rng.randint(1, 3)
    start = rng.randint(-12, 12)
    step = rng.choice([-4, -2, -1, 1, 2, 4])
    stop = rng.randint(-12, 12)
    cases.append({"kind": "spread",
                  "range_args": ([rng.randint(-12, 12)] if spread_length == 1 else
                                 [start, stop] if spread_length == 2 else
                                 [start, stop, step]),
                  "payload": json_value(rng),
                  "options": {"sort_keys": rng.choice([True, False]),
                              "ensure_ascii": rng.choice([True, False])},
                  "explicit_sort": rng.choice([True, False]),
                  "split_args": [rng.choice([",", "-", ":"]),
                                 rng.randint(0, 3)],
                  "macro_args": [rng.choice(NAMES)],
                  "macro_kwargs": {"right": rng.choice(["!", "?", "..."])}})
    return cases


def elisp(value):
    if value is None:
        return "nil"
    if value is True:
        return "t"
    if value is False:
        return ":false"
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, list):
        return "[" + " ".join(elisp(item) for item in value) + "]"
    if isinstance(value, dict):
        if not value:
            return "#s(hash-table test equal)"
        return "(" + " ".join(f"({elisp(key)} . {elisp(item)})"
                                for key, item in value.items()) + ")"
    raise TypeError(type(value))


all_cases = []
for seed in SEEDS:
    generated = make_cases(seed)
    all_cases.extend(generated)
    print(f"random shape seed: {seed}; cases: {len(generated)}")

(ROOT / "chat-random-shapes.json").write_text(
    json.dumps({"cases": all_cases}, ensure_ascii=False, separators=(",", ":")),
    encoding="utf-8")
(ROOT / "fixtures/chat-random-shapes-data.el").write_text(
    ";;; Generated by gen-chat-random-shapes.py.\n"
    f"(setq nl-llm-chat-random-shape-cases {elisp(all_cases)})\n",
    encoding="utf-8")
print(f"random shape total: {len(all_cases)} across {len(SEEDS)} seeds")
