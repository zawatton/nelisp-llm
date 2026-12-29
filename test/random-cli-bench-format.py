#!/usr/bin/env python3
"""Compare full-row llama-bench serializers with reference-derived C++ code."""

import argparse
import json
import random
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path("/tmp/llama-ref/tools/llama-bench/llama-bench.cpp")
SEEDS = (1, 17, 1729, 104729, 104743, 8675309, 3, 65537)
FORMATS = ("csv", "json", "jsonl", "sql")


def extract_function(source, signature):
    start = source.index(signature)
    opening = source.index("{", start)
    depth = 0
    for pos in range(opening, len(source)):
        if source[pos] == "{":
            depth += 1
        elif source[pos] == "}":
            depth -= 1
            if depth == 0:
                return source[start:pos + 1]
    raise RuntimeError(f"cannot extract {signature}")


def reference_parts():
    source = SOURCE.read_text(encoding="utf-8")
    fields_start = source.index("static const std::vector<std::string> fields = {")
    fields_end = source.index("};", fields_start)
    fields = re.findall(r'"([a-zA-Z0-9_]+)"', source[fields_start:fields_end])
    get_type = extract_function(source, "static field_type get_field_type(")
    csv = extract_function(source, "static std::string escape_csv(")
    json_escape = extract_function(source, "static std::string escape_json(")
    json_format = extract_function(source, "static std::string format_json_value(")
    sql_type = extract_function(source, "static std::string get_sql_field_type(")
    join = extract_function(source, "template <class T> static std::string join(")
    return fields, get_type, csv, json_escape, json_format, sql_type, join


def compile_reference(directory, parts):
    fields, get_type, csv, json_escape, json_format, sql_type, join = parts
    field_init = ",".join(json.dumps(field) for field in fields)
    source = (
        "#include <cassert>\n#include <cstdint>\n#include <cstdio>\n#include <cstdlib>\n#include <iostream>\n"
        "#include <sstream>\n#include <string>\n#include <vector>\n"
        + join + "\n"
        + "struct test { enum field_type { STRING, BOOL, INT, FLOAT }; "
        + get_type + " };\n"
        + "struct csv_printer { " + csv + " };\n"
        + json_escape + "\n" + json_format + "\n"
        + "struct sql_printer { " + sql_type + " };\n"
        + "int main(){std::vector<std::string> fields={" + field_init +
        "}; int cases; std::cin>>cases; std::string hex; "
        "while(cases--){std::vector<std::string> values; "
        "for(size_t i=0;i<fields.size();++i){std::cin>>hex;std::string v;"
        "for(size_t j=0;j+1<hex.size();j+=2){unsigned x;"
        "sscanf(hex.substr(j,2).c_str(),\"%x\",&x);v.push_back((char)x);}"
        "values.push_back(v);} std::vector<uint64_t> ns={10,20,30};"
        "std::vector<double> ts={1.25,2.5,5.0};"
        "std::cout<<\"CSV_START\\n\"<<join(fields,\",\")<<\"\\n\";"
        "std::vector<std::string> escaped;for(const auto &v:values)"
        "escaped.push_back(csv_printer::escape_csv(v));"
        "std::cout<<join(escaped,\",\")<<\"\\nCSV_END\\n\";"
        "std::cout<<\"JSON_START\\n[\\n  {\\n\";"
        "for(size_t i=0;i<fields.size();++i)std::cout<<\"    \\\"\"<<fields[i]"
        "<<\"\\\": \"<<format_json_value(fields[i],values[i])<<\",\\n\";"
        "std::cout<<\"    \\\"samples_ns\\\": [ \"<<join(ns,\", \")"
        "<<\" ],\\n    \\\"samples_ts\\\": [ \"<<join(ts,\", \")"
        "<<\" ]\\n  }\\n]\\nJSON_END\\n\";"
        "std::cout<<\"JSONL_START\\n{\";"
        "for(size_t i=0;i<fields.size();++i)std::cout<<\"\\\"\"<<fields[i]"
        "<<\"\\\": \"<<format_json_value(fields[i],values[i])<<\", \";"
        "std::cout<<\"\\\"samples_ns\\\": [ \"<<join(ns,\", \")"
        "<<\" ], \\\"samples_ts\\\": [ \"<<join(ts,\", \")"
        "<<\" ]}\\nJSONL_END\\n\";"
        "std::cout<<\"SQL_START\\nCREATE TABLE IF NOT EXISTS llama_bench (\\n\";"
        "for(size_t i=0;i<fields.size();++i)std::cout<<\"  \"<<fields[i]<<\" \""
        "<<sql_printer::get_sql_field_type(fields[i])<<(i+1<fields.size()?\",\":\"\")<<\"\\n\";"
        "std::cout<<\");\\n\\nINSERT INTO llama_bench (\"<<join(fields,\", \")"
        "<<\") VALUES (\";for(size_t i=0;i<values.size();++i)"
        "std::cout<<\"'\"<<values[i]<<\"'\"<<(i+1<values.size()?\", \":\"\");"
        "std::cout<<\");\\nSQL_END\\n\";}}\n")
    cpp = directory / "full-row.cpp"
    binary = directory / "full-row"
    cpp.write_text(source, encoding="utf-8")
    result = subprocess.run(["g++", "-std=c++17", "-O2", str(cpp), "-o", str(binary)],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, check=False)
    if result.returncode:
        raise RuntimeError(result.stderr[:1800])
    return binary


def field_types(parts):
    source = SOURCE.read_text(encoding="utf-8")
    start = source.index("static field_type get_field_type(")
    end = source.index("std::vector<std::string> get_values()", start)
    body = source[start:end]
    result = {}
    for block in re.finditer(
            r'if \((.*?)\) \{\s*return (INT|BOOL|FLOAT|STRING);\s*\}',
            body, re.S):
        for field in re.findall(r'field == "([a-zA-Z0-9_]+)"', block.group(1)):
            result[field] = block.group(2)
    return result


def make_cases(seed, count, fields, types):
    rng = random.Random(seed)
    cases = []
    text_shapes = ('plain', 'quote"slash\\', 'tab\tcontrol\x01end',
                   'comma,value', 'space value', "apostrophe'value")
    for index in range(count):
        row = {}
        for field in fields:
            kind = types.get(field, "STRING")
            if kind == "STRING":
                value = text_shapes[(index + rng.randrange(len(text_shapes))) % len(text_shapes)]
                value += f"_{field[:4]}_{rng.randrange(100)}"
            elif kind == "BOOL":
                value = rng.choice((0, 1))
            elif kind == "FLOAT":
                value = round(rng.uniform(0.01, 999.99), 6)
            else:
                value = rng.choice((0, 1, -1, 42, 2147483647, rng.randrange(10**10)))
            row[field] = value
        row["samples_ns"] = [10, 20, 30]
        row["samples_ts"] = [1.25, 2.5, 5.0]
        cases.append(row)
    return cases


def lisp_value(value):
    if isinstance(value, str):
        pieces, start = [], 0
        for index, char in enumerate(value):
            if ord(char) < 32:
                if index > start:
                    pieces.append(json.dumps(value[start:index], ensure_ascii=True))
                pieces.append(f"(string {ord(char)})")
                start = index + 1
        if start < len(value):
            pieces.append(json.dumps(value[start:], ensure_ascii=True))
        if not pieces:
            pieces.append('""')
        return pieces[0] if len(pieces) == 1 else "(concat " + " ".join(pieces) + ")"
    if isinstance(value, list):
        return "'(" + " ".join(map(str, value)) + ")"
    if isinstance(value, float):
        return repr(value)
    return str(value)


def lisp_row(row):
    props = []
    for field, value in row.items():
        key = ":" + field.replace("_", "-")
        if field in ("cpu_strict", "no_kv_offload", "embeddings", "no_host", "repack"):
            expression = "t" if value else "nil"
        else:
            expression = lisp_value(value)
        props.extend((key, expression))
    return "(list " + " ".join(props) + ")"


def reference_output(binary, cases, fields, types):
    payload = [str(len(cases))]
    for row in cases:
        payload.extend((f"{row[field]:.6f}" if types.get(field) == "FLOAT"
                        else str(row[field])).encode("utf-8").hex()
                       for field in fields)
    result = subprocess.run([str(binary)], input=" ".join(payload), text=True,
                            stdout=subprocess.PIPE, check=True)
    return split_blocks(result.stdout)


def split_blocks(output):
    blocks = {name: [] for name in FORMATS}
    for name in FORMATS:
        matches = list(re.finditer(
            rf"{name.upper()}_START\n(.*?)\n{name.upper()}_END\n", output, re.S))
        if not matches:
            raise RuntimeError(f"missing {name} output block")
        blocks[name] = [match.group(1) + "\n" for match in matches]
    return blocks


def run_lisp(runner, cases, fields):
    source = "(load-file " + json.dumps(str(ROOT / "lisp/nl-llm-cli.el")) + ")\n"
    for row in cases:
        source += "(let ((row " + lisp_row(row) + "))\n"
        for format_name in FORMATS:
            source += (f"(princ \"{format_name.upper()}_START\\n\") "
                       f"(princ (nl-llm-cli-bench-format (list row) '{format_name})) "
                       f"(princ \"{format_name.upper()}_END\\n\")\n")
        source += ")\n"
    with tempfile.NamedTemporaryFile("w", suffix=".el", encoding="utf-8") as file:
        file.write(source)
        file.flush()
        command = ([runner, "--load", file.name] if Path(runner).name == "nelisp"
                   else [runner, "-Q", "--batch", "-L", str(ROOT / "lisp"),
                         "-l", file.name])
        result = subprocess.run(command, text=True, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, check=False)
    if result.returncode:
        raise RuntimeError(result.stderr[-1200:])
    output = result.stdout
    # Blocks repeat, so return a list for each format using the exact markers.
    actual = {name: [] for name in FORMATS}
    for name in FORMATS:
        for match in re.finditer(
                rf"{name.upper()}_START\n(.*?)\n{name.upper()}_END\n", output, re.S):
            actual[name].append(match.group(1) + "\n")
    return actual


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True)
    parser.add_argument("--cases", type=int, default=25)
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    args = parser.parse_args()
    parts = reference_parts()
    fields, types = parts[0], field_types(parts)
    total = mismatches = 0
    with tempfile.TemporaryDirectory(prefix="llm-bench-format-") as temp:
        binary = compile_reference(Path(temp), parts)
        for seed in map(int, args.seeds.split(",")):
            cases = make_cases(seed, args.cases, fields, types)
            expected = reference_output(binary, cases, fields, types)
            actual = run_lisp(args.runner, cases, fields)
            failures = []
            for name in FORMATS:
                if len(actual[name]) != len(expected[name]):
                    raise SystemExit(f"{name} seed={seed}: expected {len(expected[name])}, "
                                     f"got {len(actual[name])}")
                for index, (want, got) in enumerate(zip(expected[name], actual[name])):
                    if want != got:
                        failures.append((name, index, want, got))
            total += len(cases)
            mismatches += len(failures)
            print(f"bench_full_rows={len(cases)} seed={seed} mismatches={len(failures)}")
            for name, index, want, got in failures[:2]:
                offset = next((i for i, (a, b) in enumerate(zip(want, got))
                               if a != b), min(len(want), len(got)))
                print(f"  format={name} row={index} offset={offset} "
                      f"expected={want[max(0,offset-50):offset+100]!r} "
                      f"actual={got[max(0,offset-50):offset+100]!r}")
    print(f"bench_full_total={total} mismatches={mismatches}")
    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
