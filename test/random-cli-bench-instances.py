#!/usr/bin/env python3
"""Compare llama-bench instance ordering with loops extracted from b13726."""

import argparse
import json
import os
import random
import re
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path("/tmp/llama-ref/tools/llama-bench/llama-bench.cpp")
REFERENCE = Path(os.environ.get(
    "LLAMA_BENCH_REF", "/tmp/llama-ref/build/bin/llama-bench"))
SEEDS = (1, 17, 1729, 104729, 104743, 8675309, 3, 65537)
ALIASES = {"fit_params_target": "fit_target",
           "fit_params_min_ctx": "fit_min_ctx"}


def source_order_and_loops():
    source = SOURCE.read_text(encoding="utf-8")
    start = source.index("static std::vector<cmd_params_instance> get_cmd_params_instances")
    end = source.index("// clang-format on", start)
    block = source[start:end]
    lines = block.splitlines()
    outer = []
    for line in lines:
        match = re.search(r"for \(const auto & (\w+) : params\.(\w+)\)", line)
        if not match:
            if outer:
                break
            continue
        outer.append((match.group(1), match.group(2)))
        if match.group(2) == "poll":
            break
    if not outer or outer[-1][1] != "poll":
        raise RuntimeError("could not extract full llama-bench outer loop order")
    prompt_line = next(line.strip() for line in lines
                       if "if (n_prompt == 0)" in line)
    gen_line = next(line.strip() for line in lines if "if (n_gen == 0)" in line)
    pg_line = next(line.strip() for line in lines
                   if "if (n_pg.first == 0 && n_pg.second == 0)" in line)
    return outer, "\n".join(line.strip() for line in lines
                            if re.search(r"for \(const auto & \w+ : params\.\w+\)", line)
                            and any(re.search(rf"params\.{field}\b", line)
                                    for _, field in outer)), prompt_line, gen_line, pg_line


def make_cases(seed, count, fields):
    rng = random.Random(seed)
    cases = []
    for index in range(count):
        dims = {field: [rng.randint(-2, 4)] for _, field in fields}
        shape = index % 8
        changed = (0 if shape == 0 else
                   rng.randint(1, min(len(fields), (0, 1, 2, 4, 8, 12, 18, 26)[shape])))
        for field in rng.sample([name for _, name in fields], changed):
            size = rng.randint(2, 3) if changed <= 4 else 1
            vals = [rng.randint(-2, 4) for _ in range(size)]
            if index % 13 == 0:
                vals[-1] = vals[0]
            dims[field] = vals
        prompts = [rng.choice((0, 1, 4, 16)) for _ in range(rng.randint(1, 3))]
        generations = [rng.choice((0, 1, 5, 32)) for _ in range(rng.randint(1, 3))]
        pairs = [(rng.choice((0, 2, 8)), rng.choice((0, 3, 24)))
                 for _ in range(rng.randint(0, 3))]
        cases.append((dims, prompts, generations, pairs))
    return cases


def cpp_oracle(directory, fields, loops, prompt_skip, gen_skip, pg_skip):
    vector_fields = ", ".join(field for _, field in fields)
    names = [var for var, _ in fields]
    printed = "".join(f"std::cout<<'\\t'<<{var};" for var in names)
    inner = (
        "for(const auto & n_prompt:params.n_prompt){ " + prompt_skip + " continue; } " +
        " std::cout<<\"ROW\";" + printed +
        "std::cout<<'\\t'<<n_prompt<<'\\t'<<0<<'\\n'; }"
        "for(const auto & n_gen:params.n_gen){ " + gen_skip + " continue; } " +
        " std::cout<<\"ROW\";" + printed +
        "std::cout<<'\\t'<<0<<'\\t'<<n_gen<<'\\n'; }"
        "for(const auto & n_pg:params.n_pg){ " + pg_skip + " continue; } " +
        " std::cout<<\"ROW\";" + printed +
        "std::cout<<'\\t'<<n_pg.first<<'\\t'<<n_pg.second<<'\\n'; }"
    )
    struct = ("struct Params{std::vector<int> " + vector_fields +
              ",n_prompt,n_gen;"
              "std::vector<std::pair<int,int>> n_pg;};\n")
    loads = "".join(
        f"{{int n;std::cin>>n;params.{field}.resize(n);"
        f"for(int &v:params.{field})std::cin>>v;}}"
        for _, field in fields)
    code = ("#include <iostream>\n#include <utility>\n#include <vector>\n" + struct +
            "int main(){int cases;std::cin>>cases;while(cases--){Params params;" + loads +
            "{int n;std::cin>>n;params.n_prompt.resize(n);for(int &v:params.n_prompt)std::cin>>v;}"
            "{int n;std::cin>>n;params.n_gen.resize(n);for(int &v:params.n_gen)std::cin>>v;}"
            "{int n;std::cin>>n;while(n--){int a,b;std::cin>>a>>b;params.n_pg.emplace_back(a,b);}}"
            + loops + inner + "}}}\n")
    cpp, binary = directory / "instances.cpp", directory / "instances"
    cpp.write_text(code, encoding="utf-8")
    result = subprocess.run(["g++", "-std=c++17", "-O2", str(cpp), "-o", str(binary)],
                            capture_output=True, text=True, check=False)
    if result.returncode:
        raise RuntimeError(result.stderr[:1800])
    return binary


def lisp_value(value):
    if isinstance(value, (list, tuple)):
        return "(" + " ".join(lisp_value(item) for item in value) + ")"
    return str(value)


def run_lisp(runner, cases, fields):
    lisp_keys = [":" + ALIASES.get(field, field).replace("_", "-")
                 for _, field in fields]
    row_keys = "(" + " ".join(lisp_keys + [":n-prompt", ":n-gen"]) + ")"
    forms, input_rows = [], []
    for dims, prompts, generations, pairs in cases:
        plist = []
        for _, field in fields:
            values = dims[field]
            plist.extend((":" + ALIASES.get(field, field).replace("_", "-"),
                          lisp_value(values)))
            input_rows.extend([str(len(values)), *map(str, values)])
        plist.extend((":n-prompt", lisp_value(prompts), ":n-gen",
                      lisp_value(generations), ":n-pg", lisp_value(pairs)))
        input_rows.extend([str(len(prompts)), *map(str, prompts),
                           str(len(generations)), *map(str, generations),
                           str(len(pairs)), *(str(x) for pair in pairs for x in pair)])
        forms.append(
            "(dolist (row (nl-llm-cli-bench-instances '(" +
            " ".join(map(str, plist)) + "))) (princ \"ROW\") "
            "(dolist (key '" + row_keys + ") (princ (format \"\\t%s\" "
            "(or (plist-get row key) 0)))) (princ \"\\n\"))")
    source = ("(load-file " + json.dumps(str(ROOT / "lisp/nl-llm-cli.el")) + ")\n" +
              "(princ (format \"DEFAULT\\t%d\\n\" (car (plist-get "
              "(nl-llm-cli-bench-default-dimensions) :n-threads))))\n" +
              "\n".join(forms))
    with tempfile.NamedTemporaryFile("w", suffix=".el", encoding="utf-8") as file:
        file.write(source)
        file.flush()
        command = ([runner, "--load", file.name] if Path(runner).name == "nelisp"
                   else [runner, "-Q", "--batch", "-L", str(ROOT / "lisp"),
                         "-l", file.name])
        result = subprocess.run(command, input=f"{len(cases)} " + " ".join(input_rows),
                                text=True, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, check=False)
    if result.returncode:
        raise RuntimeError(result.stderr[-1200:] + "\nLISP-TAIL\n" + source[-800:])
    default_threads = next(int(line.split("\t")[1]) for line in result.stdout.splitlines()
                           if line.startswith("DEFAULT\t"))
    rows = [tuple(map(int, line.split("\t")[1:]))
            for line in result.stdout.splitlines() if line.startswith("ROW\t")]
    return rows, default_threads


def reference_default_threads():
    result = subprocess.run([str(REFERENCE), "--help"], text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            check=False)
    match = re.search(r"--threads[^\n]*\(default: (\d+)\)", result.stdout)
    if not match:
        raise RuntimeError("could not read llama-bench default thread count")
    return int(match.group(1))


def reference_run(binary, cases, fields):
    payload = [str(len(cases))]
    for dims, prompts, generations, pairs in cases:
        for _, field in fields:
            values = dims[field]
            payload.extend((str(len(values)), *map(str, values)))
        payload.extend((str(len(prompts)), *map(str, prompts),
                        str(len(generations)), *map(str, generations),
                        str(len(pairs)), *(str(x) for pair in pairs for x in pair)))
    result = subprocess.run([str(binary)], input=" ".join(payload), text=True,
                            stdout=subprocess.PIPE, check=True)
    return [tuple(map(int, line.split("\t")[1:])) for line in result.stdout.splitlines()
            if line.startswith("ROW\t")]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True)
    parser.add_argument("--cases", type=int, default=25)
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    args = parser.parse_args()
    fields, loops, prompt_skip, gen_skip, pg_skip = source_order_and_loops()
    mismatches = total = 0
    with tempfile.TemporaryDirectory(prefix="llm-bench-instances-") as temp:
        oracle = cpp_oracle(Path(temp), fields, loops, prompt_skip, gen_skip, pg_skip)
        for seed in map(int, args.seeds.split(",")):
            cases = make_cases(seed, args.cases, fields)
            expected = reference_run(oracle, cases, fields)
            actual, default_threads = run_lisp(args.runner, cases, fields)
            if default_threads != reference_default_threads():
                raise SystemExit(f"seed={seed}: default threads expected "
                                 f"{reference_default_threads()}, got {default_threads}")
            if len(expected) != len(actual):
                raise SystemExit(f"seed={seed}: expected {len(expected)} rows, got {len(actual)}")
            failures = [(index, want, got) for index, (want, got) in
                        enumerate(zip(expected, actual)) if want != got]
            total += len(expected)
            mismatches += len(failures)
            print(f"bench_instance_rows={len(expected)} seed={seed} mismatches={len(failures)}")
            for failure in failures[:3]:
                print(f"  row={failure[0]} expected={failure[1]} actual={failure[2]}")
    print(f"bench_instances_total={total} mismatches={mismatches}")
    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
