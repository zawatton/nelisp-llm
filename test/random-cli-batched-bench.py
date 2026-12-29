#!/usr/bin/env python3
"""Compare batched-bench workload planning and row metrics with b13726 code."""

import argparse
import json
import random
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path("/tmp/llama-ref/tools/batched-bench/batched-bench.cpp")
SEEDS = (1, 17, 1729, 104729, 104743, 8675309, 3, 65537)
FIELDS = ("n_kv_max", "n_batch", "n_ubatch", "flash_attn", "is_pp_shared",
          "n_gpu_layers", "n_threads", "n_threads_batch", "pp", "tg",
          "pl", "n_kv", "t_pp", "speed_pp", "t_tg", "speed_tg", "t",
          "speed")


def source_statement(needle):
    for line in SOURCE.read_text(encoding="utf-8").splitlines():
        if needle in line:
            return line.strip()
    raise RuntimeError(f"reference statement missing: {needle}")


def make_cases(seed, count):
    rng = random.Random(seed)
    cases = []
    shapes = (1, 2, 3, 4, 5, 6, 8, 12)
    for i in range(count):
        shape = shapes[i % len(shapes)]
        pp = sorted(rng.sample(range(1, 300), shape))
        tg = sorted(rng.sample(range(1, 200), max(1, min(shape, 5))))
        pl = sorted(rng.sample(range(1, 20), max(1, min(shape, 4))))
        if i % 11 == 0:
            pp.append(pp[-1])
        tpp, ttg = rng.randint(1000, 4_000_000), rng.randint(1000, 8_000_000)
        cases.append({
            "max": rng.randint(100, 10000), "shared": bool(rng.randrange(2)),
            "unified": bool(rng.randrange(2)), "pp": pp, "tg": tg, "pl": pl,
            "tpp": tpp, "ttg": ttg,
            "config": (rng.choice((128, 256, 512, 2048)),
                       rng.choice((32, 64, 128, 512)), rng.randrange(4),
                       rng.choice((-1, 0, 8, 99)), rng.choice((1, 2, 4, 8)),
                       rng.choice((1, 2, 4, 8))),
            "strings": i % 3 == 0,
        })
    return cases


def lisp_value(value):
    if isinstance(value, bool):
        return "t" if value else "nil"
    if isinstance(value, list):
        return "(" + " ".join(map(str, value)) + ")"
    return str(value)


def compile_reference(directory):
    src = SOURCE.read_text(encoding="utf-8")
    start = src.index("const int n_ctx_req =")
    nctx = src[start:src.index(";", start) + 1].strip()
    statements = [source_statement("const float t_pp ="),
                  source_statement("const float t_tg ="),
                  source_statement("const float t    ="),
                  source_statement("const float speed_pp ="),
                  source_statement("const float speed_tg ="),
                  source_statement("const float speed    =")]
    headers = [source_statement('LOG("|%6s | %6s').replace("LOG(", "std::printf("),
               source_statement('LOG("|%6s-|-%6s').replace("LOG(", "std::printf(")]
    # The source expression is placed directly in this small oracle; only the
    # hardware/model setup is replaced with stdin values.
    code = ("#include <cstdio>\n#include <iostream>\n#include <vector>\n"
            "struct Params { bool kv_unified; };\n"
            "int main(){ int maximum, shared, unified, tppus, ttgus, a,b,c;"
            "int n_batch,n_ubatch,flash_attn,n_gpu_layers,n_threads,n_threads_batch;"
            "std::cout<<\"HEADER\\t\";" + headers[0] +
            "std::cout<<\"HEADER\\t\";" + headers[1] +
            "while(std::cin>>maximum>>shared>>unified>>tppus>>ttgus>>n_batch>>n_ubatch>>flash_attn>>n_gpu_layers>>n_threads>>n_threads_batch>>a>>b>>c){"
            "std::vector<int> p(a),g(b),l(c);for(int &x:p)std::cin>>x;"
            "for(int &x:g)std::cin>>x;for(int &x:l)std::cin>>x;"
            "Params params{bool(unified)}; for(int pp:p)for(int tg:g)for(int pl:l){"
            "int n_kv_max=maximum; bool is_pp_shared=shared; int n_ctx_req; "
            + nctx.replace("const int n_ctx_req =", "n_ctx_req =") +
            "if(n_ctx_req>n_kv_max)continue; int n_kv=n_ctx_req;"
            "long long t_pp_start=0,t_pp_end=tppus,t_tg_start=tppus,t_tg_end=tppus+ttgus;"
            "int n_ctx_unused=0; " + " ".join(statements) +
            "std::printf(\"ROW\\t%d\\t%d\\t%d\\t%d\\t%d\\t%d\\t%d\\t%d\\t%d\\t%d\\t%d\\t%d\\t%.6f\\t%.6f\\t%.6f\\t%.6f\\t%.6f\\t%.6f\\n\","
            "n_kv_max,n_batch,n_ubatch,flash_attn,is_pp_shared,n_gpu_layers,n_threads,n_threads_batch,pp,tg,pl,n_kv,t_pp,speed_pp,t_tg,speed_tg,t,speed);"
            "std::printf(\"MD\\t|%6d | %6d | %4d | %6d | %8.3f | %8.2f | %8.3f | %8.2f | %8.3f | %8.2f |\\n\","
            "pp,tg,pl,n_kv,t_pp,speed_pp,t_tg,speed_tg,t,speed);}}}\n")
    cpp = directory / "oracle.cpp"
    binary = directory / "oracle"
    cpp.write_text(code, encoding="utf-8")
    result = subprocess.run(["g++", "-std=c++17", "-O2", str(cpp), "-o", str(binary)],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            check=False, text=True)
    if result.returncode:
        raise RuntimeError(result.stderr[-1800:])
    return binary


def lisp_run(runner, cases):
    forms = []
    for case in cases:
        pp = case["pp"]
        tg = case["tg"]
        pl = case["pl"]
        if case["strings"]:
            pp, tg, pl = (json.dumps(",".join(map(str, values)))
                          for values in (pp, tg, pl))
        else:
            pp, tg, pl = (lisp_value(values) for values in (pp, tg, pl))
        batch, ubatch, flash, gpu, threads, threads_batch = case["config"]
        params = (f"'(:n-kv-max {case['max']} :is-pp-shared "
                  f"{lisp_value(case['shared'])} :kv-unified "
                  f"{lisp_value(case['unified'])} :n-pp {pp} :n-tg {tg} "
                  f":n-pl {pl} :n-batch {batch} :n-ubatch {ubatch} "
                  f":flash-attn {flash} :n-gpu-layers {gpu} "
                  f":n-threads {threads} :n-threads-batch {threads_batch})")
        forms.append(
            f"(let* ((p {params}) (rows (nl-llm-cli-batched-bench-plan p))) "
            "(dolist (row rows) (princ (nl-llm-cli-batched-bench-format-row "
            f"p row {case['tpp']} {case['ttg']} 'jsonl)) "
            "(princ (concat \"MD\\t\" (nl-llm-cli-batched-bench-format-row "
            f"p row {case['tpp']} {case['ttg']} 'md)))))")
    header = ("(dolist (line (split-string (nl-llm-cli-batched-bench-md-header) "
              "\"\\n\" t)) (princ (concat \"HEADER\\t\" line \"\\n\")))\n")
    source = ("(load-file " + json.dumps(str(ROOT / "lisp/nl-llm-cli.el")) + ")\n" +
              header +
              "\n".join(forms))
    with tempfile.NamedTemporaryFile("w", suffix=".el", encoding="utf-8") as file:
        file.write(source)
        file.flush()
        command = ([runner, "--load", file.name] if Path(runner).name == "nelisp"
                   else [runner, "-Q", "--batch", "-L", str(ROOT / "lisp"),
                         "-l", file.name])
        result = subprocess.run(command, text=True, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, check=False)
    if result.returncode:
        raise RuntimeError(result.stderr[-1000:])
    rows, markdown, headers = [], [], []
    for line in result.stdout.splitlines():
        if line.startswith("{"):
            rows.append(json.loads(line))
        elif line.startswith("MD\t"):
            markdown.append(line[3:])
        elif line.startswith("HEADER\t"):
            headers.append(line[7:])
    return rows, markdown, headers


def reference_run(binary, cases):
    data = []
    for case in cases:
        p, g, l = case["pp"], case["tg"], case["pl"]
        data.append(" ".join(map(str, (case["max"], int(case["shared"]),
                                       int(case["unified"]), case["tpp"],
                                       case["ttg"], *case["config"],
                                       len(p), len(g), len(l),
                                       *p, *g, *l))))
    result = subprocess.run([str(binary)], input="\n".join(data) + "\n",
                            text=True, stdout=subprocess.PIPE, check=True)
    rows, markdown, headers = [], [], []
    for line in result.stdout.splitlines():
        if line.startswith("ROW\t"):
            rows.append(tuple(map(float, line.split("\t")[1:])))
        elif line.startswith("MD\t"):
            markdown.append(line[3:])
        elif line.startswith("HEADER\t"):
            headers.append(line[7:])
    return rows, markdown, headers


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True)
    parser.add_argument("--cases", type=int, default=25)
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    args = parser.parse_args()
    mismatches = total = 0
    with tempfile.TemporaryDirectory(prefix="llm-batched-bench-") as temp:
        binary = compile_reference(Path(temp))
        for seed in map(int, args.seeds.split(",")):
            cases = make_cases(seed, args.cases)
            expected, expected_markdown, expected_headers = reference_run(binary, cases)
            actual_rows, actual_markdown, actual_headers = lisp_run(args.runner, cases)
            actual = [tuple(float(row[field]) for field in FIELDS)
                      for row in actual_rows]
            failures = [] if expected_headers == actual_headers else [
                (-1, expected_headers, actual_headers)]
            if len(expected) != len(actual):
                raise SystemExit(f"seed={seed}: expected {len(expected)} rows, got {len(actual)}")
            for index, (want, got) in enumerate(zip(expected, actual)):
                if (any(abs(a - b) > 0.0000011 for a, b in zip(want, got)) or
                        expected_markdown[index] != actual_markdown[index]):
                    failures.append((index, want, got))
            total += len(expected)
            mismatches += len(failures)
            print(f"batched_bench_rows={len(expected)} seed={seed} mismatches={len(failures)}")
            for failure in failures[:3]:
                print(f"  row={failure[0]} expected={failure[1]} actual={failure[2]}")
    print(f"batched_bench_total={total} mismatches={mismatches}")
    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
