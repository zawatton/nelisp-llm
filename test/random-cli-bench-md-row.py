#!/usr/bin/env python3
"""Compare complete Markdown benchmark rows with functions extracted from b13726."""

import argparse
import importlib.machinery
import json
import random
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path("/tmp/llama-ref/tools/llama-bench/llama-bench.cpp")
SEEDS = (1, 17, 1729, 104729, 104743, 8675309, 3, 65537)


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


def reference_functions():
    source = SOURCE.read_text(encoding="utf-8")
    get_type = extract_function(source, "static field_type get_field_type(")
    width = extract_function(source, "static int get_field_width(")
    display = extract_function(source, "static std::string get_field_display_name(")
    markdown = source.index("struct markdown_printer")
    row = extract_function(source[markdown:], "void print_test(const test & t) override")
    row = row.replace(" override", "")
    return get_type, width, display, row


def compile_oracle(directory, functions):
    get_type, width, display, row = functions
    code = (
        "#include <algorithm>\n#include <cassert>\n#include <cstdio>\n"
        "#include <cstring>\n#include <map>\n#include <string>\n"
        "#include <vector>\n#include <iostream>\n"
        "struct test { enum field_type { STRING, BOOL, INT, FLOAT }; "
        "static std::string backend; std::string model_type; "
        "long long model_size, model_n_params; int n_prompt,n_gen,n_depth; "
        "double avg,dev; std::map<std::string,std::string> values; "
        "static std::string get_backend(){return backend;} "
        "std::map<std::string,std::string> get_map()const{return values;} "
        "double avg_ts()const{return avg;} double stdev_ts()const{return dev;} "
        + get_type + " }; std::string test::backend;\n"
        "struct markdown_printer { std::vector<std::string> fields; FILE *fout=stdout; "
        + width + display + row + " };\n"
        "std::string unhex(const std::string &h){if(h==\"x\")return \"\";std::string r;for(size_t i=0;i+1<h.size();i+=2){unsigned x;sscanf(h.substr(i,2).c_str(),\"%x\",&x);r.push_back((char)x);}return r;}\n"
        "int main(){int cases;std::cin>>cases;while(cases--){markdown_printer p;test t;"
        "int n;std::cin>>n;while(n--){std::string f,h;std::cin>>f>>h;p.fields.push_back(f);t.values[f]=unhex(h);}"
        "std::string h;long long size,params;int threads;"
        "std::cin>>h;t.model_type=unhex(h);std::cin>>size>>params;t.model_size=size;t.model_n_params=params;"
        "std::cin>>h;test::backend=unhex(h);std::cin>>threads;t.values[\"n_threads\"]=std::to_string(threads);"
        "std::cin>>t.n_prompt>>t.n_gen>>t.n_depth>>t.avg>>t.dev;"
        "std::cout<<\"|\";for(const auto&f:p.fields)fprintf(stdout,\" %*s |\",p.get_field_width(f),p.get_field_display_name(f).c_str());"
        "std::cout<<\"\\n|\";for(const auto&f:p.fields){int w=p.get_field_width(f);fprintf(stdout,\" %s%s |\",std::string(std::abs(w)-1,'-').c_str(),w>0?\":\":\"-\");}"
        "std::cout<<\"\\n\";p.print_test(t);}}\n")
    cpp, binary = directory / "md-row.cpp", directory / "md-row"
    cpp.write_text(code, encoding="utf-8")
    result = subprocess.run(["g++", "-std=c++17", "-O2", str(cpp), "-o", str(binary)],
                            capture_output=True, text=True, check=False)
    if result.returncode:
        raise RuntimeError(result.stderr[:1800])
    return binary


def cases_for_seed(seed, count, options_table):
    rng = random.Random(seed)
    cases = []
    for index in range(count):
        # Reuse several structural shapes: default, one override, mixed, and dense.
        count_options = (0, 1, 3, 7, len(options_table))[index % 5]
        selected = rng.sample(list(options_table), count_options)
        options, argv = {}, []
        for key, flag, choices, _kind in selected:
            values = [rng.choice(choices) for _ in range(rng.randint(1, min(3, len(choices))))]
            options[key] = values if len(values) > 1 else values[0]
            argv.extend((flag, ",".join(map(str, values))))
        cases.append((options, argv, seed, index))
    return cases


def reference_fields(argv, reference):
    command = [reference, "--output", "md", "--model",
               "/tmp/nelisp-cli-md-missing.gguf", "--repetitions", "1",
               "--n-prompt", "4", "--n-gen", "0", *argv]
    result = subprocess.run(command, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, check=False)
    header = next((line for line in result.stdout.splitlines()
                   if line.startswith("| model")), None)
    if header is None:
        raise RuntimeError("llama-bench did not print Markdown header: " +
                           result.stdout[-500:])
    aliases = {"ngl": "n_gpu_layers", "sm": "split_mode", "threads": "n_threads",
               "nkvo": "no_kv_offload", "fa": "flash_attn", "lm": "load_mode",
               "embd": "embeddings", "nopo": "no_op_offload", "noh": "no_host",
               "rpk": "repack", "dev": "devices", "ts": "tensor_split",
               "ot": "tensor_buft_overrides", "fitt": "fit_target", "fitc": "fit_min_ctx"}
    return [aliases.get(cell.strip(), cell.strip())
            for cell in header.strip("|").split("|")]


def to_lisp(value):
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, list):
        return "(" + " ".join(to_lisp(x) for x in value) + ")"
    return str(value)


def run_lisp(runner, cases, default_threads):
    forms = []
    for options, _argv, _seed, _index in cases:
        props = []
        row = {key: (value[0] if isinstance(value, list) else value)
               for key, value in options.items()}
        # These are the actual metadata and first parameter instance in a bench row.
        row.setdefault("n-threads", default_threads)
        row.update({"model-type": "qwen2 7B Q4_K", "model-size": 4677120000,
                    "model-n-params": 7615616512, "backend": "CPU",
                    "n-prompt": 4, "n-gen": 0, "n-depth": 0,
                    "avg-ts": 23.125, "stddev-ts": 1.375})
        for key, value in row.items():
            props.extend((":" + key.replace("_", "-"), to_lisp(value)))
        option_props = []
        for key, value in options.items():
            if key == "devices" and value == "auto":
                value = []
            if key == "tensor-split" and value == "0":
                value = []
            option_props.extend((":" + key, to_lisp(value)))
        option_props.extend((":default-n-threads", str(default_threads)))
        forms.append("(let ((row '(" + " ".join(props) + ")))"
                     "(princ \"ROW_START\\n\")(princ "
                     "(nl-llm-cli-bench-format (list row) 'md '(" +
                     " ".join(option_props) + ") \"CPU\"))"
                     "(princ \"ROW_END\\n\"))")
    source = ("(load-file " + json.dumps(str(ROOT / "lisp/nl-llm-cli.el")) + ")\n" +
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
    return re.findall(r"ROW_START\n(.*?)ROW_END\n", result.stdout, re.S)


def reference_rows(binary, cases, reference):
    payload = [str(len(cases))]
    for options, argv, _seed, _index in cases:
        fields = reference_fields(argv, reference)
        values = {key.replace("-", "_"): val[0] if isinstance(val, list) else val
                  for key, val in options.items()}
        values.update({"n_threads": values.get("n_threads", 5),
                       "n_gpu_layers": values.get("n_gpu_layers", -1),
                       "split_mode": values.get("split_mode", "layer"),
                       "no_kv_offload": values.get("no_kv_offload", 0),
                       "flash_attn": values.get("flash_attn", "auto"),
                       "load_mode": values.get("load_mode", "auto"),
                       "embeddings": values.get("embeddings", 0),
                       "no_op_offload": values.get("no_op_offload", 0),
                       "no_host": values.get("no_host", 0), "repack": values.get("repack", 1),
                       "devices": values.get("devices", ""), "tensor_split": values.get("tensor_split", ""),
                       "tensor_buft_overrides": "", "fit_target": values.get("fit_target", 0),
                       "fit_min_ctx": values.get("fit_min_ctx", 0)})
        encoded = []
        for field in fields:
            value = values.get(field, "")
            encoded.extend((field, str(value).encode("utf-8").hex() or "x"))
        payload.extend((str(len(fields)), *encoded,
                        "7177656e322037422051345f4b", "4677120000", "7615616512",
                        "435055", str(values["n_threads"]), "4", "0", "0", "23.125", "1.375"))
    result = subprocess.run([str(binary)], input=" ".join(payload), text=True,
                            stdout=subprocess.PIPE, check=True)
    return re.findall(r"(\|.*?\n\|.*?\n\|.*?\n)", result.stdout, re.S)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True)
    parser.add_argument("--reference", default="/tmp/llama-ref/build/bin/llama-bench")
    parser.add_argument("--cases", type=int, default=12)
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    args = parser.parse_args()
    generator = importlib.machinery.SourceFileLoader(
        "bench_md_generator", str(ROOT / "test/random-cli-bench-md.py")).load_module()
    functions = reference_functions()
    total = mismatches = 0
    with tempfile.TemporaryDirectory(prefix="llm-bench-md-row-") as temp:
        oracle = compile_oracle(Path(temp), functions)
        for seed in map(int, args.seeds.split(",")):
            cases = cases_for_seed(seed, args.cases, generator.OPTIONS)
            expected = reference_rows(oracle, cases, args.reference)
            actual = run_lisp(args.runner, cases, generator.reference_default_threads())
            if len(expected) != len(actual):
                raise SystemExit(f"seed={seed}: expected {len(expected)} rows, got {len(actual)}")
            failures = [(i, want, got) for i, (want, got) in enumerate(zip(expected, actual))
                        if want != got]
            total += len(cases)
            mismatches += len(failures)
            print(f"bench_md_full_rows={len(cases)} seed={seed} mismatches={len(failures)}")
            for index, want, got in failures[:2]:
                print(f"  row={index} expected={want!r} actual={got!r}")
    print(f"bench_md_full_total={total} mismatches={mismatches}")
    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
