#!/usr/bin/env python3
"""Compare common option parameter values with b13726's common parser."""

import argparse
import importlib.util
import json
import os
import random
import re
import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
GENERATOR = ROOT / "test/generate-cli-options.py"
SEEDS = (552743, 655817, 823123, 991073, 1234567,
         2345671, 3456787, 4567891, 5678903, 6789019)


def load_generator():
    spec = importlib.util.spec_from_file_location("cli_option_generator", GENERATOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def source_parameter_rows(generator, example):
    """Return source-order arg.cpp rows and their concrete common_params paths."""
    source = generator.COMMON_ARG_SOURCE.read_text(encoding="utf-8")
    result = []
    for found in re.finditer(r"add_opt\s*\(\s*common_arg\s*\(", source):
        opening = found.end() - 1
        closing = generator.cpp_matching_delimiter(source, opening)
        block = generator.cpp_without_comments(source[opening + 1:closing])
        arguments = generator.cpp_split_top_level(block)
        names = generator.cpp_string_literals(arguments[0]) if arguments else []
        if not names or not re.search(r"\[\]\s*\(\s*common_params\s*&\s*params\b", block):
            continue
        paths = list(dict.fromkeys(re.findall(
            r"\bparams\.([A-Za-z_][A-Za-z_0-9]*(?:\.[A-Za-z_][A-Za-z_0-9]*)*)\s*=",
            block)))
        for pattern in (
                r"\bparams\.([A-Za-z_][A-Za-z_0-9]*(?:\.[A-Za-z_][A-Za-z_0-9]*)*)\.(?:emplace_back|push_back|clear|insert)\s*\(",
                r"parse_tensor_buffer_overrides\s*\(\s*value\s*,\s*params\.([A-Za-z_][A-Za-z_0-9]*(?:\.[A-Za-z_][A-Za-z_0-9]*)*)",
                r"string_parse_kv_override\s*\(\s*item\.c_str\(\)\s*,\s*params\.([A-Za-z_][A-Za-z_0-9]*(?:\.[A-Za-z_][A-Za-z_0-9]*)*)"):
            for path in re.findall(pattern, block):
                if path not in paths:
                    paths.append(path)
        for path in re.findall(r"\bparams\.([A-Za-z_][A-Za-z_0-9]*)\s*\[[^]]+\]\s*=", block):
            if path not in paths:
                paths.append(path)
        signature = re.search(
            r"\[\]\s*\(\s*common_params\s*&\s*params\s*(?:,\s*([^)]*))?\)",
            block)
        kind = (signature.group(1) or "void").strip() if signature else "unknown"
        block_end = source.find("));", closing)
        option_block = source[found.start():block_end + 3 if block_end >= 0 else closing + 1]
        example_match = re.search(r"\.set_examples\s*\(\s*(\{[^}]*\}|[A-Za-z_][A-Za-z_0-9]*)",
                                  option_block)
        examples = (set(re.findall(r"LLAMA_EXAMPLE_[A-Z0-9_]+", example_match.group(1)))
                    if example_match else {"LLAMA_EXAMPLE_COMMON"})
        if not examples.intersection({"LLAMA_EXAMPLE_COMMON", example}):
            continue
        result.append({"names": names, "paths": paths, "kind": kind})
    return result


def cxx_probe_source(paths, example):
    """Make a read-only parser probe with JSON output for source-owned fields."""
    emitters = []
    for flat, path in paths.items():
        emitters.append(
            f'    emit(first, "{flat}", params.{path}); first = false;')
    return (r'''#include "arg.h"
#include "common.h"
#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

static std::string quote(const std::string & value) {
    std::ostringstream out;
    out << '"';
    for (unsigned char ch : value) {
        if (ch == '"' || ch == '\\') out << '\\' << ch;
        else if (ch < 0x20) out << "\\u00" << std::hex << std::setw(2)
                                << std::setfill('0') << (unsigned) ch << std::dec;
        else out << ch;
    }
    out << '"';
    return out.str();
}
template<class T> struct is_vector : std::false_type {};
template<class T, class A> struct is_vector<std::vector<T, A>> : std::true_type {};
template<class T> struct is_map : std::false_type {};
template<class K, class V, class C, class A>
struct is_map<std::map<K, V, C, A>> : std::true_type {};
template<class T> std::string value_json(const T & value) {
    if constexpr (std::is_same_v<T, std::string>) return quote(value);
    else if constexpr (std::is_same_v<T, bool>) return value ? "true" : "false";
    else if constexpr (std::is_enum_v<T>) return std::to_string((long long) value);
    else if constexpr (std::is_unsigned_v<T>) return std::to_string((unsigned long long) value);
    else if constexpr (std::is_integral_v<T>) return std::to_string((long long) value);
    else if constexpr (std::is_floating_point_v<T>) {
        if (!std::isfinite(value)) return "null";
        std::ostringstream out;
        out << std::setprecision(17) << value;
        return out.str();
    } else if constexpr (is_map<T>::value) {
        std::string out = "{";
        bool first = true;
        for (const auto & item : value) {
            if (!first) out += ",";
            first = false;
            out += quote(item.first) + ":" + value_json(item.second);
        }
        return out + "}";
    } else if constexpr (is_vector<T>::value) {
        std::string out = "[";
        bool first = true;
        for (const auto & item : value) {
            if (!first) out += ",";
            first = false;
            out += value_json(item);
        }
        return out + "]";
    } else return "null";
}
template<class T> void emit(bool first, const char * key, const T & value) {
    if (!first) std::cout << ',';
    std::cout << quote(key) << ':' << value_json(value);
}
int main(int argc, char ** argv) {
    common_params params;
    bool ok = common_params_parse(argc, argv, params, EXAMPLE_ENUM);
    std::cout << "{\"accepted\":" << (ok ? "true" : "false") << ",\"values\":{";
    bool first = true;
''' + "\n".join(emitters) + r'''
    std::cout << "}}\n";
}
''').replace("EXAMPLE_ENUM", example)


def make_cases(rows, seed, count):
    rng = random.Random(seed)
    eligible = [row for row in rows
                if (row["kind"] == "void" or row["kind"].startswith("int ")
                    or row["kind"].startswith("bool ")
                    or "std::string" in row["kind"])
                # common_params_parse resolves this through Docker Hub; a
                # random value makes the oracle depend on network state.
                and "--docker-repo" not in row["names"]
                and not any(name in ("--help", "--usage", "--completion-bash")
                            for name in row["names"])]

    def one(row, alias=False):
        name = row["names"][-1 if alias else 0]
        kind = row["kind"]
        if row.get("value_transform") == "csv-nonempty-list":
            return [name, rng.choice(("", ",", "alpha,,beta", ",alpha,", "alpha"))]
        if "--chat-template-kwargs" in row["names"]:
            return [name, rng.choice((
                "{}", '{"x":1}', '{"a":true,"b":null,"c":false}',
                '{"nested":{"z":1,"a":[true,false,null,"é"]}}',
                '["x",1,true,null]', '[]', 'false', 'null', '"é"', '17',
                "", "not-json", '{"x":', '{"preserve_reasoning":false}',
                '{"preserve_reasoning":"no","enable_thinking":true}'))]
        if "--reasoning-effort" in row["names"]:
            return [name, rng.choice(("default", "minimal", "low", "medium",
                                      "high", "xhigh", "max", "", "1 ",
                                      "é", "unknown"))]
        if kind == "void" or kind.startswith("bool "):
            return [name]
        if kind.startswith("int "):
            return [name, rng.choice(("0", "1", "2", "4", "-1", "17",
                                      "2tail", "-1tail", "+3", "4294967296",
                                      "18446744073709551616", ""))]
        if kind.count("std::string") > 1:
            return [name, "probe", "1"]
        hint = row.get("value_hint") or ""
        enum_values = re.findall(r"[A-Za-z][A-Za-z0-9_-]*", hint)
        if hint.startswith("{") and enum_values:
            value = rng.choice(enum_values)
        elif "=" in hint and "," in hint:
            value = "probe=CPU"
        elif "SCALE" in hint.upper():
            value = "probe:1"
        elif any("file" in alias for alias in row["names"]):
            value = "nl-llm-probe-missing"
        else:
            value = rng.choice(("probe", "1", "", "none", "0", "2tail",
                                "-1tail", "+2", "4294967296", "18446744073709551616",
                                " 1", "1 "))
        return [name, value]

    cases = []
    for row in eligible:
        cases.append((one(row), row["paths"]))
        if row.get("value_transform") == "csv-nonempty-list":
            name = row["names"][0]
            cases.append(([name, "", name, "-1tail"], row["paths"]))
        if len(cases) >= count:
            break
        if (row["kind"] == "void" or row["kind"].startswith("bool ")) and len(row["names"]) > 1:
            cases.append((one(row, alias=True), row["paths"]))
        elif row["kind"].startswith("int "):
            cases.append((one(row), row["paths"]))
        elif "std::string" in row["kind"]:
            cases.append((one(row), row["paths"]))
        if len(cases) >= count:
            break
    while len(cases) < count:
        shape = rng.randrange(5)
        row = rng.choice(eligible)
        if shape == 0:
            argv, paths = one(row, alias=True), row["paths"]
        elif shape == 1:
            selected = rng.sample(eligible, min(rng.randint(2, 4), len(eligible)))
            argv = [token for item in selected for token in one(item)]
            paths = [path for item in selected for path in item["paths"]]
        elif shape == 2 and row["kind"] != "void":
            argv, paths = one(row) + one(row), row["paths"]
        elif shape == 3:
            argv, paths = one(row) + ["cli-probe-positional"], row["paths"]
        elif shape == 4:
            name = next((name for name in row["names"] if name.startswith("--")),
                        row["names"][0])
            argv, paths = [name + "=probe"], row["paths"]
        else:
            argv, paths = one(row), row["paths"]
        cases.append((argv, list(dict.fromkeys(paths))))
    return cases


def lisp_expression(cases, program, lisp_directories):
    def elisp_list(values):
        return "(" + " ".join(json.dumps(value, ensure_ascii=True)
                              for value in values) + ")"
    encoded = "(" + " ".join(
        "(" + elisp_list(argv) + " " +
        elisp_list([path.replace(".", "_") for path in paths]) + " " +
        json.dumps(str(lisp_directory)) + ")"
        for (argv, paths), lisp_directory in zip(cases, lisp_directories)) + ")"
    return r'''(let ((cases 'CASE-DATA) (rows nil))
  (dolist (case cases)
    (let* ((default-directory (nth 2 case))
           (arguments (append '("-m" "probe.gguf") (car case)))
           (parsed (condition-case nil
                       (let ((standard-output (get-buffer-create " *cli-params-log*")))
                         (nl-llm-args-parse arguments PROGRAM-NAME))
                     (error nil)))
           (fields (mapcar
                    (lambda (name)
                      (let ((key (intern (concat ":" name))))
                        (cons name
                              (if (and parsed (plist-member parsed key))
                                  (let ((value (plist-get parsed key)))
                                    (if (null value) :json-false
                                      (if (and (floatp value)
                                               (or (not (= value value))
                                                   (> (abs value) 3.0e38)))
                                          nil
                                        (if (equal name "default_template_kwargs")
                                            (let ((object (make-hash-table :test 'equal)))
                                              (dolist (pair value)
                                                (puthash (car pair) (cdr pair) object))
                                              object)
                                          value))))
                                nil))))
                    (cadr case))))
      (push (vector (if parsed t :json-false) fields) rows)))
      (princ (json-encode (vconcat (nreverse rows)))))'''.replace("CASE-DATA", encoded).replace(
          "PROGRAM-NAME", json.dumps(program))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True)
    parser.add_argument("--cases", type=int, default=400)
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    parser.add_argument("--program", choices=("llama-cli", "llama-completion",
                                               "llama-perplexity", "llama-imatrix",
                                               "llama-server"),
                        default="llama-cli")
    args = parser.parse_args()
    generator = load_generator()
    example = {
        "llama-cli": "LLAMA_EXAMPLE_CLI",
        "llama-completion": "LLAMA_EXAMPLE_COMPLETION",
        "llama-perplexity": "LLAMA_EXAMPLE_PERPLEXITY",
        "llama-imatrix": "LLAMA_EXAMPLE_IMATRIX",
        "llama-server": "LLAMA_EXAMPLE_SERVER",
    }[args.program]
    rows = source_parameter_rows(generator, example)
    paths = {}
    for row in rows:
        for path in row["paths"]:
            paths.setdefault(path.replace(".", "_"), path)
    total = failures = 0
    with tempfile.TemporaryDirectory(prefix="llm-cli-params-") as temporary:
        directory = Path(temporary)
        source = directory / "probe.cpp"
        binary = directory / "probe"
        source.write_text(cxx_probe_source(paths, example), encoding="utf-8")
        compile_command = [
            "g++", "-std=c++17", "-O1", "-DCPPHTTPLIB_OPENSSL_SUPPORT",
            "-DGGML_BACKEND_SHARED", "-DGGML_SHARED", "-DGGML_USE_CPU",
            "-DLLAMA_SHARED", "-DLLAMA_SUBPROCESS",
            "-I" + str(generator.COMMON_ARG_SOURCE.parents[0]),
            "-I" + str(Path(os.environ["LLAMA_REF"]) / "include"),
            "-I" + str(Path(os.environ["LLAMA_REF"]) / "ggml/include"),
            str(source), "-L" + str(Path(os.environ["LLAMA_REF"]) / "build/bin"),
            "-Wl,-rpath," + str(Path(os.environ["LLAMA_REF"]) / "build/bin"),
            "-lllama-common", "-lllama", "-o", str(binary)]
        compiled = subprocess.run(compile_command, text=True, capture_output=True)
        if compiled.returncode:
            raise SystemExit(compiled.stderr)
        for seed in map(int, args.seeds.split(",")):
            cases = make_cases(rows, seed, args.cases)
            expected = []
            lisp_directories = []
            for index, (argv, fields) in enumerate(cases):
                reference_cwd = directory / f"reference-{seed}-{index}"
                lisp_cwd = directory / f"lisp-{seed}-{index}"
                reference_cwd.mkdir()
                lisp_cwd.mkdir()
                lisp_directories.append(lisp_cwd)
                run = subprocess.run([str(binary), "-m", "probe.gguf", *argv],
                                     cwd=reference_cwd, text=True, errors="replace",
                                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                try:
                    expected.append(json.loads(run.stdout))
                except json.JSONDecodeError:
                    expected.append({"accepted": False, "values": {}})
            lisp_cases = [(argv, fields) for argv, fields in cases]
            expression = lisp_expression(lisp_cases, args.program, lisp_directories)
            lisp_environment = os.environ.copy()
            lisp_environment = {key: value for key, value in lisp_environment.items()
                                if not key.startswith("LLAMA_ARG_")}
            lisp_environment["XDG_CONFIG_HOME"] = str(directory / "config")
            command = [args.runner, "-Q", "--batch", "-L", str(ROOT / "lisp"),
                       "--eval", "(setq load-prefer-newer t)",
                       "--eval", "(require 'nl-llm-args)", "--eval", expression]
            actual_run = subprocess.run(command, env=lisp_environment, text=True,
                                        errors="replace",
                                        capture_output=True, cwd=directory)
            try:
                actual = json.loads(actual_run.stdout)
            except json.JSONDecodeError as error:
                raise SystemExit("Lisp parameter probe failed: " +
                                 actual_run.stdout[:400] + " ...tail... " +
                                 actual_run.stdout[-500:] + " stderr=" +
                                 actual_run.stderr[-500:] + " " + str(error))
            # common_params_parse_ex adds this default map entry after the
            # common_params_parse probe used above, unless the handler set it.
            for reference, (_, fields) in zip(expected, cases):
                if (reference.get("accepted") and
                        "default_template_kwargs" in {path.replace(".", "_") for path in fields}):
                    reference["values"].setdefault("default_template_kwargs", {}).setdefault(
                        "preserve_reasoning", "true")
            mismatches = []
            for index, (reference, lisp) in enumerate(zip(expected, actual)):
                if bool(reference.get("accepted")) != bool(lisp[0]):
                    # The C++ oracle calls common_params_parse, while the Lisp
                    # CLI parser also applies common_params_parse_ex checks.
                    # Chat-template support is one of those latter checks;
                    # compare the handler value below, but leave acceptance
                    # to the executable-based option/error differential.
                    if "chat_template" in {
                            path.replace(".", "_") for path in cases[index][1]}:
                        continue
                    mismatches.append((index, cases[index][0], "acceptance",
                                       reference.get("accepted"), lisp[0]))
                    continue
                if not reference.get("accepted"):
                    continue
                compared_fields = {path.replace(".", "_")
                                   for path in cases[index][1]}
                for key, value in reference.get("values", {}).items():
                    if key not in compared_fields or value is None:
                        continue
                    # The C++ serializer intentionally marks opaque vector
                    # elements null.  They are not a value comparison.
                    if isinstance(value, list) and all(item is None for item in value):
                        continue
                    lisp_value = dict(lisp[1] or []).get(key)
                    if value != lisp_value:
                        mismatches.append((index, cases[index][0], key, value, lisp_value))
                        break
            total += len(cases)
            failures += len(mismatches)
            print(f"parameter_cases={len(cases)} seed={seed} mismatches={len(mismatches)}")
            for mismatch in mismatches[:30]:
                rendered = repr(mismatch)
                print("  " + (rendered[:240] + " ..." if len(rendered) > 240 else rendered))
    print(f"parameter_total={total} mismatches={failures}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
