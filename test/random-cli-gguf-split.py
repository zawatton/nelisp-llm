#!/usr/bin/env python3
"""Compare gguf-split's parsed parameters and parse errors with b13726."""

import argparse
import json
import os
import random
import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = Path(os.environ["LLAMA_REF"])
SOURCE = REFERENCE / "tools/gguf-split/gguf-split.cpp"
SEEDS = (15485863, 32452843, 49979687, 67867967, 86028121,
         104395301, 122949829, 141650939, 160481183, 179424673)


def compile_reference(directory):
    source = directory / "split-params-probe.cpp"
    binary = directory / "split-params-probe"
    source.write_text(r'''#define main llama_split_original_main
#include "__SPLIT_SOURCE__"
#undef main
#include <iostream>
#include <string>

static void quote(const std::string & value) {
    std::cout << '"';
    for (unsigned char ch : value) {
        if (ch == '"' || ch == '\\') std::cout << '\\';
        if (ch == '\n') std::cout << "\\n";
        else if (ch == '\r') std::cout << "\\r";
        else if (ch == '\t') std::cout << "\\t";
        else if (ch < 0x20) std::cout << '?';
        else std::cout << static_cast<char>(ch);
    }
    std::cout << '"';
}
int main(int argc, char ** argv) {
    split_params params;
    try {
        split_params_parse_ex(argc, const_cast<const char **>(argv), params);
        std::cout << "[true,";
        quote(params.operation == OP_MERGE ? "merge" : "split");
        std::cout << ',';
        quote(params.mode == MODE_SIZE ? "size" : "tensor");
        std::cout << ',' << params.n_bytes_split << ',' << params.n_split_tensors << ',';
        quote(params.input);
        std::cout << ',';
        quote(params.output);
        std::cout << ',' << (params.no_tensor_first_split ? "true" : "false")
                  << ',' << (params.dry_run ? "true" : "false")
                  << ',' << (params.delete_splits ? "true" : "false") << "]\n";
    } catch (const std::invalid_argument & error) {
        std::cout << "[false,";
        quote(error.what());
        std::cout << "]\n";
    }
}
'''.replace("__SPLIT_SOURCE__", str(SOURCE)), encoding="utf-8")
    command = [
        "g++", "-std=c++17", "-O1", "-DCPPHTTPLIB_OPENSSL_SUPPORT",
        "-DGGML_BACKEND_SHARED", "-DGGML_SHARED", "-DGGML_USE_CPU",
        "-DLLAMA_SHARED", "-DLLAMA_SUBPROCESS",
        "-I" + str(REFERENCE / "common"),
        "-I" + str(REFERENCE / "include"),
        "-I" + str(REFERENCE / "ggml/include"), str(source),
        "-L" + str(REFERENCE / "build/bin"),
        "-Wl,-rpath," + str(REFERENCE / "build/bin"),
        "-lllama-common", "-lllama", "-lggml", "-lggml-base",
        "-o", str(binary),
    ]
    run = subprocess.run(command, text=True, capture_output=True)
    if run.returncode:
        raise SystemExit(run.stderr)
    return binary


def cases_for_seed(seed, count):
    rng = random.Random(seed)
    simple = ("--split", "--merge", "--dry-run", "--no-tensor-first-split",
              "--delete-splits")
    values = ("0", "-1", "1", "4", "128", "-3", "2tail", "bad", "  6",
              "10M", "2G", "0M", "-2G", "10m", "3MB")
    options = (
        lambda: [rng.choice(simple)],
        lambda: ["--split-max-tensors", rng.choice(values[:9])],
        lambda: ["--split-max-size", rng.choice(values[8:])],
        lambda: [rng.choice(("--split", "--merge")),
                 rng.choice(("--split", "--merge"))],
        lambda: ["--split-max-tensors", rng.choice(values[:9]),
                 "--split-max-size", rng.choice(values[8:])],
        lambda: ["--split-max-size", rng.choice(values[8:]),
                 "--split-max-tensors", rng.choice(values[:9])],
        lambda: [rng.choice(simple) for _ in range(rng.randint(1, 4))],
        lambda: ["--unknown-option"],
        lambda: ["--split-max-tensors"],
        lambda: ["--split-max-size"],
    )
    result = []
    for index in range(count):
        shape = index % len(options)
        argv = options[shape]()
        if shape not in (8, 9):
            if rng.randrange(8) != 0:
                argv.extend(("input.gguf", "output.gguf"))
            elif rng.randrange(2):
                argv.append("input.gguf")
        if shape == 7 and rng.randrange(2):
            argv.extend(("input.gguf", "output.gguf"))
        if rng.randrange(17) == 0:
            argv.extend(("--dry-run", "output.gguf"))
        result.append(argv)
    return result


def lisp_expression(cases):
    encoded = "(" + " ".join(
        "(" + " ".join(json.dumps(value, ensure_ascii=True) for value in argv) + ")"
        for argv in cases) + ")"
    return r'''(let* ((cases 'DATA)
       (rows nil))
  (dolist (argv cases)
    (let ((parsed (condition-case error-data
                      (cons :ok (nl-llm-args--parse-gguf-split argv))
                    (error (list :error (error-message-string error-data))))))
      (push
       (if (eq (car parsed) :error)
           (vector :json-false (cadr parsed))
         (let ((params (cdr parsed)))
           (vector t (plist-get params :operation) (plist-get params :mode)
                   (plist-get params :n_bytes_split)
                   (plist-get params :n_split_tensors)
                   (plist-get params :input) (plist-get params :output)
                   (if (plist-get params :no_tensor_first_split) t :json-false)
                   (if (plist-get params :dry_run) t :json-false)
                   (if (plist-get params :delete_splits) t :json-false))))
       rows)))
  (princ (json-encode (vconcat (nreverse rows)))))'''.replace("DATA", encoded)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True)
    parser.add_argument("--cases", type=int, default=1000)
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    args = parser.parse_args()
    total = mismatches = 0
    with tempfile.TemporaryDirectory(prefix="llm-split-params-") as temp:
        directory = Path(temp)
        binary = compile_reference(directory)
        for seed in map(int, args.seeds.split(",")):
            cases = cases_for_seed(seed, args.cases)
            expected = []
            for argv in cases:
                run = subprocess.run([str(binary), *argv], text=True,
                                     capture_output=True, cwd=directory)
                try:
                    expected.append(json.loads(run.stdout))
                except json.JSONDecodeError as error:
                    raise SystemExit(f"reference probe failed argv={argv!r} "
                                     f"status={run.returncode} stdout={run.stdout!r} "
                                     f"stderr={run.stderr!r} {error}")
            command = [args.runner, "-Q", "--batch", "-L", str(ROOT / "lisp"),
                       "--eval", "(require 'nl-llm-args)", "--eval",
                       lisp_expression(cases)]
            actual_run = subprocess.run(command, text=True, capture_output=True,
                                        errors="replace", cwd=directory)
            try:
                actual = json.loads(actual_run.stdout)
            except json.JSONDecodeError as error:
                raise SystemExit(f"Lisp probe failed rc={actual_run.returncode} "
                                 f"stdout={actual_run.stdout!r} stderr={actual_run.stderr!r} {error}")
            failures = []
            for index, (want, got) in enumerate(zip(expected, actual)):
                if want != got:
                    failures.append((index, cases[index], want, got))
            total += len(cases)
            mismatches += len(failures)
            print(f"gguf_split_cases={len(cases)} seed={seed} mismatches={len(failures)}")
            for failure in failures[:5]:
                print(f"  case={failure[0]} argv={failure[1]!r} "
                      f"expected={failure[2]!r} actual={failure[3]!r}")
    print(f"gguf_split_total={total} mismatches={mismatches}")
    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
