#!/usr/bin/env python3
"""Compare llama-bench string-vector parameters with its source parser."""

import argparse
import importlib.util
import json
import os
import random
import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
GENERATOR = ROOT / "test/generate-cli-options.py"
SEEDS = (1047291, 1047591, 1047611, 1047731, 1047791,
         739391, 999983, 31415927, 42424243, 20260713)


def load_generator():
    spec = importlib.util.spec_from_file_location("cli_option_generator", GENERATOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def source_rows(generator):
    """Return deduplicated local string-vector options derived from llama-bench."""
    options = generator.reference_llama_bench_options(
        generator.reference_device_names(generator.DEFAULT_REF),
        generator.reference_tensor_buffer_types(generator.DEFAULT_REF))
    rows = {}
    for option in options.values():
        transform = option.get("value_transform")
        if ((transform == "bench-string-list"
             and option["parameter"] in ("model", "hf_file"))
                or option["parameter"] in ("reps", "prio", "delay", "numa",
                                           "hf_token", "offline", "verbose",
                                           "progress", "no_warmup", "tensor_split",
                                           "devices", "tensor_buft_overrides")
                or transform in ("bench-int-range", "bench-int-range-negative",
                                 "bench-enum-csv", "bench-kv-type-csv",
                                 "bench-pg-pair", "bench-bool-list",
                                 "bench-unsigned-csv", "bench-output-format",
                                 "bench-truthy-auto-csv")
                or option["parameter"] == "cpu_mask"):
            rows[option["parameter"]] = option
    return list(rows.values())


def make_cases(rows, seed, count):
    rng = random.Random(seed)
    cases = []
    def value_for(row):
        transform = row.get("value_transform")
        if row["parameter"] == "reps":
            values = ("0", "1", "5", "17", "-1", "2tail")
        elif row["parameter"] == "prio":
            values = ("-1", "0", "1", "2", "3", "2tail")
        elif row["parameter"] == "delay":
            values = ("0", "1", "5", "-1", "2tail")
        elif row["parameter"] == "numa":
            values = tuple(row.get("allowed_values", ()))
        elif row["parameter"] == "hf_token":
            values = ("", "token", "token with spaces", "caf\u00e9")
        elif row["parameter"] == "tensor_split":
            values = ("0", "1", "0.5", "1.5", "1,2", "0.25/0.75",
                      "1;2,3", "0.5/-1,2.25")
        elif row["parameter"] == "devices":
            devices = [item for item in row.get("allowed_values", ())
                       if item not in ("auto", "none")]
            values = ("auto", "none", "auto,none", "none,auto",
                      *(devices + [f"{item}/{item}" for item in devices]))
        elif row["parameter"] == "tensor_buft_overrides":
            types = row.get("allowed_values", ())
            values = ("", ",", *(f"tensor={kind}" for kind in types),
                      *(f"tensor={kind};other={kind},layer.*={kind}" for kind in types))
        elif transform == "bench-int-range-negative":
            values = ("-1", "-2-2+1", "-2-4*2", "-3,0-2")
        elif transform == "bench-int-range":
            values = ("0", "1", "2,4", "1-3", "1-6+2", "1-3*2", "5-3")
        elif transform in ("bench-enum-csv", "bench-kv-type-csv"):
            allowed = row.get("allowed_values", [])
            values = tuple(allowed) + tuple(
                f"{left},{right}" for left, right in zip(allowed, allowed[1:]))
        elif transform == "bench-pg-pair":
            values = ("0,0", "1,2", "3,5", "10,20")
        elif transform == "bench-bool-list":
            values = ("0", "1", "0,1", "1,0", "1,1,0")
        elif transform == "bench-unsigned-csv":
            values = ("0", "1", "4096", "10,20", "128,512")
        elif transform == "bench-output-format":
            values = tuple(row.get("allowed_values", ()))
        elif transform == "bench-truthy-auto-csv":
            values = ("on", "off", "auto", "enabled", "disabled", "true", "false",
                      "1", "0", "-1", "on,auto", "off,on")
        else:
            values = ("single", "a,b", "", "a,,b", ",a,b,", "has space", "caf\u00e9")
        return rng.choice(values)
    def one_option(row, name=None):
        option = name or rng.choice(row["names"])
        return [option, value_for(row)] if row["takes_value"] else [option]

    for index in range(count):
        shape = index % 6
        row = rows[index % len(rows)] if shape == 0 else rng.choice(rows)
        name = rng.choice(row["names"])
        if shape == 0:
            argv = one_option(row, name)
        elif shape == 1:
            argv = (one_option(row, name) +
                    one_option(row, rng.choice(row["names"])))
        elif shape == 2:
            selected = rng.sample(rows, min(len(rows), 2))
            argv = [token for item in selected for token in one_option(item)]
        elif shape == 3:
            argv = (one_option(row, name) + one_option(row) + one_option(row))
        elif shape == 4:
            argv = one_option(row, name)
        else:
            argv = one_option(row)
        cases.append(argv)
    return cases


def compile_reference(directory, generator):
    source = directory / "bench-params-probe.cpp"
    binary = directory / "bench-params-probe"
    source.write_text(r'''#define main llama_bench_original_main
#include "__LLAMA_BENCH_SOURCE__"
#undef main
#include <iostream>
#include <iomanip>
#include <limits>
#include <string>

static std::string quote(const std::string & value) {
    std::string out = "\"";
    for (unsigned char ch : value) {
        if (ch == '"' || ch == '\\') out += '\\';
        if (ch < 0x20) return "\"\"";
        out += static_cast<char>(ch);
    }
    return out + "\"";
}
static void emit(const std::vector<std::string> & values) {
    std::cout << '[';
    bool first = true;
    for (size_t i = 0; i < values.size(); ++i) {
        if (!first) std::cout << ',';
        first = false;
        std::cout << quote(values[i]);
    }
    std::cout << ']';
}
static void emit(const std::vector<int> & values) {
    std::cout << '[';
    bool first = true;
    for (int value : values) {
        if (!first) std::cout << ',';
        first = false;
        std::cout << value;
    }
    std::cout << ']';
}
static void emit(const std::vector<size_t> & values) {
    std::cout << '[';
    for (size_t i = 0; i < values.size(); ++i) {
        if (i) std::cout << ',';
        std::cout << values[i];
    }
    std::cout << ']';
}
static void emit(const std::vector<bool> & values) {
    std::cout << '[';
    for (size_t i = 0; i < values.size(); ++i) {
        if (i) std::cout << ',';
        std::cout << std::quoted(values[i] ? "true" : "false");
    }
    std::cout << ']';
}
int main(int argc, char ** argv) {
    const cmd_params params = parse_cmd_params(argc, argv);
    std::cout << "{\"model\":";
    emit(params.model);
    std::cout << ",\"hf_repo\":";
    emit(params.hf_repo);
    std::cout << ",\"hf_file\":";
    emit(params.hf_file);
    std::cout << ",\"reps\":" << params.reps
              << ",\"n_prompt\":"; emit(params.n_prompt);
    std::cout << ",\"n_gen\":"; emit(params.n_gen);
    std::cout << ",\"n_depth\":"; emit(params.n_depth);
    std::cout << ",\"n_batch\":"; emit(params.n_batch);
    std::cout << ",\"n_ubatch\":"; emit(params.n_ubatch);
    std::cout << ",\"n_threads\":"; emit(params.n_threads);
    std::cout << ",\"poll\":"; emit(params.poll);
    std::cout << ",\"n_gpu_layers\":"; emit(params.n_gpu_layers);
    std::cout << ",\"n_cpu_moe\":"; emit(params.n_cpu_moe);
    std::cout << ",\"main_gpu\":"; emit(params.main_gpu);
    std::cout << ",\"hf_token\":" << std::quoted(params.hf_token);
    std::cout << ",\"offline\":" << (params.offline ? "true" : "false");
    std::cout << ",\"verbose\":" << (params.verbose ? "true" : "false");
    std::cout << ",\"progress\":" << (params.progress ? "true" : "false");
    std::cout << ",\"no_warmup\":" << (params.no_warmup ? "true" : "false");
    std::cout << ",\"tensor_split\":[";
    for (size_t i = 0; i < params.tensor_split.size(); ++i) {
        if (i) std::cout << ',';
        std::cout << '[';
        for (size_t j = 0; j < params.tensor_split[i].size(); ++j) {
            if (j) std::cout << ',';
            std::cout << std::setprecision(std::numeric_limits<float>::max_digits10)
                      << params.tensor_split[i][j];
        }
        std::cout << ']';
    }
    std::cout << ']';
    std::cout << ",\"devices\":[";
    for (size_t i = 0; i < params.devices.size(); ++i) {
        if (i) std::cout << ',';
        const auto & devices = params.devices[i];
        if (devices.empty()) {
            std::cout << "\"auto\"";
        } else if (devices.size() == 1 && devices[0] == nullptr) {
            std::cout << "\"none\"";
        } else {
            std::cout << '[';
            for (size_t j = 0; j < devices.size(); ++j) {
                if (j) std::cout << ',';
                std::cout << quote(ggml_backend_dev_name(devices[j]));
            }
            std::cout << ']';
        }
    }
    std::cout << ']';
    std::cout << ",\"tensor_buft_overrides\":[";
    for (size_t i = 0; i < params.tensor_buft_overrides.size(); ++i) {
        if (i) std::cout << ',';
        std::cout << '[';
        bool first_override = true;
        for (const auto & override : params.tensor_buft_overrides[i]) {
            if (!override.pattern) break;
            if (!first_override) std::cout << ',';
            first_override = false;
            std::cout << '[' << quote(override.pattern) << ','
                      << quote(ggml_backend_buft_name(override.buft)) << ']';
        }
        std::cout << ']';
    }
    std::cout << ']';
    std::cout << ",\"n_pg\":[";
    for (size_t i = 0; i < params.n_pg.size(); ++i) {
        if (i) std::cout << ',';
        std::cout << '[' << params.n_pg[i].first << ',' << params.n_pg[i].second << ']';
    }
    std::cout << "],\"cpu_mask\":"; emit(params.cpu_mask);
    std::cout << ",\"cpu_strict\":"; emit(params.cpu_strict);
    std::cout << ",\"no_kv_offload\":"; emit(params.no_kv_offload);
    std::cout << ",\"embeddings\":"; emit(params.embeddings);
    std::cout << ",\"no_op_offload\":"; emit(params.no_op_offload);
    std::cout << ",\"no_host\":"; emit(params.no_host);
    std::cout << ",\"repack\":"; emit(params.repack);
    std::cout << ",\"prio\":" << static_cast<int>(params.prio);
    std::cout << ",\"delay\":" << params.delay;
    const char * numa_name = "disabled";
    if (params.numa == GGML_NUMA_STRATEGY_DISTRIBUTE) numa_name = "distribute";
    else if (params.numa == GGML_NUMA_STRATEGY_ISOLATE) numa_name = "isolate";
    else if (params.numa == GGML_NUMA_STRATEGY_NUMACTL) numa_name = "numactl";
    std::cout << ",\"numa\":" << std::quoted(numa_name);
    std::cout << ",\"output_format\":"
              << std::quoted(output_format_str(params.output_format));
    std::cout << ",\"output_format_stderr\":"
              << std::quoted(output_format_str(params.output_format_stderr));
    std::cout << ",\"fit_params_target\":"; emit(params.fit_params_target);
    std::cout << ",\"fit_params_min_ctx\":[";
    for (size_t i = 0; i < params.fit_params_min_ctx.size(); ++i) {
        if (i) std::cout << ',';
        std::cout << params.fit_params_min_ctx[i];
    }
    std::cout << ']';
    std::cout << ",\"type_k\":[";
    for (size_t i = 0; i < params.type_k.size(); ++i) {
        if (i) std::cout << ',';
        std::cout << std::quoted(ggml_type_name(params.type_k[i]));
    }
    std::cout << "],\"type_v\":[";
    for (size_t i = 0; i < params.type_v.size(); ++i) {
        if (i) std::cout << ',';
        std::cout << std::quoted(ggml_type_name(params.type_v[i]));
    }
    std::cout << "],\"split_mode\":[";
    for (size_t i = 0; i < params.split_mode.size(); ++i) {
        if (i) std::cout << ',';
        std::cout << std::quoted(split_mode_str(params.split_mode[i]));
    }
    std::cout << "],\"load_mode\":[";
    for (size_t i = 0; i < params.load_mode.size(); ++i) {
        if (i) std::cout << ',';
        std::cout << std::quoted(llama_load_mode_name(params.load_mode[i]));
    }
    std::cout << "],\"flash_attn\":[";
    for (size_t i = 0; i < params.flash_attn.size(); ++i) {
        if (i) std::cout << ',';
        std::cout << std::quoted(llama_flash_attn_type_name(params.flash_attn[i]));
    }
    std::cout << "],\"lazy_mode\":[";
    for (size_t i = 0; i < params.lazy_mode.size(); ++i) {
        if (i) std::cout << ',';
        std::cout << std::quoted(lazy_mode_str(params.lazy_mode[i]));
    }
    std::cout << "]}\n";
}
'''.replace("__LLAMA_BENCH_SOURCE__", str(
        generator.DEFAULT_REF.parents[2] / "tools/llama-bench/llama-bench.cpp")),
        encoding="utf-8")
    reference = Path(os.environ["LLAMA_REF"])
    command = ["g++", "-std=c++17", "-O1", "-DCPPHTTPLIB_OPENSSL_SUPPORT",
               "-DGGML_BACKEND_SHARED", "-DGGML_SHARED", "-DGGML_USE_CPU",
               "-DLLAMA_SHARED", "-DLLAMA_SUBPROCESS",
               "-I" + str(reference / "common"),
               "-I" + str(reference / "include"),
               "-I" + str(reference / "ggml/include"), str(source),
               "-L" + str(reference / "build/bin"),
               "-Wl,-rpath," + str(reference / "build/bin"),
               "-lllama-common", "-lllama", "-lggml", "-lggml-base",
               "-o", str(binary)]
    compiled = subprocess.run(command, text=True, capture_output=True)
    if compiled.returncode:
        raise SystemExit(compiled.stderr)
    return binary


def lisp_expression(cases):
    def elisp_list(values):
        return "(" + " ".join(json.dumps(value, ensure_ascii=True) for value in values) + ")"
    encoded = "(" + " ".join(elisp_list(argv) for argv in cases) + ")"
    return r'''(let ((cases 'CASE-DATA) (rows nil))
  (dolist (argv cases)
    (let ((parsed (condition-case nil
                      (let ((standard-output
                             (get-buffer-create " *bench-params-log*")))
                        (nl-llm-args-parse argv "llama-bench"))
                    (error nil))))
      (push (if parsed
                (list (or (plist-get parsed :model) [])
                      (or (plist-get parsed :hf_repo) [])
                      (or (plist-get parsed :hf_file) [])
                      (or (plist-get parsed :reps) :json-false)
                      (or (plist-get parsed :hf_token) "")
                      (if (plist-get parsed :offline) t :json-false)
                      (if (plist-get parsed :verbose) t :json-false)
                      (if (plist-get parsed :progress) t :json-false)
                      (if (plist-get parsed :no_warmup) t :json-false)
                      (or (plist-get parsed :tensor_split) [])
                      (or (plist-get parsed :devices) [])
                      (or (plist-get parsed :tensor_buft_overrides) [])
                      (or (plist-get parsed :n_prompt) [])
                      (or (plist-get parsed :n_gen) [])
                      (or (plist-get parsed :n_depth) [])
                      (or (plist-get parsed :n_batch) [])
                      (or (plist-get parsed :n_ubatch) [])
                      (or (plist-get parsed :n_threads) [])
                      (or (plist-get parsed :poll) [])
                      (or (plist-get parsed :n_gpu_layers) [])
                      (or (plist-get parsed :n_cpu_moe) [])
                      (or (plist-get parsed :main_gpu) [])
                      (or (plist-get parsed :n_pg) [])
                      (or (plist-get parsed :cpu_mask) [])
                      (or (plist-get parsed :cpu_strict) [])
                      (or (plist-get parsed :no_kv_offload) [])
                      (or (plist-get parsed :embeddings) [])
                      (or (plist-get parsed :no_op_offload) [])
                      (or (plist-get parsed :no_host) [])
                      (or (plist-get parsed :repack) [])
                      (or (plist-get parsed :fit_params_target) [])
                      (or (plist-get parsed :fit_params_min_ctx) [])
                      (or (plist-get parsed :output_format) [])
                      (or (plist-get parsed :output_format_stderr) [])
                      (or (plist-get parsed :prio) [])
                      (or (plist-get parsed :delay) [])
                      (or (plist-get parsed :numa) [])
                      (or (plist-get parsed :flash_attn) [])
                      (or (plist-get parsed :type_k) [])
                      (or (plist-get parsed :type_v) [])
                      (or (plist-get parsed :split_mode) [])
                      (or (plist-get parsed :load_mode) [])
                      (or (plist-get parsed :lazy_mode) []))
              :json-false)
            rows)))
  (princ (json-encode (vconcat (nreverse rows)))))'''.replace("CASE-DATA", encoded)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True)
    parser.add_argument("--cases", type=int, default=1000)
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    args = parser.parse_args()
    generator = load_generator()
    rows = source_rows(generator)
    field_names = {name: row["parameter"] for row in rows for name in row["names"]}
    total = mismatches = 0
    clean_env = os.environ.copy()
    clean_env.pop("HF_TOKEN", None)
    with tempfile.TemporaryDirectory(prefix="llm-bench-params-") as temp:
        directory = Path(temp)
        binary = compile_reference(directory, generator)
        for seed in map(int, args.seeds.split(",")):
            cases = make_cases(rows, seed, args.cases)
            expected = []
            for argv in cases:
                run = subprocess.run([str(binary), *argv], cwd=directory,
                                     env=clean_env, text=True, capture_output=True)
                if not run.stdout.splitlines():
                    raise SystemExit(f"reference parameter probe failed argv={argv!r} "
                                     f"status={run.returncode} stderr={run.stderr[-500:]!r}")
                try:
                    expected.append(json.loads(run.stdout.splitlines()[-1]))
                except json.JSONDecodeError:
                    expected.append(None)
            expression = lisp_expression(cases)
            command = [args.runner, "-Q", "--batch", "-L", str(ROOT / "lisp"),
                       "--eval", "(require 'nl-llm-args)", "--eval", expression]
            actual_run = subprocess.run(command, text=True, capture_output=True,
                                        errors="replace", cwd=directory, env=clean_env)
            try:
                actual = json.loads(actual_run.stdout)
            except json.JSONDecodeError as error:
                raise SystemExit("Lisp parameter probe failed: " +
                                 f"returncode={actual_run.returncode} stdout=" +
                                 actual_run.stdout[:250] + "...tail..." +
                                 actual_run.stdout[-250:] + " stderr=" +
                                 actual_run.stderr[-500:] + " " + str(error))
            failures = []
            for index, (want, got) in enumerate(zip(expected, actual)):
                field_order = ("model", "hf_repo", "hf_file", "reps", "hf_token",
                               "offline", "verbose", "progress", "no_warmup",
                               "tensor_split", "devices", "tensor_buft_overrides",
                               "n_prompt",
                               "n_gen", "n_depth", "n_batch", "n_ubatch", "n_threads",
                               "poll", "n_gpu_layers", "n_cpu_moe", "main_gpu",
                               "n_pg", "cpu_mask", "cpu_strict", "no_kv_offload",
                               "embeddings", "no_op_offload", "no_host", "repack",
                               "fit_params_target", "fit_params_min_ctx",
                               "output_format", "output_format_stderr", "prio", "delay",
                               "numa", "flash_attn",
                               "type_k",
                               "type_v", "split_mode", "load_mode",
                               "lazy_mode")
                converted = (dict(zip(field_order, got))
                             if isinstance(got, list) and len(got) == len(field_order)
                             else None)
                active = {field_names[name] for name in cases[index] if name in field_names}
                compared_want = ({key: want[key] for key in active} if want else None)
                compared_got = ({key: converted[key] for key in active}
                                if converted is not None else None)
                if compared_want != compared_got:
                    failures.append((index, cases[index], want, converted))
            total += len(cases)
            mismatches += len(failures)
            print(f"bench_parameter_cases={len(cases)} seed={seed} mismatches={len(failures)}")
            for failure in failures[:5]:
                index, argv, want, got = failure
                print(f"  case={index} argv={argv!r} expected={want!r} actual={got!r}")
    print(f"bench_parameter_total={total} mismatches={mismatches}")
    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
