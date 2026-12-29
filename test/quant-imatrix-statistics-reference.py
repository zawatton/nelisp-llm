#!/usr/bin/env python3
"""Compare imatrix vector statistics with b13726 compute_vector_statistics."""
import os
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]
source = r'''#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <vector>
struct Stats { std::vector<float> activations, values; std::vector<int64_t> counts; };
struct Result { bool legacy; double sum; float mean; int64_t elements; float sd, skew, kurt, entropy; };
static bool compute_vector_statistics(Result & out, const Stats & e) {
    const bool legacy = e.activations.empty();
    const size_t n_mat = e.counts.size();
    const size_t len = legacy ? e.values.size() : e.activations.size();
    if (n_mat == 0 || len == 0 || len % n_mat != 0) return false;
    if (!legacy && e.values.size() != len) return false;
    const size_t row_size = len / n_mat;
    double sum = 0.0, mean = 0.0, sum_sq_diff = 0.0, sum_cu_diff = 0.0;
    double sum_qd_diff = 0.0, sum_energy = 0.0, entropy = 0.0;
    size_t valid_n = 0;
    for (size_t i = 0; i < n_mat; ++i) {
        const auto c = (float)e.counts[i];
        if (c <= 0.0f) continue;
        const double inv_c = 1.0 / (double)c;
        const size_t off = i * row_size;
        for (size_t j = 0; j < row_size; ++j) {
            const double v_act = legacy ? 0.0 : (double)e.activations[off+j] * inv_c;
            const double v_val = (double)e.values[off+j] * inv_c;
            const double v = legacy ? v_val : v_act;
            if (!std::isfinite(v) || !std::isfinite(v_val)) continue;
            sum += v_val; valid_n++;
            const double delta = v - mean;
            mean += delta / (double)valid_n;
            if (v_val > 0.0) sum_energy += v_val;
        }
    }
    if (valid_n == 0) return false;
    const double inv_sum_energy = sum_energy > 0.0 ? 1.0 / sum_energy : 0.0;
    const double log2_inv = 1.0 / std::log(2.0);
    for (size_t i = 0; i < n_mat; ++i) {
        const auto c = (float)e.counts[i];
        if (c <= 0.0f) continue;
        const double inv_c = 1.0 / (double)c;
        const size_t off = i * row_size;
        for (size_t j = 0; j < row_size; ++j) {
            const double v_act = legacy ? 0.0 : (double)e.activations[off+j] * inv_c;
            const double v_val = (double)e.values[off+j] * inv_c;
            const double v = legacy ? v_val : v_act;
            if (!std::isfinite(v) || !std::isfinite(v_val)) continue;
            const double diff = v - mean;
            sum_sq_diff += diff * diff;
            sum_cu_diff += diff * diff * diff;
            sum_qd_diff += diff * diff * diff * diff;
            if (inv_sum_energy > 0.0) {
                const double p = std::max(0.0, (double)e.values[off+j] * inv_c) * inv_sum_energy;
                if (p > 1e-10) entropy -= p * std::log(p) * log2_inv;
            }
        }
    }
    const double variance = valid_n > 1 ? sum_sq_diff / (double)valid_n : 0.0;
    const float sd = std::sqrt((float)std::max(variance, 0.0));
    float skew = 0.0f, kurt = 0.0f;
    if (sd > 1e-10f) {
        const double m2 = sum_sq_diff / (double)valid_n;
        skew = (float)(sum_cu_diff / (double)valid_n / (m2 * std::sqrt(m2)));
        kurt = (float)(sum_qd_diff / (double)valid_n / (m2 * m2) - 3.0);
    }
    out = {legacy, sum, (float)mean, (int64_t)valid_n, sd, skew, kurt, (float)entropy};
    return true;
}
static void print_result(const char * name, const Stats & e) {
    Result r{};
    const bool ok = compute_vector_statistics(r, e);
    std::cout << name << "\t" << ok;
    if (ok) {
        uint32_t mean, sd, skew, kurt, entropy;
        std::memcpy(&mean, &r.mean, 4); std::memcpy(&sd, &r.sd, 4);
        std::memcpy(&skew, &r.skew, 4); std::memcpy(&kurt, &r.kurt, 4);
        std::memcpy(&entropy, &r.entropy, 4);
        std::cout << "\t" << r.legacy << "\t" << std::setprecision(17) << r.sum
                  << "\t" << mean << "\t" << r.elements << "\t" << sd << "\t"
                  << skew << "\t" << kurt << "\t" << entropy;
    }
    std::cout << "\n";
}
int main() {
    print_result("legacy", {{}, {1.0f, 2.0f, 4.0f, 8.0f}, {3}});
    print_result("modern", {{1.0f, 4.0f, 100.0f, 100.0f, 0.0f, 0.0f},
                             {5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f}, {2, 0, 4}});
    print_result("constant", {{}, {2.0f, 2.0f, 2.0f}, {1}});
    print_result("zero-count", {{}, {1.0f, 2.0f}, {0}});
    print_result("bad-shape", {{}, {1.0f, 2.0f, 3.0f}, {2, 0}});
}
'''

def vec(values):
    return "[" + " ".join(str(x) for x in values) + "]"

with tempfile.TemporaryDirectory(prefix="nl-imatrix-stats-") as directory:
    temp = Path(directory)
    cpp = temp / "stats-ref.cpp"
    helper = temp / "stats-ref"
    cpp.write_text(source)
    subprocess.run([os.environ.get("CXX", "c++"), "-O2", str(cpp), "-o", str(helper)], check=True)
    rows = subprocess.run([str(helper)], text=True, stdout=subprocess.PIPE,
                          check=True).stdout.splitlines()
    forms = [";;; -*- lexical-binding: t; -*-", "(require 'nl-llm-quantize)"]
    cases = {
        "legacy": ([], [1.0, 2.0, 4.0, 8.0], [3]),
        "modern": ([1.0, 4.0, 100.0, 100.0, 0.0, 0.0],
                   [5.0, 6.0, 7.0, 8.0, 9.0, 10.0], [2, 0, 4]),
        "constant": ([], [2.0, 2.0, 2.0], [1]),
        "zero-count": ([], [1.0, 2.0], [0]),
        "bad-shape": ([], [1.0, 2.0, 3.0], [2, 0]),
    }
    for line in rows:
        cols = line.split("\t")
        name, ok = cols[:2]
        acts, vals, counts = cases[name]
        stats_lisp = (f"'(:values {vec(vals)} :activations {vec(acts)} :counts {vec(counts)})")
        if ok == "0":
            forms.append(f"(unless (null (nl-llm-quantize-imatrix-vector-statistics {stats_lisp})) "
                         f"(error \"invalid stats accepted: {name}\"))")
            continue
        legacy, total, mean, elements, sd, skew, kurt, entropy = cols[2:]
        forms.append(
            f"(let ((stats (nl-llm-quantize-imatrix-vector-statistics {stats_lisp}))) "
            f"(unless (and (eq (plist-get stats :legacy) {'t' if legacy == '1' else 'nil'}) "
            f"(= (plist-get stats :sum) {float(total)!r}) "
            f"(= (nl-llm-ggml--float-to-f32-bits (plist-get stats :mean)) {mean}) "
            f"(= (plist-get stats :elements) {elements}) "
            f"(= (nl-llm-ggml--float-to-f32-bits (plist-get stats :std-deviation)) {sd}) "
            f"(= (nl-llm-ggml--float-to-f32-bits (plist-get stats :skewness)) {skew}) "
            f"(= (nl-llm-ggml--float-to-f32-bits (plist-get stats :kurtosis)) {kurt}) "
            f"(= (nl-llm-ggml--float-to-f32-bits (plist-get stats :entropy)) {entropy})) "
            f"(error \"imatrix statistics mismatch: {name}: %S\" stats)))")
    forms.append('(princ "IMATRIX STATISTICS PASS cases=5\\n")')
    script = temp / "stats.el"
    script.write_text("\n".join(forms) + "\n")
    for runtime in (
        [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(root / "lisp")],
        [os.environ.get("NELISP", str(root.parent / "nelisp/target/nelisp")),
         "-Q", "--batch", "-L", str(root / "lisp")],
    ):
        subprocess.run(runtime + ["-l", str(script)], check=True)
