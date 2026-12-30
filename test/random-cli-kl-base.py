#!/usr/bin/env python3
"""Compare quantized-base KL rows with the b13726 C++ arithmetic."""

import argparse
import random
import struct
import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SEEDS = (104729, 104743, 8675309, 3, 29, 101, 2027, 65537,
         31415927, 20260713)


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def cxx_oracle(directory):
    source = directory / "kl-reference.cpp"
    binary = directory / "kl-reference"
    source.write_text(r"""#include <cmath>
#include <cstdio>
#include <iostream>
#include <vector>
int main() {
    int n, target;
    float scale, minimum;
    while (std::cin >> n >> target >> scale >> minimum) {
        std::vector<unsigned short> codes(n);
        std::vector<float> logits(n);
        for (auto & code : codes) std::cin >> code;
        for (auto & logit : logits) std::cin >> logit;
        float max_logit = logits[0];
        for (int i = 1; i < n; ++i) if (logits[i] > max_logit) max_logit = logits[i];
        double sum_exp = 0.0;
        for (int i = 0; i < n; ++i) sum_exp += expf(logits[i] - max_logit);
        const float log_sum_exp = log(sum_exp);
        max_logit += log_sum_exp;
        std::printf("D");
        for (int i = 0; i < n; ++i) {
            const float p_log_base = scale*codes[i] + minimum;
            std::printf(" %.9g", p_log_base);
        }
        std::printf("\n");
        double sum = 0.0;
        for (int i = 0; i < n; ++i) {
            const float p_log_base = scale * codes[i] + minimum;
            if (p_log_base > -16.f) {
                const float p_base = expf(p_log_base);
                sum += p_base * (p_log_base - logits[i] + max_logit);
            }
        }
        std::printf("S %.17g\n", sum);
    }
}
""", encoding="utf-8")
    subprocess.run(["g++", "-O0", "-std=c++17", str(source), "-o", str(binary)],
                   check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return binary


def cases(seed, count):
    rng = random.Random(seed)
    result = []
    for index in range(count):
        shape = index % 8
        if shape == 0:
            n = rng.choice((2, 3, 4))
        elif shape == 1:
            n = rng.choice((8, 16, 31))
        elif shape == 2 and index % 32 == 2:
            n = rng.choice((64, 127, 128, 257))
        elif shape == 2:
            n = rng.randrange(8, 33)
        elif shape == 3:
            n = rng.randrange(2, 17)
        elif shape == 4:
            n = rng.randrange(16, 33)
        elif shape == 5:
            n = rng.randrange(2, 9)
        elif shape == 6:
            n = rng.choice((16, 24, 32))
        else:
            n = rng.randrange(2, 25)
        if shape == 3:
            logits = [f32(rng.uniform(-100.0, 100.0)) for _ in range(n)]
        elif shape == 4:
            logits = [f32(rng.choice((-40.0, -16.0, -15.999, 0.0, 1.0))) for _ in range(n)]
        elif shape == 5:
            logits = [f32(rng.gauss(0.0, 1.0)) for _ in range(n)]
        elif shape == 6:
            logits = [f32(-float(i % 30)) for i in range(n)]
        else:
            logits = [f32(rng.uniform(-10.0, 10.0)) for _ in range(n)]
        if shape == 0:
            scale = f32(0.0)
            minimum = f32(rng.uniform(-40.0, 0.0))
            codes = [0] * n
        elif shape == 1:
            scale = f32(rng.uniform(0.00001, 0.0002))
            minimum = f32(-scale * 65535.0)
            codes = [rng.randrange(0, 300) for _ in range(n)]
        elif shape == 2:
            scale = f32(rng.uniform(0.00001, 0.01))
            minimum = f32(-scale * 65535.0)
            codes = [rng.randrange(0, 65536) for _ in range(n)]
        else:
            scale = f32(rng.uniform(0.00001, 0.0002))
            minimum = f32(-scale * 65535.0)
            codes = [rng.randrange(0, 65536) for _ in range(n)]
        result.append((n, rng.randrange(n), scale, minimum, codes, logits))
    return result


def lisp_num(value):
    text = format(value, ".17g")
    return text if "." in text or "e" in text else text + ".0"


def run_lisp(runner, cases):
    forms = []
    reference_input = []
    for n, target, scale, minimum, codes, logits in cases:
        reference_input.append(" ".join(map(str, (n, target, lisp_num(scale), lisp_num(minimum),
                                                   *codes, *map(lisp_num, logits)))))
        packed = struct.pack("<ff", scale, minimum) + struct.pack("<" + "H" * n, *codes)
        bytes_lisp = " ".join(str(byte) for byte in packed)
        vector_lisp = " ".join(lisp_num(value) for value in logits)
        forms.append(
            f'(let ((base (nl-llm-cli-kl-decode-base-row (unibyte-string {bytes_lisp})))) '
            f'(princ "D") (dotimes (i (length base)) '
            f'(princ (format " %.9g" (aref base i)))) (princ "\\n") '
            f'(princ (format "S %.17g\\n" '
            f'(nl-llm-cli-kl-divergence-from-base-logprobs '
            f'(unibyte-string {bytes_lisp}) [{vector_lisp}]))))')
    program = (";;; -*- lexical-binding: t; -*-\n(progn\n"
               + f'(load-file "{ROOT / "lisp/nl-llm-cli.el"}")\n'
               + "\n".join(forms) + "\nnil)\n")
    with tempfile.NamedTemporaryFile("w", suffix=".el", encoding="utf-8") as source:
        source.write(program)
        source.flush()
        actual = subprocess.run(
            [runner, "-Q", "--batch", "-L", str(ROOT / "lisp"), "--load", source.name],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    if actual.returncode:
        raise RuntimeError(actual.stdout)
    lines = [line for line in actual.stdout.splitlines()
             if not line.startswith("Loading ") and line != "nil"]
    return reference_input, lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True)
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    parser.add_argument("--cases", type=int, default=125)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="llm-kl-") as temporary:
        oracle = cxx_oracle(Path(temporary))
        total = 0
        score_mismatches = []
        decode_mismatches = []
        for seed in map(int, args.seeds.split(",")):
            cases_for_seed = cases(seed, args.cases)
            input_rows, actual = run_lisp(args.runner, cases_for_seed)
            expected = subprocess.run([str(oracle)], input="\n".join(input_rows) + "\n",
                                      text=True, stdout=subprocess.PIPE, check=True).stdout.splitlines()
            if len(expected) != len(actual):
                raise SystemExit(f"seed={seed}: expected {len(expected)} values, got {len(actual)}")
            for index, (ref, got) in enumerate(zip(expected, actual)):
                if ref != got:
                    issue = (seed, index // 2, ref, got)
                    if index % 2:
                        score_mismatches.append(issue)
                    else:
                        decode_mismatches.append(issue)
            total += len(cases_for_seed)
            print(f"quantized_kl_cases={len(cases_for_seed)} seed={seed} "
                  f"decode_mismatches={sum(1 for row in decode_mismatches if row[0] == seed)} "
                  f"score_mismatches={sum(1 for row in score_mismatches if row[0] == seed)}")
        print(f"quantized_kl_total={total} decode_mismatches={len(decode_mismatches)} "
              f"score_mismatches={len(score_mismatches)}")
        for seed, case, ref, got in decode_mismatches[:5]:
            print(f"decode seed={seed} case={case} reference={ref!r} lisp={got!r}")
        for seed, case, ref, got in score_mismatches[:5]:
            print(f"score seed={seed} case={case} reference={ref!r} lisp={got!r}")
        if decode_mismatches or score_mismatches:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
