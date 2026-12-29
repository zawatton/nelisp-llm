#!/usr/bin/env python3
"""Compare the Lisp CSV scanner with the parser extracted from llama.cpp."""

import argparse
import random
import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path("/tmp/llama-ref/common/arg.cpp")


def extract_reference():
    source = SOURCE.read_text(encoding="utf-8")
    start = source.index("static std::vector<std::string> parse_csv_row(")
    brace = source.index("{", start)
    depth = 0
    for index in range(brace, len(source)):
        if source[index] == "{":
            depth += 1
        elif source[index] == "}":
            depth -= 1
            if depth == 0:
                return source[start:index + 1]
    raise RuntimeError("could not extract parse_csv_row from b13726 source")


def cpp_probe(directory):
    source = directory / "csv-reference.cpp"
    binary = directory / "csv-reference"
    source.write_text("""#include <iomanip>
#include <iostream>
#include <string>
#include <utility>
#include <vector>
""" + extract_reference() + """
int main() {
  std::string line;
  while (std::getline(std::cin, line)) {
    const auto fields = parse_csv_row(line);
    std::cout << fields.size();
    for (const auto &field : fields) {
      std::cout << '\\t' << field.size() << ':';
      for (unsigned char byte : field) {
        std::cout << std::hex << std::setw(2) << std::setfill('0')
                  << static_cast<unsigned int>(byte);
      }
      std::cout << std::dec;
    }
    std::cout << '\\n';
  }
}
""", encoding="utf-8")
    subprocess.run(["g++", "-O0", "-std=c++17", str(source), "-o", str(binary)],
                   check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return binary


def make_cases(seed, count):
    rng = random.Random(seed)
    atoms = ["", "a", "word", " ", "π", "🦆", "0", "x\ty"]
    cases = []
    for _ in range(count):
        shape = rng.randrange(9)
        if shape == 0:
            cases.append(",".join(rng.choice(atoms) for _ in range(rng.randrange(1, 9))))
        elif shape == 1:
            values = [rng.choice(atoms + ["a,b", 'say "hi"'])
                      for _ in range(rng.randrange(1, 7))]
            cases.append(",".join('"' + value.replace('"', '""') + '"'
                                  for value in values))
        elif shape == 2:
            cases.append(rng.choice(["ab\"cd", "x\"y\"z", "a,bc\"de"]))
        elif shape == 3:
            cases.append(rng.choice(['"open,still open', '"a"tail', 'a,"b']))
        elif shape == 4:
            cases.append(rng.choice(['""', '""""', '"a"""', '"a""b"']))
        elif shape == 5:
            cases.append(rng.choice([",", ",,", "a,", ",a", "a,,b,"]))
        elif shape == 6:
            cases.append(",".join(rng.choice(["x", "y", "z", "1", "2"])
                                  for _ in range(rng.randrange(2, 14))))
        elif shape == 7:
            cases.append(rng.choice(["\t, \t", '"π,鸭",ok', '"a\tb",c']))
        else:
            cases.append("".join(rng.choice(['a', ',', '"', ' ', 'π'])
                                 for _ in range(rng.randrange(0, 25))))
    return cases


def lisp_string(text):
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def lisp_probe(runner, cases):
    inputs = " ".join(lisp_string(case) for case in cases)
    expression = (
        "(progn (load " + lisp_string(str(ROOT / "lisp/nl-llm-cli.el"))
        + " nil t) "
        f"(dolist (line '({inputs})) "
        "(princ (mapconcat (lambda (field) "
        "(let ((bytes (encode-coding-string field 'utf-8))) "
        "(concat (number-to-string (length bytes)) \":\" "
        "(mapconcat (lambda (byte) (format \"%02x\" byte)) "
        "(string-to-list bytes) \"\")))) "
        "(nl-llm-cli--csv-fields line) \"\\t\")) "
        "(princ \"\\n\")) (princ \"CSV-END\\n\"))")
    result = subprocess.run([runner, "-Q", "--batch", "-L", str(ROOT / "lisp"),
                             "--eval", expression], text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            check=False)
    if result.returncode:
        raise RuntimeError(result.stdout)
    lines = result.stdout.splitlines()
    return lines[:lines.index("CSV-END")]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True)
    parser.add_argument("--seeds", default="104729,104743,8675309")
    parser.add_argument("--cases", type=int, default=1000)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="llm-csv-") as temporary:
        reference = cpp_probe(Path(temporary))
        total = 0
        for seed in map(int, args.seeds.split(",")):
            cases = make_cases(seed, args.cases)
            ref = subprocess.run([str(reference)], input="\n".join(cases) + "\n",
                                 text=True, stdout=subprocess.PIPE, check=True).stdout.splitlines()
            actual = lisp_probe(args.runner, cases)
            if len(ref) != len(actual):
                raise SystemExit(f"seed={seed} count mismatch ref={len(ref)} lisp={len(actual)}")
            for index, (expected, received) in enumerate(zip(ref, actual)):
                expected_fields = expected.split("\t")[1:]
                if expected_fields != received.split("\t"):
                    raise SystemExit(f"seed={seed} case={index} input={cases[index]!r} "
                                     f"ref={expected_fields!r} lisp={received!r}")
            total += len(cases)
        print(f"csv_cases={total} seeds={args.seeds} shapes=9 mismatches=0")


if __name__ == "__main__":
    main()
