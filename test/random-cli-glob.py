#!/usr/bin/env python3
"""Compare the Lisp glob matcher with the b13726 common.cpp implementation."""
import argparse
import random
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path("/tmp/llama-ref/common/common.cpp").read_text()
START = SOURCE.index("static inline bool glob_class_match")
END = SOURCE.index("bool glob_match(const std::string & pattern", START)
ORACLE = """#include <iostream>\n#include <string>\n#define COMMON_RECURSIVE_LIMIT 128\n""" + SOURCE[START:END] + """
int main() { std::string p, s; while (std::getline(std::cin, p) && std::getline(std::cin, s))
 std::cout << (glob_match(p.c_str(), s.c_str()) ? '1' : '0') << '\\n'; }
"""


def quote(value):
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n") + '"'


def cases(seed, count):
    rng = random.Random(seed)
    literals = ["a", "ab", "a/b", "dir/file.txt", "x[y]", "-q", "]q"]
    patterns = ["*", "**", "?", "[ab]", "[!a]", "[a-c]", "[]a]", "[-a]",
                "[!]-]", "[", "**/*.txt", "a/*", "a/**", "a/**/b", "**a**",
                "***", "[a-]", "[z-a]", "[!a-c]", "a?b"]
    for _ in range(count):
        shape = rng.randrange(8)
        if shape == 0:
            pattern = rng.choice(literals)
        elif shape == 1:
            pattern = rng.choice(patterns)
        elif shape == 2:
            pattern = rng.choice(literals) + rng.choice(["*", "?", "[a-c]", "[!x]"])
        elif shape == 3:
            pattern = rng.choice(["**/", "a/", "dir/"]) + rng.choice(patterns)
        elif shape == 4:
            pattern = "".join(rng.choice("abc/*?[]!-/") for _ in range(rng.randrange(1, 13)))
        elif shape == 5:
            pattern = rng.choice(["[", "[]", "[-]", "[!", "[!]]", "[a-b", "[a--c]"])
        elif shape == 6:
            pattern = "*" * rng.randrange(1, 6) + rng.choice(["/a", "b", "**/x", "?"])
        else:
            pattern = rng.choice(["a", "b", "x", "dir", "file.txt"]) + "/" + rng.choice(patterns)
        text = "".join(rng.choice("abcxyz/-[]") for _ in range(rng.randrange(0, 18)))
        yield pattern, text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True)
    parser.add_argument("--seeds", default="104729,104743,8675309,3,29,101,2027,65537")
    parser.add_argument("--cases", type=int, default=1000)
    args = parser.parse_args()
    seeds = [int(seed) for seed in args.seeds.split(",")]
    with tempfile.TemporaryDirectory(prefix="llm-glob-oracle-") as temp:
        temp = Path(temp)
        cpp = temp / "glob.cpp"
        exe = temp / "glob"
        cpp.write_text(ORACLE)
        subprocess.run(["g++", "-std=c++17", "-O2", str(cpp), "-o", str(exe)], check=True)
        failures = 0
        for seed in seeds:
            pairs = list(cases(seed, args.cases))
            inp = "".join(pattern + "\n" + text + "\n" for pattern, text in pairs)
            expected = subprocess.run([str(exe)], input=inp, text=True,
                                      capture_output=True, check=True).stdout.splitlines()
            lisp = '(progn (load "lisp/nl-llm-cli.el")\n'
            lisp += "".join(f"(princ (if (nl-llm-cli--glob-match-p {quote(p)} {quote(s)}) \"1\\n\" \"0\\n\"))\n"
                           for p, s in pairs)
            lisp += "nil)\n"
            source = temp / f"case-{seed}.el"
            source.write_text(lisp)
            actual = subprocess.run([args.runner, "-Q", "--batch", "-L", str(ROOT),
                                     "-l", str(source)], text=True,
                                    capture_output=True, check=True).stdout.splitlines()
            mismatches = [(pairs[i], expected[i], actual[i]) for i in range(len(pairs))
                          if expected[i] != actual[i]]
            failures += len(mismatches)
            print(f"seed={seed} cases={len(pairs)} mismatches={len(mismatches)}")
            if mismatches:
                print(f"first_mismatch={mismatches[0]!r}")
        print(f"glob_cases={len(seeds) * args.cases} failures={failures} runner={args.runner}")
        raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
