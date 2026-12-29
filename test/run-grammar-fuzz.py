#!/usr/bin/env python3
"""Run generated grammar/schema rows against b13726 and a Lisp runtime."""
import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REFERENCE_BATCH_TIMEOUT_SECONDS = 5
REFERENCE_SINGLE_ROW_TIMEOUT_SECONDS = 15
RUNTIME_BATCH_TIMEOUT_SECONDS = 10
RUNTIME_SINGLE_ROW_TIMEOUT_SECONDS = 30


def run(command, *, cwd, input_text=None, env=None, timeout=None):
    result = subprocess.run(command, cwd=cwd, input=input_text, text=True,
                            capture_output=True, check=True, env=env,
                            timeout=timeout)
    return result.stdout.splitlines()


def run_reference_rows(command, *, cwd, rows):
    """Run a reference in batches, isolating inputs that crash its process."""
    def run_batch(batch):
        timeout = (REFERENCE_SINGLE_ROW_TIMEOUT_SECONDS if len(batch) == 1
                   else REFERENCE_BATCH_TIMEOUT_SECONDS)
        try:
            result = subprocess.run(command, cwd=cwd,
                                    input="\n".join(batch) + "\n",
                                    text=True, capture_output=True,
                                    timeout=timeout)
            output = result.stdout.splitlines()
            if result.returncode == 0 and len(output) == len(batch):
                return output
        except subprocess.TimeoutExpired:
            pass
        if len(batch) == 1:
            return ["REF_ABORT_OR_TIMEOUT"]
        middle = len(batch) // 2
        return run_batch(batch[:middle]) + run_batch(batch[middle:])

    return run_batch(rows)


def run_runtime_rows(command, *, cwd, env, mode, rows, work):
    """Run Lisp rows in bounded batches; preserve timed-out rows as failures."""
    if not rows:
        return []
    def run_batch(batch):
        timeout = (RUNTIME_SINGLE_ROW_TIMEOUT_SECONDS if len(batch) == 1
                   else RUNTIME_BATCH_TIMEOUT_SECONDS)
        source = work / f"{mode}-runtime-{len(batch)}.in"
        source.write_text("\n".join(batch) + "\n", encoding="ascii")
        batch_env = env.copy()
        batch_env["NELISP_FUZZ_INPUT"] = str(source)
        try:
            output = run(command, cwd=cwd, env=batch_env, timeout=timeout)
            if len(output) == len(batch):
                return output
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            pass
        if len(batch) == 1:
            return ["LISP_ABORT_OR_TIMEOUT"]
        middle = len(batch) // 2
        return run_batch(batch[:middle]) + run_batch(batch[middle:])

    return run_batch(rows)


def compare(label, expected, actual, inputs):
    differences = 0
    first = None
    aborted = []
    differing_rows = []
    if len(expected) != len(actual):
        differences = abs(len(expected) - len(actual)) + min(len(expected), len(actual))
        return len(expected), differences, (
            min(len(expected), len(actual)), "row count", len(expected), len(actual)), []
    for index, (left, right) in enumerate(zip(expected, actual)):
        if left == "REF_ABORT_OR_TIMEOUT":
            aborted.append(index)
            continue
        if left != right:
            differences += 1
            differing_rows.append(index)
            if first is None:
                first = (index, inputs[index][:96], left[:100], right[:100])
    if first:
        print(f"  {label}: {differences} differences; first={first}", flush=True)
        print(f"    differing rows: {differing_rows}")
    if aborted:
        print(f"  {label}: reference unavailable on {len(aborted)} rows "
              f"(crash or timeout after {REFERENCE_SINGLE_ROW_TIMEOUT_SECONDS}s "
              "for isolated rows); "
              f"first row={aborted[0]} input={inputs[aborted[0]][:96]}", flush=True)
    return len(expected) - len(aborted), differences, first, aborted


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-dir", required=True,
                        help="directory containing b13726 grammar-reference and schema-reference")
    parser.add_argument("--rounds", type=int, default=1500)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--first-seed", type=int, default=1)
    parser.add_argument("--runtime", choices=("emacs", "nelisp"), default="emacs")
    parser.add_argument("--nelisp", default=os.environ.get("NELISP", "../nelisp/target/nelisp"))
    parser.add_argument("--nelisp-root", default=os.environ.get("NELISP_ROOT"))
    args = parser.parse_args()
    ref_dir = Path(args.reference_dir).resolve()
    references = {mode: str(ref_dir / (mode + "-reference"))
                  for mode in ("grammar", "schema")}
    for path in references.values():
        if not Path(path).is_file():
            parser.error(f"missing reference program: {path}")

    if args.runtime == "emacs":
        runtime = [os.environ.get("EMACS", "emacs"), "-Q", "--batch",
                   "-L", str(ROOT / "lisp"), "-l", str(ROOT / "test/fuzz-runtime.el")]
        root_args = []
    else:
        runtime_bin = str(Path(args.nelisp).resolve())
        nelisp_root = Path(args.nelisp_root).resolve() if args.nelisp_root else Path(runtime_bin).parent.parent
        runtime = [runtime_bin, "--batch", "-Q", "-L", str(nelisp_root / "src"),
                   "-L", str(nelisp_root / "lisp"), "-L",
                   str(nelisp_root / "packages/emacs-lib-core/src"),
                   "-L", str(ROOT / "lisp"), "-l", str(ROOT / "test/fuzz-runtime.el")]
        root_args = []

    totals = {"grammar": {"compared": 0, "different": 0, "aborted": 0},
              "schema": {"compared": 0, "different": 0, "aborted": 0}}
    reference_aborts = {"grammar": 0, "schema": 0}
    for seed in range(args.first_seed, args.first_seed + args.seeds):
        with tempfile.TemporaryDirectory(prefix=f"llm-grammar-fuzz-{seed}-") as directory:
            work = Path(directory)
            subprocess.run([sys.executable, str(ROOT / "test/fuzz-grammar.py"),
                            str(seed), str(args.rounds)], cwd=work, check=True)
            for mode, filename in (("grammar", "g.in"), ("schema", "s.in")):
                source = work / filename
                source_text = source.read_text(encoding="ascii")
                inputs = source_text.splitlines()
                expected = run_reference_rows(references[mode], cwd=work,
                                              rows=inputs)
                valid_indices = [index for index, row in enumerate(expected)
                                 if row != "REF_ABORT_OR_TIMEOUT"]
                env = os.environ.copy()
                env["NELISP_FUZZ_MODE"] = mode
                runtime_rows = run_runtime_rows(
                    runtime + root_args, cwd=ROOT, env=env, mode=mode,
                    rows=[inputs[index] for index in valid_indices], work=work)
                actual_iter = iter(runtime_rows)
                actual = ["REF_ABORT_OR_TIMEOUT" if row == "REF_ABORT_OR_TIMEOUT"
                          else next(actual_iter) for row in expected]
                compared, differences, first, aborted = compare(
                    mode, expected, actual, inputs)
                totals[mode]["compared"] += compared
                totals[mode]["different"] += differences
                reference_aborts[mode] += len(aborted)
                if differences and first and len(first) == 4:
                    print(f"    seed={seed} row={first[0]} input={first[1]} ref={first[2]} lisp={first[3]}")
                totals[mode]["aborted"] += len(aborted)
                seed_counts = (compared, differences, len(aborted))
                print(f"seed {seed} {mode}: compared={seed_counts[0]} "
                      f"different={seed_counts[1]} reference-aborted={seed_counts[2]}", flush=True)
    print(f"total grammar: compared={totals['grammar']['compared']} "
          f"different={totals['grammar']['different']} "
          f"reference-aborted={totals['grammar']['aborted']}", flush=True)
    print(f"total schema: compared={totals['schema']['compared']} "
          f"different={totals['schema']['different']} "
          f"reference-aborted={totals['schema']['aborted']}", flush=True)
    if totals["grammar"]["different"] or totals["schema"]["different"] or any(reference_aborts.values()):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
