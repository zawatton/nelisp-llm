#!/usr/bin/env python3
"""Compare the Lisp GGUF split/merge command with llama.cpp b13726."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/tmp/llama-ref/src/gguf-py")
from gguf import GGUFWriter  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = "/tmp/llama-ref/build/bin/llama-gguf-split"
EMACS = os.environ.get("EMACS", "emacs")
NELISP = os.environ.get("NELISP", "/workspace/nelisp/target/nelisp")


def run(argv, expected=0):
    result = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, check=False)
    if (result.returncode == 0) != (expected == 0):
        raise AssertionError(
            f"command exit {result.returncode}, expected {expected}: {argv}\n"
            f"stdout={result.stdout[-500:]}\nstderr={result.stderr[-500:]}")
    return result


def ref(*args, expected=0):
    return run([REFERENCE, *map(str, args)], expected)


def runtime(command, *args, expected=0):
    arguments = "(" + " ".join('"' + str(arg).replace("\\", "\\\\").replace('"', '\\"') + '"'
                                for arg in args) + ")"
    expression = f"(progn (load \"gguf.el\") (nl-llm-gguf-cli-main '{arguments}) (kill-emacs 0))"
    if command == "emacs":
        argv = [EMACS, "-Q", "--batch", "-L", str(ROOT / "lisp"),
                "-L", str(ROOT / "tools"), "--eval", expression]
    else:
        argv = [NELISP, "-L", str(ROOT / "lisp"), "-L", str(ROOT / "tools"),
                "--eval", expression]
    return run(argv, expected)


def compare_files(left, right):
    if Path(left).read_bytes() != Path(right).read_bytes():
        raise AssertionError(f"byte mismatch: {left} != {right}")


def main():
    fixture = ROOT / "test" / "fixtures" / "gguf-tensors.gguf"
    with tempfile.TemporaryDirectory(prefix="gguf-split-", dir="/tmp") as temporary:
        work = Path(temporary)
        ref_prefix = work / "ref"
        emacs_prefix = work / "emacs"
        nelisp_prefix = work / "nelisp"
        default_prefixes = [work / "default-ref", work / "default-emacs", work / "default-nelisp"]
        ref(fixture, default_prefixes[0])
        runtime("emacs", fixture, default_prefixes[1])
        runtime("nelisp", fixture, default_prefixes[2])
        for prefix in default_prefixes[1:]:
            compare_files(str(default_prefixes[0]) + "-00001-of-00001.gguf",
                          str(prefix) + "-00001-of-00001.gguf")

        explicit_prefixes = [work / "explicit-ref", work / "explicit-emacs", work / "explicit-nelisp"]
        ref("--split", fixture, explicit_prefixes[0])
        runtime("emacs", "--split", fixture, explicit_prefixes[1])
        runtime("nelisp", "--split", fixture, explicit_prefixes[2])
        for prefix in explicit_prefixes[1:]:
            compare_files(str(explicit_prefixes[0]) + "-00001-of-00001.gguf",
                          str(prefix) + "-00001-of-00001.gguf")

        ref("--split-max-tensors", "1", fixture, ref_prefix)
        runtime("emacs", "--split-max-tensors", "1", fixture, emacs_prefix)
        runtime("nelisp", "--split-max-tensors", "1", fixture, nelisp_prefix)
        for index in (1, 2):
            suffix = f"-{index:05d}-of-00002.gguf"
            compare_files(str(ref_prefix) + suffix, str(emacs_prefix) + suffix)
            compare_files(str(ref_prefix) + suffix, str(nelisp_prefix) + suffix)

        empty_prefixes = [work / "ref-empty", work / "emacs-empty", work / "nelisp-empty"]
        ref("--no-tensor-first-split", "--split-max-tensors", "1", fixture, empty_prefixes[0])
        runtime("emacs", "--no-tensor-first-split", "--split-max-tensors", "1", fixture, empty_prefixes[1])
        runtime("nelisp", "--no-tensor-first-split", "--split-max-tensors", "1", fixture, empty_prefixes[2])
        for index in (1, 2, 3):
            suffix = f"-{index:05d}-of-00003.gguf"
            compare_files(str(empty_prefixes[0]) + suffix, str(empty_prefixes[1]) + suffix)
            compare_files(str(empty_prefixes[0]) + suffix, str(empty_prefixes[2]) + suffix)

        negative_prefixes = [work / "negative-ref", work / "negative-emacs", work / "negative-nelisp"]
        ref("--split-max-tensors", "-1", fixture, negative_prefixes[0])
        runtime("emacs", "--split-max-tensors", "-1", fixture, negative_prefixes[1])
        runtime("nelisp", "--split-max-tensors", "-1", fixture, negative_prefixes[2])
        for index in (1, 2):
            suffix = f"-{index:05d}-of-00002.gguf"
            compare_files(str(negative_prefixes[0]) + suffix, str(negative_prefixes[1]) + suffix)
            compare_files(str(negative_prefixes[0]) + suffix, str(negative_prefixes[2]) + suffix)

        atoi_prefixes = [work / "atoi-ref", work / "atoi-emacs", work / "atoi-nelisp"]
        ref("--split-max-tensors", "1.5", fixture, atoi_prefixes[0])
        runtime("emacs", "--split-max-tensors", "1.5", fixture, atoi_prefixes[1])
        runtime("nelisp", "--split-max-tensors", "1.5", fixture, atoi_prefixes[2])
        for index in (1, 2):
            suffix = f"-{index:05d}-of-00002.gguf"
            compare_files(str(atoi_prefixes[0]) + suffix, str(atoi_prefixes[index]) + suffix)

        ref_merged = work / "ref-merged.gguf"
        emacs_merged = work / "emacs-merged.gguf"
        nelisp_merged = work / "nelisp-merged.gguf"
        ref("--merge", str(ref_prefix) + "-00001-of-00002.gguf", ref_merged)
        runtime("emacs", "--merge", str(ref_prefix) + "-00001-of-00002.gguf", emacs_merged)
        runtime("nelisp", "--merge", str(nelisp_prefix) + "-00001-of-00002.gguf", nelisp_merged)
        compare_files(ref_merged, emacs_merged)
        compare_files(ref_merged, nelisp_merged)

        empty_ref_merged = work / "empty-ref-merged.gguf"
        empty_emacs_merged = work / "empty-emacs-merged.gguf"
        empty_nelisp_merged = work / "empty-nelisp-merged.gguf"
        ref("--merge", str(empty_prefixes[0]) + "-00001-of-00003.gguf", empty_ref_merged)
        runtime("emacs", "--merge", str(empty_prefixes[1]) + "-00001-of-00003.gguf", empty_emacs_merged)
        runtime("nelisp", "--merge", str(empty_prefixes[2]) + "-00001-of-00003.gguf", empty_nelisp_merged)
        compare_files(empty_ref_merged, empty_emacs_merged)
        compare_files(empty_ref_merged, empty_nelisp_merged)

        dry_results = []
        for command, prefix in (("ref", work / "dry-ref"),
                                ("emacs", work / "dry-emacs"),
                                ("nelisp", work / "dry-nelisp")):
            if command == "ref":
                result = ref("--dry-run", "--split-max-tensors", "1", fixture, prefix)
            else:
                result = runtime(command, "--dry-run", "--split-max-tensors", "1", fixture, prefix)
            dry_results.append(result.stdout)
            if list(work.glob(prefix.name + "-*.gguf")):
                raise AssertionError("dry-run wrote split files")
        if dry_results[0] != dry_results[1] or dry_results[0] != dry_results[2]:
            raise AssertionError(f"dry-run output differs from reference: {dry_results}")

        large = work / "large.gguf"
        writer = GGUFWriter(str(large), "llama")
        writer.add_tensor("test.large-a", np.zeros(150000, dtype=np.float32))
        writer.add_tensor("test.large-b", np.zeros(150000, dtype=np.float32))
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        size_prefixes = [work / "size-ref", work / "size-emacs", work / "size-nelisp"]
        ref("--split-max-size", "1M", large, size_prefixes[0])
        runtime("emacs", "--split-max-size", "1M", large, size_prefixes[1])
        runtime("nelisp", "--split-max-size", "1M", large, size_prefixes[2])
        for index in (1, 2):
            suffix = f"-{index:05d}-of-00002.gguf"
            compare_files(str(size_prefixes[0]) + suffix, str(size_prefixes[1]) + suffix)
            compare_files(str(size_prefixes[0]) + suffix, str(size_prefixes[2]) + suffix)

        decimal_size_prefixes = [work / "decimal-ref", work / "decimal-emacs", work / "decimal-nelisp"]
        ref("--split-max-size", "1.5M", large, decimal_size_prefixes[0])
        runtime("emacs", "--split-max-size", "1.5M", large, decimal_size_prefixes[1])
        runtime("nelisp", "--split-max-size", "1.5M", large, decimal_size_prefixes[2])
        for index in (1, 2):
            suffix = f"-{index:05d}-of-00002.gguf"
            compare_files(str(decimal_size_prefixes[0]) + suffix,
                          str(decimal_size_prefixes[index]) + suffix)

        delete_prefix = work / "delete"
        ref("--split-max-tensors", "1", fixture, delete_prefix)
        delete_output = work / "deleted-merge.gguf"
        runtime("emacs", "--merge", "--delete-splits",
                str(delete_prefix) + "-00001-of-00002.gguf", delete_output)
        compare_files(ref_merged, delete_output)
        if list(work.glob("delete-*.gguf")):
            raise AssertionError("--delete-splits left input files")

        for command in ("ref", "emacs", "nelisp"):
            if command == "ref":
                run([REFERENCE, "--split-max-tensors", "1", "--split-max-size", "1M",
                     str(fixture), str(work / "conflict")], expected=1)
                run([REFERENCE, "--split-max-size", "1K", str(fixture), str(work / "bad-unit")], expected=1)
            else:
                runtime(command, "--split-max-tensors", "1", "--split-max-size", "1M",
                        fixture, work / "conflict", expected=1)
                runtime(command, "--split-max-size", "1K", fixture,
                        work / "bad-unit", expected=1)
        print("split/merge tensor, empty-first, size, dry-run, and delete cases match b13726")


if __name__ == "__main__":
    main()
