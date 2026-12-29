#!/usr/bin/env python3
"""Capture this host's reference std::thread::hardware_concurrency value."""

import argparse
import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "test/fixtures/thread-hardware-concurrency.txt"
SOURCE = r"""#include <iostream>
#include <thread>
int main() { std::cout << std::thread::hardware_concurrency() << '\n'; }
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="llm-thread-count-") as temporary:
        source = Path(temporary) / "probe.cpp"
        binary = Path(temporary) / "probe"
        source.write_text(SOURCE, encoding="utf-8")
        subprocess.run(["g++", "-std=c++17", str(source), "-o", str(binary)],
                       check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        value = subprocess.run([str(binary)], check=True, text=True,
                               stdout=subprocess.PIPE).stdout
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(value, encoding="utf-8")
    print(f"reference_hardware_concurrency={value.strip()}")


if __name__ == "__main__":
    main()
