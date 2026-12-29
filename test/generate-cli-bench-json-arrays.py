#!/usr/bin/env python3
"""Capture llama-bench's C++ stream-formatted sample arrays."""

import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "test/fixtures/llama-bench-sample-arrays.txt"
SOURCE = r'''#include <cstdint>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

template <class T>
static std::string join(const std::vector<T> & values, const std::string & delim) {
    std::ostringstream str;
    for (size_t i = 0; i < values.size(); i++) {
        str << values[i];
        if (i < values.size() - 1) str << delim;
    }
    return str.str();
}

int main() {
    std::cout << "[ " << join(std::vector<uint64_t>{10, 20}, ", ") << " ]\n";
    std::cout << "[ " << join(std::vector<double>{4.0, 5.0, 120.346696,
                      0.504647, 0.000000123456789, 1000000000.0}, ", ")
              << " ]\n";
    std::cout << std::to_string(4.0) << "," << std::to_string(0.5) << "\n";
}
'''


def main():
    with tempfile.TemporaryDirectory(prefix="llm-bench-json-") as temp:
        source = Path(temp) / "sample-arrays.cpp"
        binary = Path(temp) / "sample-arrays"
        source.write_text(SOURCE, encoding="utf-8")
        subprocess.run(["g++", "-std=c++17", "-O2", str(source), "-o", str(binary)],
                       check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        result = subprocess.run([str(binary)], check=True, text=True,
                                stdout=subprocess.PIPE)
    OUTPUT.write_text(result.stdout, encoding="utf-8")
    print(f"sample_array_lines={len(result.stdout.splitlines())} bytes={len(result.stdout)}")


if __name__ == "__main__":
    main()
