#!/usr/bin/env python3
"""Generate reference cases for b13726 pre-tokenizer aliases."""
import importlib.util
import json
import os
import re
import struct
import subprocess
import sys
from pathlib import Path


def main():
    binary, base, nomic, output = map(Path, sys.argv[1:5])
    generator_path = Path(__file__).with_name("llm-tokenizer-fixtures.py")
    spec = importlib.util.spec_from_file_location("llm_tokenizer_fixtures", generator_path)
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)
    aliases = ("llama3", "dbrx", "glm4", "mpt", "deepseek-v3",
               "hunyuan-dense", "hy_v4", "joyai-llm", "spark2_5",
               "smollm", "codeshell", "exaone", "minerva-7b", "mellum2",
               "trillion", "granite-docling", "stablelm2", "hunyuan",
               "solar-open", "grok-2", "jais-2", "poro-chat", "bloom",
               "gpt3-finnish", "viking", "deepseek-r1-qwen", "kormo",
               "f2llmv2", "domyn-edge", "megrez", "qwen4", "jina-v1-en",
               "jina-v2-code", "roberta-bpe", "exaone4", "sarvam-moe",
               "domyn-small", "mmbert", "granite-embed-multi-311m",
               "superbpe", "bailingmoe", "bailingmoe2", "llada-moe",
               "ufakzeka", "seed-coder",
               "nemotron-3.5-embed", "tekken-num3", "tekken", "pixtral",
               "gpt-4o", "llama4", "kanana2", "talkie", "inkling2",
               "minimax-m2", "granite-embed-multi-97m", "tiny_aya",
               "cohere2moe", "minicpm5", "exaone-moe", "afmoe",
               "soprano", "laguna", "zonos3", "k2-horizon", "raon", "flint",
               "kimi-k2", "youtu", "bilge", "a.x-4.0", "chatglm-bpe",
               "command-r", "deepseek-coder", "deepseek-llm", "falcon",
               "falcon-h1", "falcon3", "gemma4", "gigachat", "jais",
               "jina-de", "jina-es", "jina-v2-de", "jina-v2-es",
               "jina-v5-nano", "lfm2", "mellum", "midm-2.0", "modern-bert",
               "phi-2", "refact", "smaug-bpe", "starcoder", "chameleon",
               "default", "gpt-2", "glm5", "olmo", "qwen2",
               "llama-bpe", "llama-v3", "qwen35", "whitespace")
    selected = os.environ.get("LLM_TOKENIZER_PRE_ALIAS_FILTER")
    default_only = os.environ.get("LLM_TOKENIZER_PRE_ALIAS_DEFAULT_ONLY") == "1"
    if selected:
        wanted = set(selected.split(","))
        unknown = wanted.difference(aliases)
        if unknown:
            raise RuntimeError("unknown pre-tokenizer aliases: " + ", ".join(sorted(unknown)))
        aliases = tuple(alias for alias in aliases if alias in wanted)
    data = base.read_bytes()
    key = b"tokenizer.ggml.pre"
    pos = data.find(key)
    if pos < 0 or struct.unpack_from("<I", data, pos + len(key))[0] != 8:
        raise RuntimeError("base vocab has no string tokenizer.ggml.pre")
    length_at = pos + len(key) + 4
    old_length = struct.unpack_from("<Q", data, length_at)[0]
    old_value = data[length_at + 8:length_at + 8 + old_length]
    if old_value != b"gpt-2":
        raise RuntimeError("unexpected base pre-tokenizer: " + repr(old_value))
    models_dir = output.with_suffix(".models")
    models_dir.mkdir(parents=True, exist_ok=True)
    records = []
    reference_failures = []
    for alias in aliases:
        model = models_dir / (alias + ".gguf")
        model.write_bytes(data[:length_at] + struct.pack("<Q", len(alias)) +
                          alias.encode() + data[length_at + 8 + old_length:])
        cases = [] if default_only else [("edge-%02d" % i, text)
                                         for i, text in enumerate(generator.EDGE)]
        if alias == "chameleon" and not default_only:
            cases.extend(("chameleon-special-%02d" % i, text)
                          for i, text in enumerate((
                              "<sentinel:1>", "<sentinel:>",
                              "<sentinel:x>", "<sentinel:123",
                              "<sentinel:1234>", "IMGIMG", "IMGIMGX",
                              "IMGIMGAZ", "IMGIMGAAAAZ", "IMGIMGAAAAAZ",
                              "aIMGIMGX", "aIMGIMGAZ")))
        if alias == "cohere2moe" and not default_only:
            cases.append(("crlf-and-three-spaces",
                          "".join(map(chr, (13, 13, 10, 13))) + "   588"))
        if alias == "flint" and not default_only:
            cases.append(("contraction-and-two-spaces", "'re  2243"))
        if alias == "joyai-llm" and not default_only:
            cases.append(("two-nbsp-before-katakana-mark",
                          "".join(map(chr, (0xa0, 0xa0, 0x30fc)))))
        if alias == "hunyuan-dense" and not default_only:
            cases.append(("ideographic-space-and-newline-run",
                          "".join(map(chr, (0xe01, 0xe33, 0x3000, 10, 10))) +
                          "...hello"))
        rngs = {seed: generator.random.Random(seed) for seed in generator.SEEDS}
        for i in range(0 if default_only else 64):
            seed = generator.SEEDS[i % len(generator.SEEDS)]
            shape = (i // len(generator.SEEDS)) % len(generator.SHAPES)
            cases.append(("random-%08x-%04d" % (seed, i),
                          generator.SHAPES[shape](rngs[seed])))
        for name, text in cases:
            try:
                run = subprocess.run(
                    [str(binary), "-m", str(model), "--stdin", "--ids", "--no-bos", "--no-escape"],
                    input=text.encode("utf-8"), stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL, check=True)
            except subprocess.CalledProcessError:
                if alias != "whitespace":
                    raise
                reference_failures.append((name, text))
                continue
            vectors = re.findall(r"\[(.*?)\]", run.stdout.decode("utf-8", "replace"), re.S)
            if not vectors:
                raise RuntimeError("reference emitted no IDs for " + alias + "/" + name)
            ids = [int(x) for x in vectors[-1].split(",") if x.strip()]
            cps = " ".join("#x%x" % ord(c) for c in text)
            records.append("(%s %s (%s) (%s))" %
                           (json.dumps(str(model)), json.dumps(name), cps,
                            " ".join(map(str, ids))))
        text = "a"
        run = subprocess.run(
            [str(binary), "-m", str(model), "--stdin", "--ids", "--no-escape"],
            input=text.encode("utf-8"), stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, check=True)
        vectors = re.findall(r"\[(.*?)\]", run.stdout.decode("utf-8", "replace"), re.S)
        if not vectors:
            raise RuntimeError("reference emitted no default-add IDs for " + alias)
        ids = [int(x) for x in vectors[-1].split(",") if x.strip()]
        records.append('(%s "default-add-special" (#x61) (%s) t)' %
                       (json.dumps(str(model)), " ".join(map(str, ids))))
    for case_index in range(0 if default_only else 53):
        seed = generator.SEEDS[case_index % len(generator.SEEDS)]
        round_index = case_index // len(generator.SEEDS)
        shape = case_index % len(generator.SHAPES)
        rng = generator.random.Random(
            seed ^ 0x9E3779B1 ^ (round_index * 0xD1B54A32D192ED03))
        text = generator.SHAPES[shape](rng)
        name = "random-00-%d" % case_index
        run = subprocess.run(
            [str(binary), "-m", str(nomic), "--stdin", "--ids", "--no-bos", "--no-escape"],
            input=text.encode("utf-8"), stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, check=True)
        vectors = re.findall(r"\[(.*?)\]", run.stdout.decode("utf-8", "replace"), re.S)
        if not vectors:
            raise RuntimeError("reference emitted no IDs for Nomic/" + name)
        ids = [int(x) for x in vectors[-1].split(",") if x.strip()]
        cps = " ".join("#x%x" % ord(c) for c in text)
        records.append("(%s %s (%s) (%s))" %
                       (json.dumps(str(nomic)), json.dumps(name), cps,
                        " ".join(map(str, ids))))
    output.write_text("; generated by test/llm-tokenizer-pre-fixtures.py\n"
                      "; source: llama.cpp b13726 llama-tokenize\n(%s)\n" %
                      "\n ".join(records), encoding="utf-8")
    print("pre-alias and UGM cases=%d aliases=%d fixture_bytes=%d" %
          (len(records), len(aliases), output.stat().st_size))
    for name, text in reference_failures:
        print("reference-abort whitespace/%s" % name)


if __name__ == "__main__":
    main()
