#!/usr/bin/env python3
"""Create metadata variants and broad byte-safe cases for the b13726 oracle."""
import glob
import os
import random
import re
import struct
import sys
from pathlib import Path

seed, outdir, nvar, ncase = int(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
root = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref"))
rnd = random.Random(seed)
outdir.mkdir(parents=True, exist_ok=True)


def parse(raw):
    nt, nk = struct.unpack_from("<QQ", raw, 8)
    p = 24
    kv = []
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1,
             10: 8, 11: 8, 12: 8}

    def skip(kind, at):
        if kind == 8:
            return at + 8 + struct.unpack_from("<Q", raw, at)[0]
        if kind == 9:
            elem, count = struct.unpack_from("<IQ", raw, at)
            at += 12
            if elem in sizes:
                return at + count * sizes[elem]
            for _ in range(count):
                at = skip(elem, at)
            return at
        return at + sizes[kind]

    for _ in range(nk):
        start = p
        length = struct.unpack_from("<Q", raw, p)[0]
        key = raw[p + 8:p + 8 + length].decode()
        p += 8 + length
        kind = struct.unpack_from("<I", raw, p)[0]
        value_at = p + 4
        end = skip(kind, value_at)
        kv.append((key, kind, value_at, end, start))
        p = end
    return nt, kv


def token_data(raw, kv):
    data = {key: (kind, start, end) for key, kind, start, end, _ in kv}
    _, start, _ = data["tokenizer.ggml.tokens"]
    count = struct.unpack_from("<Q", raw, start + 4)[0]
    at = start + 12
    tokens = []
    for _ in range(count):
        length = struct.unpack_from("<Q", raw, at)[0]
        tokens.append(raw[at + 8:at + 8 + length])
        at += 8 + length
    token_types = [1] * count
    if "tokenizer.ggml.token_type" in data:
        _, start, _ = data["tokenizer.ggml.token_type"]
        token_types = list(struct.unpack_from("<%di" % count, raw, start + 12))
    return tokens, token_types


def gguf_string(text):
    data = text.encode()
    return struct.pack("<Q", len(data)) + data


def build(raw, kv, overrides):
    data = b""
    count = 0
    for key, kind, start, end, whole_start in kv:
        if key in overrides:
            continue
        data += raw[whole_start:end]
        count += 1
    for key, value in overrides.items():
        if value is None:
            continue
        data += gguf_string(key)
        if isinstance(value, bool):
            data += struct.pack("<IB", 7, value)
        else:
            data += struct.pack("<I", 8) + gguf_string(value)
        count += 1
    return raw[:8] + struct.pack("<QQ", 0, count) + data


source = (root / "src/src/llama-vocab.cpp").read_text()
pres = sorted(set(re.findall(r'tokenizer_pre == "([^"]*)"', source)))
bases = sorted(glob.glob(str(root / "src/models/ggml-vocab-*.gguf")))
pre_matrix = os.environ.get("LLM_TOKENIZER_PRE_MATRIX") == "1"
bool_matrix = os.environ.get("LLM_TOKENIZER_BOOL_MATRIX") == "1"
regex_grid = os.environ.get("LLM_TOKENIZER_REGEX_GRID") == "1"
if regex_grid:
    qwen = next((base for base in bases
                 if Path(base).name == "ggml-vocab-qwen2.gguf"), None)
    if qwen is None:
        raise RuntimeError("regex grid needs the Qwen2 vocabulary")
    only_pre = os.environ.get("LLM_TOKENIZER_REGEX_GRID_PRE")
    grid_pres = sorted(set(["default", *pres]))
    if only_pre:
        grid_pres = [pre for pre in grid_pres if pre == only_pre]
        if not grid_pres:
            raise RuntimeError("unknown regex-grid pre-tokenizer: " + only_pre)
    jobs = [(qwen, {"tokenizer.ggml.pre": pre}) for pre in grid_pres]
elif bool_matrix:
    only_base = os.environ.get("LLM_TOKENIZER_BOOL_MATRIX_BASE")
    if only_base:
        bases = [base for base in bases if Path(base).name == only_base]
        if not bases:
            raise RuntimeError("boolean matrix base not found: " + only_base)
    bool_names = (
        "add_bos_token", "add_eos_token", "add_sep_token", "add_space_prefix",
        "remove_extra_whitespaces", "clean_spaces", "escape_whitespaces",
        "treat_whitespace_as_suffix", "dna_auto_tags", "normalizer.nfc",
        "normalizer.lowercase",
        "normalizer.strip_accents",
    )
    jobs = []
    for base in bases:
        for name in bool_names:
            for value in (None, False, True):
                jobs.append((base, {"tokenizer.ggml." + name: value}))
elif pre_matrix:
    by_name = {Path(base).name: base for base in bases}
    matrix_bases = [by_name.get("ggml-vocab-qwen2.gguf"),
                    by_name.get("ggml-vocab-llama-bpe.gguf"),
                    by_name.get("ggml-vocab-gpt-2.gguf")]
    if any(base is None for base in matrix_bases):
        raise RuntimeError("pre-matrix needs Qwen2, Llama BPE, and GPT-2 vocabs")
    selected_pre = os.environ.get("LLM_TOKENIZER_PRE_MATRIX_PRE")
    if selected_pre:
        if selected_pre not in pres:
            raise RuntimeError("pre-matrix pre-tokenizer not found: " + selected_pre)
        pres = [selected_pre]
    selected_base = os.environ.get("LLM_TOKENIZER_PRE_MATRIX_BASE")
    if selected_base:
        if selected_base not in by_name:
            raise RuntimeError("pre-matrix base not found: " + selected_base)
        matrix_bases = [base for base in matrix_bases
                        if Path(base).name == selected_base]
    matrix_overrides = {}
    for item in os.environ.get("LLM_TOKENIZER_PRE_MATRIX_FLAGS", "").split(","):
        if not item:
            continue
        name, value = item.split("=", 1)
        if value not in ("0", "1"):
            raise RuntimeError("pre-matrix boolean must be 0 or 1: " + item)
        matrix_overrides["tokenizer.ggml." + name] = value == "1"
    jobs = [(base, {"tokenizer.ggml.pre": pre, **matrix_overrides})
            for base in matrix_bases for pre in pres]
    if not selected_pre and not selected_base:
        flag_names = ("add_bos_token", "add_eos_token", "add_sep_token", "add_space_prefix")
        for filename in ("ggml-vocab-phi-3.gguf", "ggml-vocab-llama-spm.gguf"):
            base = by_name.get(filename)
            if base is None:
                raise RuntimeError("pre-matrix needs " + filename)
            for mask in range(1 << len(flag_names)):
                overrides = {"tokenizer.ggml." + name: bool(mask & (1 << bit))
                             for bit, name in enumerate(flag_names)}
                jobs.append((base, overrides))
else:
    jobs = [(base, {}) for base in bases]
    bpe = [base for base in bases if re.search(r"gpt-2|llama-bpe|qwen2", base)]
    if not bpe:
        raise RuntimeError("no GPT-2, Llama BPE, or Qwen2 vocab files found")
    for i in range(nvar):
        if i % 4 == 3:
            base, overrides = rnd.choice(bases), {}
        else:
            base = rnd.choice(bpe)
            overrides = {"tokenizer.ggml.pre": rnd.choice(pres)}
        for flag in ("add_bos_token", "add_eos_token", "add_sep_token",
                     "add_space_prefix", "remove_extra_whitespaces"):
            if rnd.random() < 0.35:
                overrides["tokenizer.ggml." + flag] = bool(rnd.randrange(2))
        jobs.append((base, overrides))

ranges = [(0x20, 0x7e), (0xa0, 0x24f), (0x300, 0x36f), (0x370, 0x5ff),
          (0x600, 0x6ff), (0x900, 0x97f), (0xe00, 0xe7f), (0x1100, 0x11ff),
          (0x1e00, 0x1fff), (0x2000, 0x206f), (0x2070, 0x27bf),
          (0x3000, 0x30ff), (0x4e00, 0x9fff), (0xac00, 0xd7a3),
          (0xff00, 0xffef), (0x1f300, 0x1faff), (0x1d400, 0x1d7ff),
          (0x20000, 0x20100), (0, 0x1f), (0x7f, 0x9f)]
words = ("the The hello World don't I'm we'll YOU'RE it's 'S 'll 're ’s "
         "123 1234567 3.14 1,000,000 foo_bar camelCase HTTPServer "
         "http://a.b/c?d=e&f=1 user@host.com <b> </b> [INST] ``` #include "
         "int main() { } \\n \\\\ == != -> => ... !!! ??? été naïve 你好 世界 "
         "こんにちは カター 한국어 Привет مرحبا 😀 👨‍👩‍👧 ▁ ▁a \ufeff \u00a0 "
         "\u200b ß İ ǅ ฅำ ٠١٢ ½ Ⅷ 〇").split()
whitespace = [" ", "  ", "   ", "\n", "\n\n", "\t", "\r\n", "\r",
              " \n", "\n ", "    ", "\u3000", "\u00a0", "\v", "\f",
              "\u2028", "\u0085"]
regex_regressions = {
    "bilge": [
        (0, 0, "69742773"),  # bilge does not use llama3's contraction pass
    ],
    "cohere2moe": [
        (1, 0, "db98277265efbd9fefbe82efbdaa594f55275245e0a4bce0a5a6e0a48320202020c2a0c2a0c2a0c2a0c2a00a200a20e186aae1859b697427730a20c2a068656c6c6fe187a8e186935b494e53545d"),
        (1, 0, "6d61696e282920202020203530393031313137e292965b5041443135313837355d646f6e27742121210b0b0b5b5041443135313734315d5b5041443135313636315dc39bc3abc5a6c4b90a200a200a200a200a205b5041443135313637375de38080"),
        (0, 0, "244e2e7269742773200a200a5c6e5b504144313531383832f09f8c96e285a7e0b881e0b8b320203d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d202020202020202020e288a4e284abc285c285353335d8a0dba50a2034313231363539343535350a0ac2a0e1b88ae1bf82e1b8aee4b896e7958c2d3e2020e38087202020202020202020200af09f9880ed959ceab5adec96b4"),
    ],
    "spark2_5": [
        (0, 0, "0a0ad496d483d1b2200a200a5f5f5f5f5f5f5f5f5f5f5f5f5f5f5f5f5f5f5f5f5f5f5f5f5f5f5f5f5f5f5f5f5f5f5f5f"),
        (0, 0, "0c0a20efbeb2efbcb3efbfa55b5041443135313930315b5041443135313639315d36323530303439343035375b5041443135313835396e61c3af7665"),
    ],
    "tiny_aya": [
        (1, 0, "3c7c72657365727665645f7370656369616c5f746f6b656e5f3133397c3e2020e285a7"),
    ],
    "kimi-k2": [
        (0, 1, "e0b881e0b8b3213d36373137"),
        (0, 0, "d985d8b1d8add8a8d8a73831323831353035363235"),
        (1, 1, "34323239333137333835393d3edbb9da980a200a20202020"),
        (0, 1, "31353733323134323933372753eb8884ebb49cebba81eab796"),
        (0, 0, "63616d656c43617365343134303437392e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2ee0b98c27530d0ae6b4ac0d"),
    ],
    "afmoe": [
        (0, 0, "e38395e382a0"),
    ],
    "flint": [
        (1, 0, "6d61696e2829ccafcca43d3e5b5041443135313834395defbcbfefbf9eefbeaf3130e29dabe38193e38293e381abe381a1e381af7de29681613431e38080e38080c280c280c29cc28c666f6f5f6261725468652020200c594f552752450c5c5c200a200ae280a82d3ee29498e29da3e285a75b5041443135313739345d5b5041443135313837345defbbbf5b5041443135313731355defbe89efbcb1efbda9efbf92"),
        (1, 1, "e282f0a081b4d985d8b1d8add8a8d8a74141410a200a203538343033393930d985d8b1d8add8a8d8a70a0ae382abe382bfe383bc2020205c6e3c7c72657365727665645f7370656369616c5f746f6b656e5f3136397c3ee280a8e280a8e280a8e280a8e280a8e0a58be0a582e0a4b13c7c72657365727665645f7370656369616c5f746f6b656e5f3139387c3e3d3e393934333036365468650a200a200a200a200a20414141414141414141414141414141414141414141414141414141e2808b3c7c72657365727665645f7370656369616c5f746f6b656e5f3134377ce185b6e18784e1848fe184ac092e2e2ee280a8e28099737fc280c2966974277330303030303030303030f0a08085f0a083adf0a081aaf0a0808de08080"),
    ],
    "k2-horizon": [
        (0, 0, "f09f9590f09f9b95cd9dcd98ccadcd95276c6c48545450536572766572"),
        (1, 0, "20776f7264"),
    ],
    "zonos3": [
        (0, 1, "d985d8b1d8add8a8d8a75b5041443135313730325d3132333435363720c29fc785c39fceac313133332020646f6e27740a20e1868ae184a55b5041443135313731365dc2bd"),
        (0, 1, "e0a5b50d0d0c565b5041443135313838355de38080e3808039383137303630393934313438332e3134e29681615b5041443135313930355de29e92e29bb15b5041443135313833375d5b5041443135313738355de280a8e280a8e280a8e280a8e280a8e280a8e280a8e280a8e280a8e280a8e280a85b5041443135313838335d2e2e2e2e2e2e2e2e2e2e2e2e2e2e5c6ec4b0f09d94963c2f623e20f09d9d85f09d9c91f09d9fbff09d9f995b5041443135313636330d0ae38193e38293e381abe381a1e381aff0a080a7"),
    ],
}


def text(specials):
    out = []
    for _ in range(rnd.choice([1, 2, 3, 5, 8, 15, 30])):
        choice = rnd.random()
        if choice < 0.33:
            out.append(rnd.choice(words))
        elif choice < 0.55:
            out.append(rnd.choice(whitespace) * rnd.choice([1, 1, 1, 2, 5]))
        elif choice < 0.75:
            lo, hi = rnd.choice(ranges)
            out.append("".join(chr(rnd.randint(lo, hi)) for _ in range(rnd.randint(1, 4))))
        elif choice < 0.88 and specials:
            spelling = rnd.choice(specials)
            out.append(spelling if rnd.random() < 0.8 else spelling[:-1])
        elif choice < 0.94:
            out.append(rnd.choice("aA0 .!-=\n") * rnd.randint(2, 40))
        else:
            out.append(str(rnd.randint(0, 10 ** rnd.randint(1, 12))))
    return "".join(ch for ch in "".join(out) if not 0xd800 <= ord(ch) < 0xe000)


for index, (base, overrides) in enumerate(jobs):
    raw = Path(base).read_bytes()
    _, kv = parse(raw)
    tokens, types = token_data(raw, kv)
    if (overrides.get("tokenizer.ggml.pre") == "soprano"
            and not any(kind == 2 for kind in types)):
        print("SKIP soprano without unknown token: " + os.path.basename(base))
        continue
    specials = [token.decode("utf-8", "ignore") for token, kind in zip(tokens, types)
                if kind in (2, 3, 4)][:400]
    specials = [spelling for spelling in specials if spelling]
    (outdir / (str(index) + ".gguf")).write_bytes(build(raw, kv, overrides))
    with (outdir / (str(index) + ".in")).open("w", encoding="ascii") as stream:
        for case_index in range(ncase):
            fixed_flags = None
            zonos3_shapes = (
                "\n \n \n \n \n D`Tm", "\n\n\n\n\n2807475你好",
                "    ∙▭⛓ⓥhello\n camelCase", "\n main()ค๔艛殇the",
                "                        \n \n ⁇a", "a \n\nword",
                "\r\n\nword", "😀 \n\n word", "======\n \n=====")
            spark_shapes = (" \n", " \na", " \nword", "  \nword",
                            " \n123", "\t\n", "\n\n...", "   \n𝔷",
                            "\r\n\r\na")
            pre_name = overrides.get("tokenizer.ggml.pre")
            regressions = regex_regressions.get(pre_name, ())
            if (os.environ.get("LLM_TOKENIZER_REGEX_GRID") != "1"
                    and case_index < len(regressions)):
                fixed_flags = regressions[case_index][:2]
                data = bytes.fromhex(regressions[case_index][2])
            elif (os.environ.get("LLM_TOKENIZER_REGEX_GRID") != "1"
                    and pre_name == "zonos3"
                    and case_index < len(zonos3_shapes)):
                data = zonos3_shapes[case_index].encode()
            elif (os.environ.get("LLM_TOKENIZER_REGEX_GRID") == "1"
                  and case_index < 20000):
                alphabet = " \n\r\t\u3000a1'.中"
                data = "".join(rnd.choice(alphabet)
                               for _ in range(rnd.randrange(7))).encode()
            elif os.environ.get("LLM_TOKENIZER_REGEX_GRID") == "1":
                long_shapes = (
                    " " * 512, "\n" * 512, "\r" * 512, "\t" * 512,
                    "\u3000" * 512, "a" * 512, "1" * 512,
                    (" \n\r\t\u3000a1'.中" * 64),
                    "a" + " " * 256 + "1", "1" + "\n" * 256 + "中",
                    "中" + "\u3000" * 256 + "a", "'" * 256 + "\r\n",
                )
                data = rnd.choice(long_shapes).encode()
            elif (overrides.get("tokenizer.ggml.pre") == "afmoe"
                    and case_index == 0):
                data = "1,000,000Ⅷ3.14".encode()
            elif (overrides.get("tokenizer.ggml.pre") == "spark2_5"
                  and case_index < len(spark_shapes)):
                data = spark_shapes[case_index].encode()
            elif case_index == 1:
                # Keep a whitespace-before-symbol boundary in every broad
                # reference matrix; this exposed a DeepSeek3 split mismatch.
                data = "\u3000\u3000\uffe9".encode()
            elif case_index in (2, 3, 4, 5, 6, 7):
                # The GPT-4o regex has both number and whitespace alternatives
                # in one pass. Exercise the whitespace backtracking boundary
                # against digits, letters, punctuation, and the end of input.
                text_shape = (" 652", "  652", "   652", "  word",
                              "   !", "    ")
                data = text_shape[case_index - 2].encode()
            elif case_index == 8:
                data = "word  1234567".encode()
            elif case_index == 9:
                data = "1234567٠١٢".encode()
            elif case_index == 10:
                data = (" " * 36 + "½").encode()
            elif case_index == 11:
                data = ("6" + " " * 10 + "9α").encode()
            elif case_index % 8 == 0:
                invalid = [b"\x80", b"\xc0\xaf", b"\xe0\x80\x80",
                           b"\xed\xa0\x80", b"\xf0\x80\x80\x80",
                           b"\xf4\x90\x80\x80", b"\xe2\x82",
                           b"\xf0\x9f\x92", b"\xe2\x28\xa1"]
                data = rnd.choice(invalid) + text(specials).encode() + rnd.choice(invalid)
            else:
                data = text(specials).encode().replace(b"\0", b"")
            add, parse_special = fixed_flags or (rnd.randrange(2), rnd.randrange(2))
            stream.write("%d %d %s\n" % (add, parse_special, data.hex()))
    description = {key.rsplit(".", 1)[-1]: value for key, value in overrides.items()}
    (outdir / (str(index) + ".desc")).write_text(
        os.path.basename(base) + " " + str(description), encoding="utf-8")

print("%d models %d pre-tokenizer names" % (len(jobs), len(pres)))
