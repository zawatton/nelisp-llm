#!/usr/bin/env python3
"""Generate the CLI option index from the pinned llama-cli reference."""

import argparse
import json
import os
import re
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REF = Path(os.environ["LLAMA_CLI_REF"])
COMMON_ARG_SOURCE = Path(os.environ["LLAMA_REF"]) / "common/arg.cpp"
GGML_HEADER = Path(os.environ["LLAMA_REF"]) / "ggml/include/ggml.h"
FLAG = re.compile(r"(?<!\S)(--?[A-Za-z0-9][A-Za-z0-9.-]*)")
PARAMETER_OVERRIDES = {
    "--threads": "cpuparams_n_threads",
    "--threads-batch": "cpuparams_batch_n_threads",
    "--ctx-size": "n_ctx",
    "--predict": "n_predict",
    "--batch-size": "n_batch",
    "--ubatch-size": "n_ubatch",
    "--fit-target": "fit_params_target",
    "--override-tensor": "tensor_buft_overrides",
    "--spec-draft-override-tensor": "speculative_draft_tensor_buft_overrides",
    "--override-kv": "kv_overrides",
    "--chat-template-kwargs": "default_template_kwargs",
    "--kv-offload": "no_kv_offload",
    "--no-host": "no_host",
    "--file": "prompt_file",
    "--binary-file": "prompt_file",
    "--cpu-mask": "cpuparams_cpumask",
    "--cpu-range": "cpuparams_cpumask",
    "--cpu-mask-batch": "cpuparams_batch_cpumask",
    "--cpu-range-batch": "cpuparams_batch_cpumask",
    "--spec-draft-cpu-mask": "speculative_draft_cpuparams_cpumask",
    "--spec-draft-cpu-range": "speculative_draft_cpuparams_cpumask",
    "--spec-draft-cpu-mask-batch": "speculative_draft_cpuparams_batch_cpumask",
}
INVERTED_BOOLEAN_OPTIONS = {"--kv-offload"}


def cpp_matching_delimiter(source, opening):
    """Return the close for a C++ delimiter, skipping comments and literals."""
    pairs = {"(": ")", "{": "}", "[": "]"}
    first = source[opening]
    if first not in pairs:
        raise ValueError("not a C++ opening delimiter")
    stack = [pairs[first]]
    quote = None
    escaped = line_comment = block_comment = False
    index = opening + 1
    while index < len(source):
        char = source[index]
        following = source[index + 1] if index + 1 < len(source) else ""
        if line_comment:
            if char == "\n":
                line_comment = False
        elif block_comment:
            if char == "*" and following == "/":
                block_comment = False
                index += 1
        elif quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
        elif char == "/" and following == "/":
            line_comment = True
            index += 1
        elif char == "/" and following == "*":
            block_comment = True
            index += 1
        elif char in "\"'":
            quote = char
        elif char in pairs:
            stack.append(pairs[char])
        elif char == stack[-1]:
            stack.pop()
            if not stack:
                return index
        index += 1
    raise ValueError("unclosed C++ delimiter")


def cpp_split_top_level(text):
    """Split a C++ argument list at commas outside nested expressions."""
    delimiters = {"(": ")", "{": "}", "[": "]"}
    stack = []
    quote = None
    escaped = line_comment = block_comment = False
    parts, start, index = [], 0, 0
    while index < len(text):
        char = text[index]
        following = text[index + 1] if index + 1 < len(text) else ""
        if line_comment:
            if char == "\n":
                line_comment = False
        elif block_comment:
            if char == "*" and following == "/":
                block_comment = False
                index += 1
        elif quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
        elif char == "/" and following == "/":
            line_comment = True
            index += 1
        elif char == "/" and following == "*":
            block_comment = True
            index += 1
        elif char in "\"'":
            quote = char
        elif char in delimiters:
            stack.append(delimiters[char])
        elif stack and char == stack[-1]:
            stack.pop()
        elif char == "," and not stack:
            parts.append(text[start:index].strip())
            start = index + 1
        index += 1
    parts.append(text[start:].strip())
    return parts


def cpp_without_comments(text):
    """Remove C++ comments while preserving all quoted literal contents."""
    result = []
    quote = None
    escaped = line_comment = block_comment = False
    index = 0
    while index < len(text):
        char = text[index]
        following = text[index + 1] if index + 1 < len(text) else ""
        if line_comment:
            if char == "\n":
                result.append(char)
                line_comment = False
        elif block_comment:
            if char == "*" and following == "/":
                block_comment = False
                index += 1
        elif quote:
            result.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
        elif char == "/" and following == "/":
            line_comment = True
            index += 1
        elif char == "/" and following == "*":
            block_comment = True
            index += 1
        elif char in "\"'":
            quote = char
            result.append(char)
        else:
            result.append(char)
        index += 1
    return "".join(result)


def cpp_string_literals(text):
    """Decode adjacent ordinary C++ string literals in TEXT."""
    literals = re.findall(r'"(?:\\.|[^"\\])*"', cpp_without_comments(text))
    return [json.loads(literal) for literal in literals]


def reference_source_options():
    """Read every add_opt(common_arg(...)) row and its source-owned flags."""
    source = COMMON_ARG_SOURCE.read_text(encoding="utf-8")
    aliases = {}
    for match in re.finditer(
            r"std::initializer_list<enum llama_example>\s+(\w+)\s*=\s*\{([^}]*)\}",
            source, re.S):
        aliases[match.group(1)] = re.findall(r"LLAMA_EXAMPLE_[A-Z0-9_]+", match.group(2))
    result = []
    common_text = COMMON_ARG_SOURCE.with_name("common.h").read_text(encoding="utf-8")

    def fields_for(struct_name):
        found = re.search(r"struct\s+" + re.escape(struct_name) +
                          r"\s*\{(.*?)\n\};", common_text, re.S)
        if not found:
            return {}
        return {name: field_type for field_type, name in re.findall(
            r"\b(bool|u?int(?:8|16|32|64)?_t|float|double|int)\s+"
            r"([A-Za-z_][A-Za-z0-9_]*)\b", found.group(1))}

    cpu_field_types = fields_for("common_cpu_params")
    sampling_field_types = fields_for("common_params_sampling")
    for found in re.finditer(r"add_opt\s*\(\s*common_arg\s*\(", source):
        start = found.end() - 1
        end = cpp_matching_delimiter(source, start)
        construct = source[start + 1:end]
        args = cpp_split_top_level(construct)
        if not args:
            continue
        names = cpp_string_literals(args[0])
        if not names:
            continue
        block_end = source.find("));", end)
        block_end = len(source) if block_end < 0 else block_end + 3
        block = source[found.start():block_end]
        lambda_match = re.search(r"\[[^\]]*\]\s*\(\s*common_params", construct)
        callback_body = ""
        argument_kind = "unknown"
        if lambda_match:
            paren = construct.find("(", lambda_match.start())
            signature_end = cpp_matching_delimiter(construct, paren)
            body_start = construct.find("{", signature_end)
            if body_start >= 0:
                body_end = cpp_matching_delimiter(construct, body_start)
                callback_body = construct[body_start + 1:body_end]
            parameters = cpp_split_top_level(construct[paren + 1:signature_end])
            parameters = [re.sub(r"/\*.*?\*/", "", item, flags=re.S).strip()
                          for item in parameters]
            if parameters and re.search(r"common_params\s*&", parameters[0]):
                values = parameters[1:]
                if not values:
                    argument_kind = "void"
                elif len(values) == 2 and all("std::string" in value for value in values):
                    argument_kind = "two-strings"
                elif len(values) == 1:
                    value = values[0]
                    if re.search(r"\bbool\b", value):
                        argument_kind = "bool"
                    elif re.search(r"\b(?:u?int(?:8|16|32|64)?_t|int)\b", value):
                        argument_kind = "int"
                    elif "std::string" in value:
                        argument_kind = "string"
        value_hint = None
        value_hint_2 = None
        hint_start = 2 if len(args) > 1 and args[1].lstrip().startswith("{") else 1
        if argument_kind in ("int", "string", "two-strings"):
            hints = cpp_string_literals(args[hint_start]) if len(args) > hint_start else []
            value_hint = hints[0] if hints else None
            if argument_kind == "two-strings" and len(args) > hint_start + 1:
                second = cpp_string_literals(args[hint_start + 1])
                value_hint_2 = second[0] if second else None
        source_examples = ["LLAMA_EXAMPLE_COMMON"]
        example_match = re.search(r"\.set_examples\s*\(\s*(\w+|\{[^}]*\})", block)
        if example_match:
            selection = example_match.group(1)
            source_examples = (aliases.get(selection, []) if not selection.startswith("{")
                               else re.findall(r"LLAMA_EXAMPLE_[A-Z0-9_]+", selection))
        excludes_match = re.search(r"\.set_excludes\s*\(\s*(\{[^}]*\})", block)
        excludes = (re.findall(r"LLAMA_EXAMPLE_[A-Z0-9_]+", excludes_match.group(1))
                    if excludes_match else [])
        env_match = re.search(r"\.set_env\s*\(\s*\"([^\"]+)\"", block)
        handler_errors = []
        for literal in re.findall(
                r"throw\s+std::(?:invalid_argument|runtime_error|out_of_range)\s*"
                r"\(\s*(\"(?:\\.|[^\"\\])*\")", cpp_without_comments(callback_body)):
            error_text = json.loads(literal)
            if "%" not in error_text:
                handler_errors.append(error_text)
        removed_match = re.search(
            r"\barg_removed\s*\(\s*(\"(?:\\.|[^\"\\])*\")",
            cpp_without_comments(callback_body))
        if removed_match:
            handler_errors.append("the argument has been removed. " +
                                  json.loads(removed_match.group(1)))
        constant_assignments = []
        for assignment in re.finditer(
                r"params\.([A-Za-z0-9_.]+)\s*=\s*(\"(?:\\.|[^\"\\])*\")",
                cpp_without_comments(callback_body)):
            constant_assignments.append((assignment.group(1).replace(".", "_"),
                                         json.loads(assignment.group(2))))
        side_effect_assignments = []
        for assignment in re.finditer(
                r"params\.([A-Za-z0-9_.]+)\s*=\s*(true|false|-?[0-9]+)\s*;",
                cpp_without_comments(callback_body)):
            path, literal = assignment.groups()
            value = (literal == "true" if literal in ("true", "false")
                     else int(literal))
            side_effect_assignments.append((path.replace(".", "_"), value))
        side_effect_groups = {}
        for path, value in side_effect_assignments:
            side_effect_groups.setdefault(path, set()).add(value)
        side_effect_assignments = [(path, value) for path, value in side_effect_assignments
                                   if len(side_effect_groups[path]) == 1]
        if 'params.default_template_kwargs["preserve_reasoning"]' in callback_body:
            side_effect_assignments.append(("default_template_kwargs", "preserve-reasoning"))
        # Keep the small, common callback transformations that assign a
        # second parameter.  They are source-derived so the Lisp table does
        # not silently omit effects when a C++ handler updates more than one
        # field.
        callback_effects = []
        if ('params.default_template_kwargs["enable_thinking"] = "true";' in callback_body and
                'params.default_template_kwargs["enable_thinking"] = "false";' in callback_body):
            callback_effects.append(("default_template_kwargs", "enable-thinking"))
        if ("params.server_tools = {\"all\"}" in callback_body and
                "params.ui_mcp_proxy = true" in callback_body):
            callback_effects = [effect for effect in callback_effects
                                if effect != ("server_tools", "clear")]
            callback_effects.extend((("server_tools", "agent-tools"),
                                     ("ui_mcp_proxy", "agent-proxy")))
        if argument_kind == "void" and "params.pooling_type = LLAMA_POOLING_TYPE_RANK" in callback_body:
            callback_effects.append(("pooling_type", "constant:4"))
        cleared_paths = re.findall(
            r"params\.([A-Za-z0-9_.]+)\.clear\s*\(\s*\)",
            cpp_without_comments(callback_body))
        appended_paths = set(re.findall(
            r"params\.([A-Za-z0-9_.]+)\.(?:emplace_back|push_back)\s*\(",
            cpp_without_comments(callback_body)))
        callback_effects.extend((path.replace(".", "_"), "clear")
                                for path in cleared_paths if path not in appended_paths
                                and not (path == "server_tools" and
                                         any(effect == ("server_tools", "agent-tools")
                                             for effect in callback_effects)))
        for assignment in re.finditer(
                r"params\.([A-Za-z0-9_.]+)\s*=\s*([^;]+);",
                cpp_without_comments(callback_body)):
            path, expression = assignment.groups()
            expression = expression.strip()
            if expression in ("value", "!value"):
                callback_effects.append((path.replace(".", "_"),
                                         "value"))
            elif re.fullmatch(
                    r"std::max\(params\.([A-Za-z0-9_.]+),\s*"
                    r"params\.([A-Za-z0-9_.]+)\)", expression):
                first, second = re.fullmatch(
                    r"std::max\(params\.([A-Za-z0-9_.]+),\s*"
                    r"params\.([A-Za-z0-9_.]+)\)", expression).groups()
                callback_effects.append((path.replace(".", "_"),
                                         "max:" + first.replace(".", "_") + ":" +
                                         second.replace(".", "_")))
            elif re.fullmatch(r"\(size_t\)\s*value\s*\*\s*1024\s*\*\s*1024",
                              expression):
                callback_effects.append((path.replace(".", "_"), "mib-to-bytes"))
            elif expression == "INT_MAX":
                callback_effects.append((path.replace(".", "_"), "constant:2147483647"))
            elif expression == "UINT32_MAX":
                callback_effects.append((path.replace(".", "_"), "zero-only:-1"))
            elif re.fullmatch(r"-?[0-9]+(?:\.[0-9]+)?[fF]?", expression):
                number = float(expression.rstrip("fF"))
                if expression.endswith(("f", "F")):
                    import struct
                    number = struct.unpack("f", struct.pack("f", number))[0]
                callback_effects.append((path.replace(".", "_"),
                                         "constant:" + repr(number)))
            elif re.fullmatch(r'"(?:\\.|[^"\\])*"', expression):
                callback_effects.append((path.replace(".", "_"),
                                         "constant-string:" + json.loads(expression)))
            elif re.fullmatch(r"[0-9]+\s*\*\s*params\.[A-Za-z0-9_.]+", expression):
                factor, field = re.fullmatch(
                    r"([0-9]+)\s*\*\s*params\.([A-Za-z0-9_.]+)", expression).groups()
                callback_effects.append((path.replace(".", "_"),
                                         "multiply:" + factor + ":" + field.replace(".", "_")))
        pushed_enums = re.findall(
            r"params\.([A-Za-z0-9_.]+)\.push_back\s*\(\s*"
            r"(COMMON_SPECULATIVE_TYPE_[A-Z0-9_]+)\s*\)",
            cpp_without_comments(callback_body))
        speculative_values = {
            "COMMON_SPECULATIVE_TYPE_NONE": 0,
            "COMMON_SPECULATIVE_TYPE_NGRAM_MOD": 11,
        }
        callback_effects.extend(
            (path.replace(".", "_"), "push-constant:" + str(speculative_values[enum]))
            for path, enum in pushed_enums if enum in speculative_values)
        callback_constants = {}
        for path, effect in callback_effects:
            if isinstance(effect, str) and effect.startswith("constant:"):
                callback_constants.setdefault(path, set()).add(effect)
        callback_effects = [(path, effect) for path, effect in callback_effects
                            if not (isinstance(effect, str) and effect.startswith("constant:")
                                    and len(callback_constants.get(path, ())) > 1)]
        callback_transform = None
        bool_fields = {name for name, field_type in cpu_field_types.items()
                       if field_type == "bool"}
        callback_paths = re.findall(
            r"params\.([A-Za-z0-9_.]+)\s*=",
            cpp_without_comments(callback_body))
        numeric_bool_target = (
            argument_kind == "int" or "std::stoul" in callback_body or
            "std::stoi" in callback_body) and any(
                len(path.split(".")) >= 2 and
                path.split(".")[-2] in ("cpuparams", "cpuparams_batch") and
                path.split(".")[-1] in bool_fields and
                re.search(r"params\." + re.escape(path) +
                          r"\s*=\s*(?:value\b|std::sto[ui]l\s*\()",
                          cpp_without_comments(callback_body))
                for path in callback_paths)
        if "LLAMA_SPLIT_MODE_" in callback_body:
            callback_transform = "split-mode"
        elif "LLAMA_ROPE_SCALING_TYPE_" in callback_body:
            callback_transform = "rope-scaling"
        elif "GGML_NUMA_STRATEGY_" in callback_body:
            callback_transform = "numa"
        elif "std::filesystem::absolute(value).string()" in callback_body:
            callback_transform = "absolute-path"
        elif argument_kind == "string" and "params.hostnames.clear()" in callback_body:
            callback_transform = "host-list"
        elif "params.server_tools = parse_csv_row(value)" in callback_body:
            callback_transform = "csv-list"
        elif ("parse_csv_row(value)" in callback_body
              and "if (!key.empty())" in callback_body):
            callback_transform = "csv-nonempty-list"
        elif argument_kind == "string" and "LLAMA_POOLING_TYPE_" in callback_body:
            callback_transform = "pooling"
        elif "common_reasoning_format_from_name" in callback_body:
            callback_transform = "reasoning-format"
        elif "LLAMA_LOAD_MODE_" in callback_body:
            callback_transform = "load-mode"
        elif "common_sampler_types_from_chars" in callback_body:
            callback_transform = "sampler-seq"
        elif "params.sampling.dry_sequence_breakers" in callback_body:
            callback_transform = "dry-sequence-breaker"
        elif "is_truthy(value)" in callback_body and "params.enable_reasoning" in callback_body:
            callback_transform = "reasoning-toggle"
        elif "is_truthy(value)" in callback_body and "params.use_color" in callback_body:
            callback_transform = "truthy-auto-bool"
        elif "is_truthy(value)" in callback_body and "params.flash_attn_type" in callback_body:
            callback_transform = "flash-attn"
        elif "is_truthy(value)" in callback_body and "params.fit_params" in callback_body:
            callback_transform = "truthy-bool"
        elif "common_speculative_types_from_names" in callback_body:
            callback_transform = "spec-types"
        elif "string_replace_all(val, \"-\", \"\")" in callback_body:
            callback_transform = "connect-code"
        elif "+= DIRECTORY_SEPARATOR" in callback_body:
            callback_transform = "directory-path"
        elif "params.n_gpu_layers" in callback_body and 'value == "auto"' in callback_body:
            callback_transform = "gpu-layers"
        elif "std::vector<double> rates" in callback_body:
            callback_transform = "float-list"
        elif (re.search(r"params\.rope_freq_scale\s*=\s*1\.0f\s*/\s*"
                        r"std::stof\(value\)", cpp_without_comments(callback_body))):
            callback_transform = "reciprocal-float"
        elif ("potential_base" in callback_body and
              re.search(r"potential_base\s*>=\s*1\.0f", callback_body) and
              re.search(r"params\.sampling\.dry_base\s*=\s*potential_base", callback_body)):
            callback_transform = "conditional-float-min-one"
        elif ("std::stoul" in callback_body and any(
                (path.split(".")[-2] in ("cpuparams", "cpuparams_batch") and
                 cpu_field_types.get(path.split(".")[-1]) == "uint32_t") or
                (path.split(".")[-2] == "sampling" and
                 sampling_field_types.get(path.split(".")[-1]) == "uint32_t")
                for path in callback_paths if len(path.split(".")) >= 2)):
            callback_transform = "uint32"
        elif numeric_bool_target:
            callback_transform = "numeric-bool"
        result.append({
            "names": names,
            "negated": cpp_string_literals(args[1]) if len(args) > 1 and args[1].lstrip().startswith("{") else [],
            "argument_kind": argument_kind,
            "value_hint": value_hint,
            "value_hint_2": value_hint_2,
            "constant_assignments": constant_assignments,
            "side_effect_assignments": side_effect_assignments,
            "callback_effects": callback_effects,
            "callback_transform": callback_transform,
            "handler_errors": handler_errors,
            "environment": env_match.group(1) if env_match else None,
            "examples": source_examples,
            "excludes": excludes,
            "sampling": bool(re.search(r"\.set_sampling\s*\(\s*\)", block)),
            "spec": bool(re.search(r"\.set_spec\s*\(\s*\)", block)),
            "preset_only": bool(re.search(r"\.set_preset_only\s*\(\s*\)", block)),
        })
    if not result:
        raise SystemExit("could not read add_opt rows from common/arg.cpp")
    return result


def reference_numeric_kinds():
    """Read numeric kinds and std conversion names from common/arg.cpp."""
    source = COMMON_ARG_SOURCE.read_text(encoding="utf-8")
    result = {}
    parsers = {}
    for match in re.finditer(r"add_opt\(common_arg\(", source):
        start = match.start()
        depth = 0
        quote = None
        escaped = False
        line_comment = block_comment = False
        end = None
        index = start
        while index < len(source):
            char = source[index]
            following = source[index + 1] if index + 1 < len(source) else ""
            if line_comment:
                if char == "\n":
                    line_comment = False
            elif block_comment:
                if char == "*" and following == "/":
                    block_comment = False
                    index += 1
            elif quote:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == quote:
                    quote = None
            elif char == "/" and following == "/":
                line_comment = True
                index += 1
            elif char == "/" and following == "*":
                block_comment = True
                index += 1
            elif char in "\"'":
                quote = char
            elif char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
                if depth == 0:
                    end = index + 1
                    break
            index += 1
        if end is None:
            raise SystemExit("unterminated common_arg option in common/arg.cpp")
        block = source[start:end]
        names_match = re.search(
            r"common_arg\s*\(\s*(?:(?://[^\n]*(?:\n|$)|/\*.*?\*/)\s*)*\{([^}]*)\}",
            block, re.S)
        if not names_match:
            continue
        names = re.findall(r'"(--?[A-Za-z0-9-]+)"', names_match.group(1))
        if re.search(r"std::stod\s*\(", block):
            kind = "double"
        elif re.search(r"std::stof\s*\(|,\s*float\s+", block):
            kind = "float"
        elif re.search(r"std::stoul\s*\(", block):
            kind = "unsigned"
        elif re.search(r"std::sto(?:i|ll)\s*\(|,\s*(?:unsigned\s+)?int\b", block):
            kind = "int"
        else:
            kind = None
        parser_names = re.findall(r"std::(stoi|stoul|stoull|stof|stod)\s*\(", block)
        parser = parser_names[0] if parser_names and len(set(parser_names)) == 1 else None
        for name in names:
            if kind:
                result[name] = kind
                if parser:
                    parsers[name] = parser
    return result, parsers


def reference_custom_validators():
    """Classify non-scalar conversions and explicit validation in arg handlers."""
    source = COMMON_ARG_SOURCE.read_text(encoding="utf-8")
    starts = [match.start() for match in re.finditer(r"add_opt\(common_arg\(", source)]
    result = {}
    for index, start in enumerate(starts):
        end = starts[index + 1] if index + 1 < len(starts) else len(source)
        block = source[start:end]
        names_match = re.search(
            r"common_arg\s*\(\s*(?:(?://[^\n]*(?:\n|$)|/\*.*?\*/)\s*)*\{([^}]*)\}",
            block, re.S)
        if not names_match:
            continue
        names = re.findall(r'"(--?[A-Za-z0-9-]+)"', names_match.group(1))
        validator = None
        if "params.batched_bench_output_jsonl = true" in block:
            validator = "csv-enum"
        elif "arg_removed(" in block:
            validator = "removed"
        elif (re.search(r"const std::string\s*&\s*start,\s*const std::string\s*&\s*end", block)
              and "std::stoi(start)" in block and "std::stoi(end)" in block):
            validator = "integer-pair"
        elif "string_split<int>(value, ',')" in block:
            validator = "int-list"
        elif "std::stod(" in block:
            if "string_split<std::string>(value, ',')" in block:
                validator = "strict-double-list"
            elif "length == -1.0" in block:
                validator = "strict-double-not-minus-one"
            else:
                validator = "strict-double"
        elif "std::isfinite(1.0f/" in block:
            validator = "positive-finite-reciprocal"
        elif "std::isfinite(" in block:
            validator = "finite"
        elif "std::stringstream ss(value)" in block and "std::stof(value_str)" in block:
            validator = "token-bias"
        elif "std::stof(split_arg[i])" in block:
            validator = "float-list"
        elif "std::stof(parts[1])" in block:
            validator = "scaled-csv"
        elif "string_parse_kv_override" in block:
            validator = "kv-override"
        elif "parse_tensor_buffer_overrides" in block:
            validator = "tensor-buffer"
        elif "parse_device_list(value)" in block:
            validator = "device-list"
        elif "std::ifstream file(item)" in block and "parse_csv_row(value)" in block:
            validator = "readable-file-list"
        elif "llama_supports_rpc()" in block:
            validator = "rpc-capability"
        elif "std::stoull(split_arg[i])" in block:
            validator = "unsigned-list"
        elif "common_speculative_types_from_names" in block:
            validator = "csv-enum"
        elif "common_reasoning_format_from_name(value)" in block:
            validator = "reasoning-format"
        elif 'string_ends_with(value, ".sock")' in block:
            validator = "service-sock"
        elif "fs_is_directory(" in block:
            validator = "directory"
        elif "val.size() != 40" in block and "connect code" in block:
            validator = "connect-code"
        elif (re.search(r"if\s*\(\s*value\s*==\s*0\s*\)", block) and
              "n_parallel" in block):
            validator = "server-parallel"
        elif "params.hostnames.empty()" in block:
            validator = "host-list"
        elif 'value == ""' in block and "GGML_NUMA_STRATEGY_DISTRIBUTE" in block:
            validator = "empty-enum"
        elif "is_truthy(value)" in block and "is_falsey(value)" in block:
            validator = ("truthy-auto" if "is_autoy(value)" in block
                         else "truthy-boolean")
        elif "json::parse(value)" in block:
            validator = ("json-schema-object" if "json_schema_to_grammar" in block
                         else "json")
        elif ("json::parse(schema)" in block
              and re.search(r"std::ifstream\s+\w+\s*\(\s*value\b", block)):
            validator = "json-file"
        elif (re.search(r"read_file\s*\(\s*value\s*\)", block)
              or re.search(r"std::ifstream\s+\w+\s*\(\s*value\b", block)):
            validator = "readable-file"
        if validator:
            for name in names:
                result[name] = validator
    return result


def reference_device_names(program):
    """Return non-CPU device names printed by the pinned reference build."""
    result = subprocess.run([str(program), "--list-devices"], check=False,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8")
    names = re.findall(r"^\s+([A-Za-z0-9_.-]+):", result.stdout, re.M)
    return ["none", *names]


def reference_builtin_chat_templates(help_text):
    """Read the compiled template names displayed by common/arg.cpp."""
    match = re.search(
        r"list of built-in templates:\s*(.*?)\n\s*--chat-template-file\b",
        help_text, re.S)
    if not match:
        raise SystemExit("could not extract built-in chat templates from reference help")
    return re.findall(r"[A-Za-z0-9_-]+", match.group(1))


def reference_tensor_buffer_types(program):
    """Ask the source handler for the buffer names compiled into its build."""
    result = subprocess.run(
        [str(program), "--override-tensor", "__codex__=__invalid__", "--help"],
        check=False, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8")
    match = re.search(r"Available buffer types:\n((?:  .*\n)+)", result.stdout)
    return re.findall(r"^  (\S+)\s*$", match.group(1), re.M) if match else []


def reference_rpc_supported(program):
    """Probe the reference's compile-time RPC guard without connecting."""
    result = subprocess.run([str(program), "--rpc", "", "--help"], check=False,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8")
    return "RPC not supported in this build" not in result.stdout


def reference_max_devices():
    """Read the b13726 implementation of llama_max_devices()."""
    source = (Path(os.environ["LLAMA_REF"]) / "src/llama.cpp").read_text(
        encoding="utf-8")
    match = re.search(r"size_t\s+llama_max_devices\s*\(\s*void\s*\)\s*\{\s*return\s+(\d+)\s*;", source)
    if not match:
        raise SystemExit("could not read llama_max_devices() from b13726 source")
    return int(match.group(1))


def reference_fit_target_default():
    """Read the default per-device margin from common_params in b13726."""
    source = (Path(os.environ["LLAMA_REF"]) / "common/common.h").read_text(
        encoding="utf-8")
    match = re.search(
        r"fit_params_target\s*=\s*std::vector<size_t>\(\s*llama_max_devices\(\)\s*,\s*([0-9\s*]+)\s*\)",
        source)
    if not match:
        raise SystemExit("could not read fit_params_target default from b13726")
    result = 1
    for factor in re.findall(r"\d+", match.group(1)):
        result *= int(factor)
    return result


def reference_value_transforms():
    """Read handler transformations that replace an input with file content."""
    source = COMMON_ARG_SOURCE.read_text(encoding="utf-8")
    starts = [match.start() for match in re.finditer(r"add_opt\(common_arg\(", source)]
    result = {}
    for index, start in enumerate(starts):
        block = source[start:starts[index + 1] if index + 1 < len(starts) else len(source)]
        names_match = re.search(
            r"common_arg\s*\(\s*(?:(?://[^\n]*(?:\n|$)|/\*.*?\*/)\s*)*\{([^}]*)\}",
            block, re.S)
        if not names_match:
            continue
        names = re.findall(r'"(--?[A-Za-z0-9-]+)"', names_match.group(1))
        if "params.batched_bench_output_jsonl = true" in block:
            for name in names:
                result[name] = "batched-output-format"
        elif "params.system_prompt = read_file(value)" in block:
            for name in names:
                result[name] = "system-prompt-file"
        elif 'params.default_template_kwargs[item.key()] = item.value().dump();' in block:
            for name in names:
                result[name] = "template-kwargs"
        elif ('params.default_template_kwargs["reasoning_effort"] = json(value).dump();' in block or
              'params.default_template_kwargs.erase("reasoning_effort");' in block):
            for name in names:
                result[name] = "template-reasoning-effort"
        elif ("params.devices = parse_device_list(value)" in block or
              "params.speculative.draft.devices = parse_device_list(value)" in block):
            for name in names:
                result[name] = "device-list"
        elif "params.mmproj_device  = devices.front()" in block:
            for name in names:
                result[name] = "mmproj-device"
        elif re.search(r"parse_tensor_buffer_overrides\(value,\s*params\.tensor_buft_overrides\)", block):
            for name in names:
                result[name] = "tensor-buffer-overrides"
        elif re.search(r"parse_tensor_buffer_overrides\(value,\s*params\.speculative\.draft\.tensor_buft_overrides\)", block):
            for name in names:
                result[name] = "tensor-buffer-overrides"
        elif re.search(r"string_parse_kv_override\(item\.c_str\(\),\s*params\.kv_overrides\)", block):
            for name in names:
                result[name] = "kv-overrides"
        elif "params.tensor_split[i] = std::stof(split_arg[i])" in block:
            for name in names:
                result[name] = "tensor-split"
        elif "params.fit_params_target[i] = std::stoull(split_arg[i])" in block:
            for name in names:
                result[name] = "fit-target"
        elif re.search(r"params\.lora_adapters\.push_back\(\{\s*parts\[0\],\s*std::stof\(parts\[1\]\)", block):
            for name in names:
                result[name] = "scaled-lora"
        elif re.search(r"params\.control_vectors\.push_back\(\{\s*std::stof\(parts\[1\]\),\s*parts\[0\]\s*\}\)", block):
            for name in names:
                result[name] = "scaled-control-vector"
        elif re.search(r"params\.lora_adapters\.push_back\(\{\s*item,\s*1\.0,", block):
            for name in names:
                result[name] = "lora-list"
        elif re.search(r"params\.control_vectors\.push_back\(\{\s*1\.0f,\s*item", block):
            for name in names:
                result[name] = "control-vector-list"
    return result


def reference_parameter_names():
    """Read single-field handler targets from the pinned common/arg.cpp."""
    source = COMMON_ARG_SOURCE.read_text(encoding="utf-8")
    result = {}
    for match in re.finditer(r"add_opt\(common_arg\(", source):
        start = match.start()
        depth = 0
        quote = None
        escaped = False
        line_comment = block_comment = False
        end = None
        index = start
        while index < len(source):
            char = source[index]
            following = source[index + 1] if index + 1 < len(source) else ""
            if line_comment:
                if char == "\n":
                    line_comment = False
            elif block_comment:
                if char == "*" and following == "/":
                    block_comment = False
                    index += 1
            elif quote:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == quote:
                    quote = None
            elif char == "/" and following == "/":
                line_comment = True
                index += 1
            elif char == "/" and following == "*":
                block_comment = True
                index += 1
            elif char in "\"'":
                quote = char
            elif char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
                if depth == 0:
                    end = index + 1
                    break
            index += 1
        if end is None:
            raise SystemExit("unterminated common_arg option in common/arg.cpp")
        block = source[start:end]
        names_match = re.search(
            r"common_arg\s*\(\s*(?:(?://[^\n]*(?:\n|$)|/\*.*?\*/)\s*)*\{([^}]*)\}",
            block, re.S)
        if not names_match:
            continue
        names = re.findall(r'"(--?[A-Za-z0-9-]+)"', names_match.group(1))
        if not re.search(r"\[\]\s*\(\s*common_params\s*&\s*params\b", block):
            continue
        targets = list(dict.fromkeys(
            path.replace(".", "_")
            for path in re.findall(
                r"\bparams\.([A-Za-z_][A-Za-z_0-9]*(?:\.[A-Za-z_][A-Za-z_0-9]*)*)\s*=",
                block)))
        # A few list options mutate nested common_params fields instead of
        # assigning them. Expose their flattened field as the plist key too.
        targets.extend(path.replace(".", "_") for path in re.findall(
            r"\bparams\.([A-Za-z_][A-Za-z_0-9]*(?:\.[A-Za-z_][A-Za-z_0-9]*)*)\.(?:emplace_back|push_back|clear|insert)\s*\(",
            block) if path.replace(".", "_") not in targets)
        targets.extend(path.replace(".", "_") for path in re.findall(
            r"parse_tensor_buffer_overrides\s*\(\s*value\s*,\s*params\.([A-Za-z_][A-Za-z_0-9]*(?:\.[A-Za-z_][A-Za-z_0-9]*)*)",
            block) if path.replace(".", "_") not in targets)
        targets.extend(path.replace(".", "_") for path in re.findall(
            r"string_parse_kv_override\s*\(\s*item\.c_str\(\)\s*,\s*params\.([A-Za-z_][A-Za-z_0-9]*(?:\.[A-Za-z_][A-Za-z_0-9]*)*)",
            block) if path.replace(".", "_") not in targets)
        targets.extend(path.replace(".", "_") for path in re.findall(
            r"\bparams\.([A-Za-z_][A-Za-z_0-9]*)\s*\[[^]]+\]\s*=", block)
                    if path.replace(".", "_") not in targets)
        if targets:
            for name in names:
                result[name] = tuple(targets)
    return result


def reference_unsigned_parameters():
    """Read unsigned scalar fields from common_params in the reference header."""
    source = (Path(os.environ["LLAMA_REF"]) / "common/common.h").read_text(
        encoding="utf-8")
    return set(re.findall(
        r"\b(?:size_t|uint64_t|uint32_t|unsigned\s+int|unsigned\s+long)\s+"
        r"([A-Za-z_][A-Za-z_0-9]*)\s*(?:=|;)", source))


def reference_appending_options(parameter_names):
    """Find options whose source handler appends into one parameter vector."""
    source = COMMON_ARG_SOURCE.read_text(encoding="utf-8")
    result = set()
    marker = "add_opt(common_arg("
    for name, parameters in parameter_names.items():
        if len(parameters) != 1:
            continue
        at = source.find('"' + name + '"')
        if at < 0:
            continue
        start = source.rfind(marker, 0, at)
        end = source.find(marker, at + len(name) + 2)
        block = source[start:end if end >= 0 else len(source)]
        if not re.search(
                r"\[\]\s*\(\s*common_params\s*&\s*params\s*,\s*const\s+std::string\s*&\s*value\b",
                block):
            continue
        appended = {path.replace(".", "_") for path in re.findall(
            r"\bparams\.([A-Za-z_][A-Za-z_0-9]*(?:\.[A-Za-z_][A-Za-z_0-9]*)*)\.(?:emplace_back|push_back|insert)\s*\(",
            block)}
        appended.update(path.replace(".", "_") for path in re.findall(
            r"parse_tensor_buffer_overrides\s*\(\s*value\s*,\s*params\.([A-Za-z_][A-Za-z_0-9]*(?:\.[A-Za-z_][A-Za-z_0-9]*)*)",
            block))
        appended.update(path.replace(".", "_") for path in re.findall(
            r"string_parse_kv_override\s*\(\s*item\.c_str\(\)\s*,\s*params\.([A-Za-z_][A-Za-z_0-9]*(?:\.[A-Za-z_][A-Za-z_0-9]*)*)",
            block))
        appended.update(path for path in re.findall(
            r"\bparams\.([A-Za-z_][A-Za-z_0-9]*)\s*\[[^]]+\]\s*=", block)
                        if path == "default_template_kwargs")
        cleared = {path.replace(".", "_") for path in re.findall(
            r"\bparams\.([A-Za-z_][A-Za-z_0-9]*(?:\.[A-Za-z_][A-Za-z_0-9]*)*)\.clear\s*\(",
            block)}
        if parameters[0] in appended and parameters[0] not in cleared:
            result.add(name)
    return result


def reference_value_ranges():
    """Read explicit numeric handler bounds from common/arg.cpp and ggml.h."""
    source = COMMON_ARG_SOURCE.read_text(encoding="utf-8")
    header = GGML_HEADER.read_text(encoding="utf-8")
    enum_match = re.search(r"enum\s+ggml_sched_priority\s*\{([^}]+)\}", header, re.S)
    if not enum_match:
        raise SystemExit("ggml_sched_priority enum missing from ggml.h")
    priorities = {}
    next_value = 0
    for name, explicit in re.findall(
            r"(GGML_SCHED_PRIO_[A-Z]+)\s*(?:=\s*(-?\d+))?", enum_match.group(1)):
        if explicit:
            next_value = int(explicit)
        priorities[name] = next_value
        next_value += 1
    result = {}
    option_starts = [match.start() for match in
                     re.finditer(r"add_opt\(common_arg\(", source)]
    for index, start in enumerate(option_starts):
        end = option_starts[index + 1] if index + 1 < len(option_starts) else len(source)
        block = source[start:end]
        names_match = re.search(
            r"common_arg\s*\(\s*(?:(?://[^\n]*(?:\n|$)|/\*.*?\*/)\s*)*\{([^}]*)\}",
            block, re.S)
        bound = re.search(
            r"\b(\w+)\s*<\s*(GGML_SCHED_PRIO_LOW)\s*\|\|\s*\1\s*>\s*(GGML_SCHED_PRIO_REALTIME)",
            block)
        forbidden = []
        if bound:
            low, high = priorities[bound.group(2)], priorities[bound.group(3)]
        else:
            disjunction = re.search(
                r"if\s*\(\s*value\s*==\s*(-?\d+)\s*\|\|\s*value\s*<\s*(-?\d+)\s*\)",
                block)
            if disjunction:
                low, high = int(disjunction.group(2)), None
                forbidden = [int(disjunction.group(1))]
            else:
                bound = re.search(
                    r"\b(\w+)\s*<\s*(-?\d+)\s*\|\|\s*\1\s*>\s*(-?\d+)",
                    block)
                if bound:
                    low, high = int(bound.group(2)), int(bound.group(3))
                else:
                    minimum = re.search(
                        r"if\s*\(\s*value\s*<\s*(-?\d+)\s*\)", block)
                    if not minimum:
                        continue
                    low, high = int(minimum.group(1)), None
        if names_match:
            for name in re.findall(r'"(--?[A-Za-z0-9-]+)"', names_match.group(1)):
                result[name] = (low, high, forbidden)
    return result


def reference_gguf_split_argument_kinds():
    """Read option arities from the b13726 gguf-split parser branches."""
    source = (DEFAULT_REF.parents[2] / "tools/gguf-split/gguf-split.cpp").read_text(
        encoding="utf-8")
    start = source.index("static void split_params_parse_ex")
    stop = source.index("// the operation is split if not specified", start)
    parser_body = source[start:stop]
    branch = re.compile(r"(?:if|else if)\s*\(([^{}]*\barg\s*==[^{}]*)\)\s*\{")
    matches = list(branch.finditer(parser_body))
    result = {}
    for index, match in enumerate(matches):
        names = re.findall(r'\barg\s*==\s*"([^"]+)"', match.group(1))
        end = matches[index + 1].start() if index + 1 < len(matches) else len(parser_body)
        body = parser_body[match.end():end]
        for name in names:
            result[name] = "++arg_idx" in body
    if not result:
        raise SystemExit("could not read gguf-split option arities from source")
    return result


def reference_llama_bench_options(device_names, tensor_buffer_types):
    """Read option fields and value handlers from llama-bench's parser."""
    source = (DEFAULT_REF.parents[2] / "tools/llama-bench/llama-bench.cpp").read_text(
        encoding="utf-8")
    start = source.index("static cmd_params parse_cmd_params")
    stop = source.index("static void", start + 32)
    parser_body = source[start:stop]
    common_source = (DEFAULT_REF.parents[2] / "common/arg.cpp").read_text(
        encoding="utf-8")
    branch = re.compile(r"(?:if|else if)\s*\(([^{}]*?\barg\s*==[^{}]*?)\)\s*\{")
    matches = list(branch.finditer(parser_body))
    if not matches:
        raise SystemExit("could not read llama-bench option branches from source")
    result = {}
    for index, match in enumerate(matches):
        names = re.findall(r'\barg\s*==\s*"([^"]+)"', match.group(1))
        end = matches[index + 1].start() if index + 1 < len(matches) else len(parser_body)
        body = parser_body[match.end():end]
        parameter_match = re.search(r"params\.([A-Za-z_][A-Za-z0-9_]*)", body)
        parameter = parameter_match.group(1) if parameter_match else "help"
        takes_value = "++i" in body
        if "parse_int_range" in body:
            validator = "bench-int-range-negative" if "allow_negative" in body else "bench-int-range"
            allowed = []
        elif "string_split<bool>" in body:
            validator, allowed = "bench-bool-csv", ["0", "1"]
        elif "common_parse_kv_cache_type" in body:
            validator = "bench-kv-type"
            declaration = common_source[:common_source.index("common_parse_kv_cache_type")]
            types = re.search(r"kv_cache_types\s*=\s*\{(.*?)\};", declaration, re.S)
            allowed = ([value.removeprefix("GGML_TYPE_").lower()
                        for value in re.findall(r"GGML_TYPE_[A-Z0-9_]+", types.group(1))]
                       if types else [])
        elif "is_truthy" in body or "is_falsey" in body or "is_autoy" in body:
            validator, allowed = "bench-truthy-auto", [
                "on", "enabled", "true", "1", "off", "disabled", "false", "0", "auto", "-1"]
        elif "output_format_from_str" in body:
            validator, allowed = "bench-output-format", ["none", "csv", "json", "jsonl", "md", "sql"]
        elif "parse_devices_arg" in body:
            validator, allowed = "device-list", ["auto", "none", *device_names]
        elif "p.size() != 2" in body and "std::stoi" in body:
            validator, allowed = "bench-pg", []
        elif "std::stoi" in body:
            validator, allowed = "bench-stoi", []
        elif "std::stoull" in body or "std::stoul" in body:
            validator, allowed = "bench-stoul", []
        elif "std::stof" in body:
            validator, allowed = "bench-stof", []
        elif "std::string value(argv[i])" in body:
            validator = "bench-enum"
            allowed = re.findall(r'\bvalue\s*==\s*"([^"]*)"', body)
        elif re.search(r'\b(?:m|v|type)\s*==\s*"', body):
            validator = "bench-enum"
            allowed = re.findall(r'\b(?:m|v|type)\s*==\s*"([^"]+)"', body)
        else:
            validator, allowed = None, []
        vector_string_params = {"model", "hf_repo", "hf_file", "cpu_mask"}
        if validator == "bench-bool-csv":
            value_transform = "bench-bool-list"
        elif parameter in vector_string_params and "string_split<std::string>" in body:
            value_transform = "bench-string-list"
        elif validator == "bench-enum" and "string_split<std::string>" in body:
            value_transform = "bench-enum-csv"
        elif validator == "bench-kv-type" and "string_split<std::string>" in body:
            value_transform = "bench-kv-type-csv"
        elif validator == "bench-output-format":
            value_transform = "bench-output-format"
        elif parameter == "numa" and validator == "bench-enum":
            value_transform = "bench-numa"
        elif validator == "bench-pg":
            value_transform = "bench-pg-pair"
        elif validator == "bench-stoul" and "string_split<std::string>" in body:
            value_transform = "bench-unsigned-csv"
        elif parameter == "tensor_split" and "params.tensor_split.push_back" in body:
            value_transform = "bench-tensor-split"
        elif parameter == "devices" and "parse_devices_arg(combo)" in body:
            value_transform = "bench-device-list"
        elif parameter == "tensor_buft_overrides" and "buft_list.find(buffer_type)" in body:
            validator, allowed = "tensor-buffer", tensor_buffer_types
            value_transform = "bench-tensor-buffer-overrides"
        elif "parse_int_range" in body:
            value_transform = ("bench-int-range-negative" if "allow_negative" in body
                               else "bench-int-range")
        else:
            value_transform = None
        append_values = bool(re.search(
            rf"params\.{re.escape(parameter)}\.(?:insert|push_back)\s*\(", body))
        row = {"names": names, "argument_kind": "string" if takes_value else "void",
               "takes_value": takes_value, "value_count": 1,
               "value_hint": "VALUE" if takes_value else None,
               "value_hint_2": None, "parameter": parameter,
               "validator": validator,
               "allowed_values": allowed, "local_parser": True,
               "value_range": None, "value_transform": value_transform,
               "append_values": append_values,
               "numeric_kind": ("int" if validator == "bench-stoi" else None),
               "constant_assignments": [],
               "environment": None, "examples": ["LLAMA_EXAMPLE_BENCH"],
               "excludes": [], "sampling": False, "spec": False,
               "preset_only": False}
        for name in names:
            result[name] = row
    return result


def reference_output(program, argument):
    result = subprocess.run([str(program), argument], check=False,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8")
    if result.returncode:
        raise SystemExit(f"reference {argument} exited {result.returncode}")
    # Help examples may embed argv[0]'s build directory. Keep fixtures portable
    # by retaining only the executable name in that one dynamic prefix.
    return result.stdout.replace(str(program.parent) + os.sep, "")


def completion_names(completion_text):
    for line in completion_text.splitlines():
        if line.lstrip().startswith('opts="'):
            value = line.split('"', 1)[1].rsplit('"', 1)[0]
            return value.split()
    raise SystemExit("reference bash completion contained no option list")


def options_from_help(help_text):
    options = []
    current = None
    for line in help_text.splitlines():
        stripped = line.lstrip()
        # Tool usage examples are indented command lines, not option declarations.
        if ((line.startswith("       ") and not line[:40].isspace())
                or stripped.startswith("usage:")
                or re.match(r"^llama-[A-Za-z0-9_-]+\s+-", stripped)):
            continue
        overflow = len(line) >= 40 and not line[:40].endswith(" ")
        field = line if overflow else line[:40]
        names = FLAG.findall(field)
        if names:
            if current:
                options.append(current)
            description = "" if overflow else line[40:].rstrip()
            syntax = field.strip()
            current = (names, syntax, description)
        elif current and len(line) >= 40 and line[:40].isspace():
            continuation = line[40:].rstrip()
            if continuation:
                current = (current[0], current[1],
                           current[2] + "\n" + continuation)
        elif current and (not line.strip() or line.startswith("-----")):
            options.append(current)
            current = None
    if current:
        options.append(current)
    if not options:
        raise SystemExit("reference help contained no option rows")
    return options


def lisp_string(value):
    return json.dumps(value, ensure_ascii=False)


def lisp_literal(value):
    """Encode a primitive source assignment as one Lisp literal."""
    if isinstance(value, bool):
        return "t" if value else "nil"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, str):
        return lisp_string(value)
    raise TypeError(f"unsupported generated Lisp literal: {type(value).__name__}")


def source_option_lisp_rows(source_options):
    """Format every common_arg declaration, preserving its source position."""
    rows = []
    for source_order, option in enumerate(source_options):
        names = " ".join(lisp_string(name) for name in option["names"])
        negated = " ".join(lisp_string(name) for name in option["negated"])
        examples = " ".join(":" + name.removeprefix("LLAMA_EXAMPLE_").lower()
                            for name in option["examples"])
        excludes = " ".join(":" + name.removeprefix("LLAMA_EXAMPLE_").lower()
                            for name in option["excludes"])
        environment = (lisp_string(option["environment"])
                       if option["environment"] else "nil")
        side_effects = " ".join(
            f"(:{key} . {lisp_literal(value)})"
            for key, value in option["side_effect_assignments"])
        rows.append(
            f"   (:source-order {source_order} :names ({names}) :negated ({negated}) "
            f":environment {environment} :argument-kind {lisp_string(option['argument_kind'])} "
            f":value-hint {lisp_string(option['value_hint']) if option['value_hint'] else 'nil'} "
            f":value-hint-2 {lisp_string(option['value_hint_2']) if option['value_hint_2'] else 'nil'} "
            f":constant-assignments ({' '.join(f'(:{key} . {lisp_string(value)})' for key, value in option['constant_assignments'])}) "
            f":side-effect-assignments ({side_effects}) "
            f":handler-errors ({' '.join(lisp_string(value) for value in option['handler_errors'])}) "
            f":examples ({examples}) :excludes ({excludes}) "
            f":sampling {'t' if option['sampling'] else 'nil'} "
            f":spec {'t' if option['spec'] else 'nil'} "
            f":preset-only {'t' if option['preset_only'] else 'nil'})")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref", type=Path,
                        default=Path(os.environ.get("LLAMA_CLI_REF", DEFAULT_REF)))
    parser.add_argument("--help-fixture", type=Path,
                        default=ROOT / "test/fixtures/llama-cli-help.txt")
    args = parser.parse_args()
    help_text = reference_output(args.ref, "--help")
    builtin_chat_templates = reference_builtin_chat_templates(help_text)
    version_text = reference_output(args.ref, "--version")
    completion_text = reference_output(args.ref, "--completion-bash")
    options = options_from_help(help_text)
    source_options = reference_source_options()
    source_rows = source_option_lisp_rows(source_options)
    gguf_split_arguments = reference_gguf_split_argument_kinds()
    source_candidates = {}
    for source_order, source_option in enumerate(source_options):
        key = frozenset(source_option["names"] + source_option["negated"])
        source_candidates.setdefault(key, []).append((source_order, source_option))
    numeric_kinds, numeric_parsers = reference_numeric_kinds()
    custom_validators = reference_custom_validators()
    device_names = reference_device_names(args.ref)
    tensor_buffer_types = reference_tensor_buffer_types(args.ref)
    llama_bench_options = reference_llama_bench_options(device_names, tensor_buffer_types)
    rpc_supported = reference_rpc_supported(args.ref)
    max_devices = reference_max_devices()
    value_transforms = reference_value_transforms()
    parameter_names = reference_parameter_names()
    unsigned_parameters = reference_unsigned_parameters()
    appending_options = reference_appending_options(parameter_names)
    appending_options.update(name for name, transform in value_transforms.items()
                             if transform in ("tensor-buffer-overrides", "kv-overrides"))
    value_ranges = reference_value_ranges()
    other_programs = ("llama-completion", "llama-perplexity", "llama-imatrix", "llama-bench",
                      "llama-gguf-split", "llama-batched-bench", "llama-server")
    program_names = {}
    program_help_rows = {"llama-cli": options}
    program_names["llama-cli"] = list(dict.fromkeys(
        name for names, _, _ in options for name in names))
    for program_name in other_programs:
        program = args.ref.with_name(program_name)
        program_help = reference_output(program, "--help")
        program_rows = options_from_help(program_help)
        program_help_rows[program_name] = program_rows
        program_names[program_name] = list(dict.fromkeys(
            name for names, _, _ in program_rows
            for name in names))
        (args.help_fixture.parent / f"{program_name}-help.txt").write_text(
            program_help, encoding="utf-8")
    completion_program = args.ref.with_name("llama-completion")
    completion_help = reference_output(completion_program, "--help")
    completion_version = reference_output(completion_program, "--version")
    completion_script = reference_output(completion_program, "--completion-bash")
    program_help_rows["llama-completion"] = options_from_help(completion_help)
    program_names["llama-completion"] = list(dict.fromkeys(
        name for names, _, _ in program_help_rows["llama-completion"] for name in names))
    (args.help_fixture.parent / "llama-completion-version.txt").write_text(
        completion_version, encoding="utf-8")
    (args.help_fixture.parent / "llama-completion-completion.bash").write_text(
        completion_script, encoding="utf-8")
    all_names = list(dict.fromkeys(name for names, _, _ in options for name in names))
    args.help_fixture.parent.mkdir(parents=True, exist_ok=True)
    args.help_fixture.write_text(help_text, encoding="utf-8")
    (args.help_fixture.parent / "llama-cli-version.txt").write_text(
        version_text, encoding="utf-8")
    (args.help_fixture.parent / "llama-cli-completion.bash").write_text(
        completion_text, encoding="utf-8")
    rows = []
    program_sets = {program: set(names) for program, names in program_names.items()}
    example_for_program = {
        "llama-cli": "LLAMA_EXAMPLE_CLI",
        "llama-completion": "LLAMA_EXAMPLE_COMPLETION",
        "llama-perplexity": "LLAMA_EXAMPLE_PERPLEXITY",
        "llama-imatrix": "LLAMA_EXAMPLE_IMATRIX",
        "llama-bench": "LLAMA_EXAMPLE_BENCH",
        "llama-gguf-split": "LLAMA_EXAMPLE_GGUF_SPLIT",
        "llama-batched-bench": "LLAMA_EXAMPLE_BATCHED_BENCH",
        "llama-server": "LLAMA_EXAMPLE_SERVER",
    }
    table_options = {}
    tool_option_order = len(source_options)
    for program, program_rows in program_help_rows.items():
        for names, syntax, description in program_rows:
            candidates = source_candidates.get(frozenset(names), [])
            if not candidates:
                name_set = set(names)
                candidates = [(order, option) for order, option in enumerate(source_options)
                              if name_set.issubset(set(option["names"] + option["negated"]))]
            example = example_for_program[program]
            if program == "llama-bench" and names:
                source_option = llama_bench_options.get(names[-1])
                if source_option is None:
                    raise SystemExit(f"llama-bench help option missing in parser source: {names}")
                source_order = tool_option_order
                tool_option_order += 1
            elif program == "llama-gguf-split" and names:
                arity = gguf_split_arguments.get(names[-1])
                if arity is None:
                    raise SystemExit(f"gguf-split help option missing in parser source: {names}")
                source_order = tool_option_order
                tool_option_order += 1
                source_option = {
                    "names": names, "negated": [],
                    "argument_kind": "string" if arity else "void",
                    "takes_value": arity, "value_count": 1,
                    "value_hint": "VALUE" if arity else None,
                    "value_hint_2": None, "constant_assignments": [],
                    "validator": ("gguf-size" if names[-1] == "--split-max-size" else None),
                    "local_parser": True,
                    "environment": None, "examples": [example_for_program[program]],
                    "excludes": [], "sampling": False, "spec": False,
                    "preset_only": False,
                }
            elif candidates:
                source_order, source_option = next(
                    ((order, row) for order, row in candidates
                     if example in row["examples"]),
                    next(((order, row) for order, row in candidates
                          if "LLAMA_EXAMPLE_COMMON" in row["examples"]),
                         next(((order, row) for order, row in candidates
                               if program == "llama-batched-bench"
                               and "LLAMA_EXAMPLE_BENCH" in row["examples"]),
                              candidates[0])))
            else:
                source_order = tool_option_order
                tool_option_order += 1
                source_option = {
                    "names": names, "negated": [], "argument_kind": "unknown",
                    "value_hint": None, "value_hint_2": None,
                    "constant_assignments": [],
                    "environment": None, "examples": [example], "excludes": [],
                    "sampling": False, "spec": False, "preset_only": False,
                }
            key = (source_order, tuple(names), syntax)
            if key in table_options:
                if program not in table_options[key]["programs"]:
                    table_options[key]["programs"].append(program)
            else:
                table_options[key] = {
                    "names": names, "syntax": syntax, "description": description,
                    "source_order": source_order, "source_option": source_option,
                    "programs": [program],
                }

    for table_option in sorted(table_options.values(), key=lambda item: item["source_order"]):
        names = table_option["names"]
        syntax = table_option["syntax"]
        description = table_option["description"]
        source_order = table_option["source_order"]
        source_option = table_option["source_option"]
        numeric_kind = (source_option.get("numeric_kind") if source_option.get("local_parser") else
                        next((numeric_kinds[name] for name in names
                              if name in numeric_kinds), None))
        numeric_parser = (source_option.get("numeric_parser") if source_option.get("local_parser") else
                          next((numeric_parsers[name] for name in names
                                if name in numeric_parsers), None))
        validator = (source_option.get("validator") if source_option.get("local_parser") else
                     next((custom_validators[name] for name in names
                           if name in custom_validators), None))
        if (validator == "server-parallel" and
                "llama-server" not in table_option["programs"]):
            validator = None
        value_transform = (source_option.get("value_transform") if source_option.get("local_parser") else
                           next((value_transforms[name] for name in names
                                 if name in value_transforms), None))
        value_transform = value_transform or source_option.get("callback_transform")
        if validator == "int-list":
            value_transform = "int-list"
        elif validator == "truthy-boolean":
            value_transform = "truthy-bool"
        if validator == "rpc-capability" and not rpc_supported:
            validator = "unsupported-rpc"
        names_lisp = " ".join(lisp_string(name) for name in names)
        environment = (lisp_string(source_option["environment"])
                       if source_option["environment"] else "nil")
        default_match = re.search(r"\(default:\s*([^)]*)\)", description, re.S)
        default_text = (" ".join(default_match.group(1).split())
                        if default_match else None)
        value_range_match = re.search(r"from ([0-9.]+) to ([0-9.]+)", description)
        handler_range = (source_option.get("value_range") if "value_range" in source_option else
                         next((value_ranges[name] for name in names
                               if name in value_ranges), None))
        value_range = (f"({handler_range[0]} . {handler_range[1]})"
                       if handler_range and handler_range[1] is not None else
                       f"({value_range_match.group(1)} . {value_range_match.group(2)})"
                       if value_range_match else "nil")
        value_min = (handler_range[0] if handler_range and
                     handler_range[1] is None else "nil")
        value_hint = syntax
        for name in sorted(names, key=len, reverse=True):
            value_hint = re.sub(r"(?<![A-Za-z0-9_-])" + re.escape(name)
                                + r"(?![A-Za-z0-9_-])", " ", value_hint)
        value_hint = re.sub(r"[ ,]+", " ", value_hint).strip()
        argument_kind = source_option["argument_kind"]
        if "takes_value" in source_option:
            value_hint = source_option["value_hint"] or ""
        elif source_option["argument_kind"] in ("void", "bool"):
            if value_hint:
                argument_kind = "string"
            else:
                value_hint = ""
        elif source_option["value_hint"]:
            value_hint = source_option["value_hint"]
            if source_option["value_hint_2"]:
                value_hint += " " + source_option["value_hint_2"]
        value_count = source_option.get("value_count")
        if value_count is None:
            value_count = (len(value_hint.split()) if " " in value_hint
                           and "," not in syntax and ":" not in syntax else 1)
        if source_option["argument_kind"] == "two-strings":
            value_count = 2
        positive = next((name for name in names
                         if name.startswith("--") and not name.startswith("--no-")), None)
        parameter_override = next((PARAMETER_OVERRIDES[name] for name in names
                                   if name in PARAMETER_OVERRIDES), None)
        handler_parameters = next((parameter_names[name] for name in names
                                   if name in parameter_names), ())
        handler_parameter = handler_parameters[0] if handler_parameters else None
        parameter_keys = (handler_parameters if value_count > 1
                          and len(handler_parameters) == value_count else ())
        append_values = source_option.get("append_values", any(
            name in appending_options for name in names))
        parameter = (source_option.get("parameter") or parameter_override or handler_parameter or
                     (positive or next((name for name in names
                                        if name.startswith("--no-")), names[0])
                      ).lstrip("-").removeprefix("no-").replace("-", "_"))
        unsigned_parameter = parameter in unsigned_parameters
        if (numeric_kind and (":" in value_hint or "," in value_hint
                              or " " in value_hint or value_hint.startswith("TOKEN_ID"))
                and validator != "integer-pair"):
            numeric_kind = None
        allowed_match = re.fullmatch(
            r"(?:[\[{]([A-Za-z][A-Za-z0-9_-]*(?:[| ][A-Za-z][A-Za-z0-9_-]*)+)[\]}]"
            r"|<0\|1>)", value_hint)
        allowed_values = (re.split(r"[| ]+", allowed_match.group(1))
                          if allowed_match and allowed_match.group(1)
                          else (["0", "1"] if value_hint == "<0|1>"
                                and not numeric_kind else []))
        if not allowed_values:
            comma_enum = re.fullmatch(
                r"[\[{]([A-Za-z][A-Za-z0-9_-]*(?:[,| ][A-Za-z][A-Za-z0-9_-]*)+)[\]}]",
                value_hint)
            if comma_enum:
                allowed_values = re.split(r"[,| ]+", comma_enum.group(1))
        if not allowed_values:
            listed = re.search(
                r"allowed values:\s*(.*?)(?:\n\s*\(|\n\(default|$)",
                description, re.S)
            if listed:
                allowed_values = re.findall(
                    r"[A-Za-z0-9_]+", listed.group(1))
        if not allowed_values:
            allowed_values = re.findall(
                r"(?:^|\n)-\s+([A-Za-z][A-Za-z0-9_-]*):", description)
        if "allowed_values" in source_option:
            allowed_values = source_option["allowed_values"]
        if validator == "csv-enum":
            allowed_values = re.findall(r"[A-Za-z0-9_-]+", value_hint)
        elif validator == "device-list":
            allowed_values = (source_option["allowed_values"]
                              if source_option.get("local_parser") else device_names)
        elif validator == "tensor-buffer":
            allowed_values = tensor_buffer_types
        elif validator == "empty-enum":
            allowed_values.append("")
        if validator == "truthy-auto":
            allowed_values.extend(["enabled", "disabled", "true", "false",
                                   "1", "0", "-1"])
        elif validator == "truthy-boolean":
            allowed_values.extend(["enabled", "disabled", "true", "false",
                                   "1", "0"])
        elif validator == "reasoning-format":
            allowed_values.append("auto")
        has_positive = any(name.startswith("--") and not name.startswith("--no-")
                           for name in names)
        negated = ([name for name in names
                    if name.startswith("--no-") or
                    (name.startswith("-n")
                     and any(x.startswith("--no-") for x in names))]
                   if has_positive else [])
        negated_lisp = " ".join(lisp_string(name) for name in negated)
        inverted = positive in INVERTED_BOOLEAN_OPTIONS
        if any("cpu-mask" in name for name in names) and not source_option.get("local_parser"):
            validator = "cpu-mask"
        parameter_keys_lisp = ("(" + " ".join(":" + key for key in parameter_keys) + ")"
                               if parameter_keys else "nil")
        side_effects_lisp = " ".join(
            f"(:{key} . {lisp_literal(value)})"
            for key, value in source_option.get("side_effect_assignments", []))
        callback_effects_lisp = " ".join(
            f"(:{key} . {lisp_string(effect)})"
            for key, effect in source_option.get("callback_effects", []))
        append_flag = ":append-values t " if append_values else ""
        programs = table_option["programs"]
        programs_lisp = "(" + " ".join(lisp_string(program) for program in programs) + ")"
        value_limit = (max_devices if validator == "unsigned-list" or
                       value_transform == "tensor-split" else "nil")
        rows.append(
            f"   (:names ({names_lisp}) :negated ({negated_lisp}) "
            f":source-order {source_order} :argument-kind {lisp_string(argument_kind)} "
            f":parameter :{parameter} :parameter-keys {parameter_keys_lisp} "
            f":unsigned-parameter {'t' if unsigned_parameter else 'nil'} "
            f"{append_flag}"
            f":constant-assignments ({' '.join(f'(:{key} . {lisp_string(value)})' for key, value in source_option['constant_assignments'])}) "
            f":side-effect-assignments ({side_effects_lisp}) "
            f":callback-effects ({callback_effects_lisp}) "
            f":handler-errors ({' '.join(lisp_string(value) for value in source_option.get('handler_errors', []))}) "
            f":programs {programs_lisp} "
            f":value-count {value_count} :syntax {lisp_string(syntax)} "
            f":local-parser {'t' if source_option.get('local_parser') else 'nil'} "
            f":value-hint {lisp_string(value_hint) if value_hint else 'nil'} "
            f":numeric-kind {lisp_string(numeric_kind) if numeric_kind else 'nil'} "
            f":numeric-parser {lisp_string(numeric_parser) if numeric_parser else 'nil'} "
            f":validator {lisp_string(validator) if validator else 'nil'} "
            f":value-transform {lisp_string(value_transform) if value_transform else 'nil'} "
            f":positive-value {'nil' if inverted or (positive and parameter.startswith('no_')) else 't'} "
            f":takes-value {'t' if source_option.get('takes_value', bool(value_hint)) else 'nil'} "
            f":program \"llama-cli\" :environment {environment} "
            f":default-text {lisp_string(default_text) if default_text is not None else 'nil'} "
            f":value-range {value_range} "
            f":value-min {value_min} "
            f":value-limit {value_limit} "
            f":value-forbidden ({' '.join(str(v) for v in handler_range[2]) if handler_range else ''}) "
            f":allowed-values ({' '.join(lisp_string(value) for value in allowed_values)}) "
            f":description {lisp_string(description)})")
    numeric_value_source = r'''(defun nl-llm-args--numeric-row-p (row)
  "Return non-nil when ROW's source handler converts a numeric value."
  (let ((hint (plist-get row :value-hint)))
    (or (plist-get row :numeric-kind)
        (and hint (or (member hint '("N" "F" "P" "<0|1>"))
                      (string-match-p "[0-9]\\.\\.\\." hint))))))

(defun nl-llm-args--cpu-range-error-detail (value)
  "Return the b13726 exception text for malformed CPU RANGE VALUE."
  (let ((dash (string-match "-" value)))
    (if (null dash) "invalid range"
      (let ((start (substring value 0 dash))
            (end (substring value (1+ dash))))
        (catch 'invalid
          (dolist (text (list start end))
            (unless (string-empty-p text)
              (unless (string-match "\\`[ \t]*\\([+-]?[0-9]+\\)" text)
                (throw 'invalid "stoull"))
              (let* ((literal (match-string 1 text))
                     (number (string-to-number literal))
                     (unsigned (if (< number 0)
                                   (mod number 18446744073709551616)
                                 number)))
                (when (> unsigned 18446744073709551615)
                  (throw 'invalid "stoull"))
                (when (>= unsigned 512)
                  (throw 'invalid "invalid range")))))
          "invalid range")))))

(defun nl-llm-args--json-parse-error-detail (value schema-p)
  "Format top-level JSON parse errors from VALUE like b13726 nlohmann JSON."
  (let ((parsed (condition-case error-data
                    (cons :ok (json-parse-string value))
                  (error (list :error (car error-data) (nth 3 error-data)))))
        (length (length value)))
    (if (eq (car parsed) :ok)
        (if (and schema-p (not (string-match-p "\\`[ \t\r\n]*{" value)))
            "JSON schema conversion failed:"
          nil)
      (let* ((kind (nth 1 parsed))
             (offset (or (nth 2 parsed) 0))
             (start (string-match "[^ \t\r\n]" value))
             (start (or start length))
             (token (and (< start length) (aref value start)))
             (read-end (min length (max 1 offset)))
             (column (if (and (eq kind 'json-trailing-content)
                              (> offset 0)
                              (= (aref value (1- offset)) ?-))
                         (1+ offset)
                       (if (eq kind 'json-end-of-file)
                           (1+ offset)
                         (max 1 offset))))
             (detail
              (cond
               ((= length 0)
                "attempting to parse an empty input; check that your input string or stream contains the expected JSON")
               ((= start length)
                "unexpected end of input; expected '[', '{', or a literal")
               ((eq kind 'json-trailing-content)
                (let ((ch (aref value (max 0 (1- offset)))))
                  (cond ((= ch ?,) "unexpected ','; expected end of input")
                        ((or (and (>= ch ?0) (<= ch ?9)) (= ch ?-))
                         "unexpected number literal; expected end of input")
                        ((= ch ?:)
                         "unexpected ':'; expected end of input")
                        ((= ch ?\") "unexpected string literal; expected end of input")
                        (t (format "invalid literal; last read: '%s'; expected end of input"
                                   (substring value start (min length offset)))))))
               ((and token (memq token '(?t ?f ?n)))
                (format "invalid literal; last read: '%s'"
                        (substring value start read-end)))
               ((and token (= token ?-))
                (format "invalid number; expected digit after '-'; last read: '%s'"
                        (substring value start read-end)))
               ((and token (or (= token ?-) (and (>= token ?0) (<= token ?9))))
                "invalid number")
               (t (format "invalid literal; last read: '%s'"
                          (substring value start (min length (1+ start))))))))
        (if (= length 0)
            "[json.exception.parse_error.101] parse error at line 1, column 1: attempting to parse an empty input; check that your input string or stream contains the expected JSON"
          (if (and token (> token 127))
            (let* ((prefix (encode-coding-string
                            (format "[json.exception.parse_error.101] parse error at line 1, column %d: syntax error while parsing value - invalid literal; last read: '"
                                    column)
                            'utf-8-unix t))
                   (first-byte (substring
                                (encode-coding-string (string token) 'utf-8-unix t)
                                0 1))
                   (suffix (encode-coding-string "'" 'utf-8-unix t)))
              (concat prefix first-byte suffix))
            (format "[json.exception.parse_error.101] parse error at line 1, column %d: syntax error while parsing value - %s"
                    column detail)))))))

(defun nl-llm-args--gguf-size-error (value)
  "Format the invalid unit error from gguf-split's byte-oriented parser."
  (let* ((bytes (encode-coding-string value 'utf-8-unix t))
         (last-byte (if (> (length bytes) 0)
                        (substring bytes -1)
                      ""))
         (prefix (encode-coding-string
                  "error: supported units are M (megabytes) or G (gigabytes), but got: "
                  'utf-8-unix t)))
    (concat (if (= (length bytes) 0) (substring prefix 0 -1) prefix)
            last-byte)))

(defun nl-llm-args--gguf-split-tensor-count (value)
  "Parse VALUE like the atoi call in b13726 gguf-split."
  (if (string-match "\\`[[:space:]]*\\([+-]?[0-9]+\\)" value)
      (let ((number (string-to-number (match-string 1 value))))
        (if (or (< number -2147483648) (> number 2147483647))
            (logand number #xffffffff)
          number))
    0))

(defun nl-llm-args--parse-gguf-split (arguments)
  "Parse the local gguf-split argv loop from b13726."
  (let ((remaining arguments)
        (operation "split")
        (mode "tensor")
        (n-bytes 0)
        (n-tensors 128)
        (no-first nil)
        (dry-run nil)
        (delete-splits nil)
        (invalid-parameter nil)
        (explicit-split nil)
        (explicit-size nil)
        (explicit-tensors nil)
        (help nil)
        (version nil))
    (while (and remaining (string-prefix-p "--" (car remaining))
                (not help) (not version) (not invalid-parameter))
      (let ((name (replace-regexp-in-string "_" "-" (pop remaining))))
        (cond
         ((equal name "--help") (setq help t))
         ((equal name "--version") (setq version t))
         ((equal name "--dry-run") (setq dry-run t))
         ((equal name "--no-tensor-first-split") (setq no-first t))
         ((equal name "--delete-splits") (setq delete-splits t))
         ((equal name "--merge")
          (when explicit-split
            (user-error "error: either --split or --merge can be specified, but not both"))
          (setq operation "merge"))
         ((equal name "--split")
          (when (equal operation "merge")
            (user-error "error: either --split or --merge can be specified, but not both"))
          (setq explicit-split t)
          (setq operation "split"))
         ((member name '("--split-max-tensors" "--split-max-size"))
          (if (null remaining)
              (setq invalid-parameter name)
            (let ((value (pop remaining)))
              (if (equal name "--split-max-tensors")
                  (progn
                    (when explicit-size
                      (user-error "error: either --split-max-tensors or --split-max-size can be specified, but not both"))
                    (setq explicit-tensors t)
                    (setq mode "tensor"
                          n-tensors (nl-llm-args--gguf-split-tensor-count value)))
                (when explicit-tensors
                  (user-error "error: either --split-max-tensors or --split-max-size can be specified, but not both"))
                (setq explicit-size t)
                (setq mode "size")
                (let* ((last (and (> (length value) 0) (aref value (1- (length value)))))
                       (multiplier (cond ((= (or last 0) ?M) 1000000)
                                         ((= (or last 0) ?G) 1000000000)
                                         (t nil)))
                       (number (if (string-match "^[[:space:]]*\\([+-]?[0-9]+\\)" value)
                                   (string-to-number (match-string 1 value))
                                 0)))
                  (unless multiplier
                    (user-error "%s" (nl-llm-args--gguf-size-error value)))
                  (when (<= number 0)
                    (user-error "error: size must be a positive value"))
                  (setq n-bytes (* number multiplier)))))))
         (t (user-error "error: unknown argument: %s" name)))))
    (cond
     (help (list :help t))
     (version (list :version t))
     (invalid-parameter
      (user-error "error: invalid parameter for argument: %s" invalid-parameter))
     ((/= (length remaining) 2)
      (user-error "error: bad arguments"))
     (t (list :operation operation :mode mode :n_bytes_split n-bytes
              :n_split_tensors n-tensors :input (car remaining)
              :output (cadr remaining) :no_tensor_first_split no-first
              :dry_run dry-run :delete_splits delete-splits)))))

(defun nl-llm-args--bench-error-detail (row value name)
  "Return the b13726 llama-bench parser error for ROW and VALUE."
  (let ((validator (plist-get row :validator))
        (parameter (plist-get row :parameter)))
    (cond
     ((member validator '("bench-int-range" "bench-int-range-negative"))
      (let ((remaining value)
            (overflow nil)
            (allow-negative (equal validator "bench-int-range-negative"))
            (range-regexp
             (if (equal validator "bench-int-range-negative")
                 "\\`\\(-?[0-9]+\\)\\(?:-\\([0-9]+\\)\\(?:[+*]\\([0-9]+\\)\\)?\\)?\\(?:,\\|\\'\\)"
               "\\`\\([0-9]+\\)\\(?:-\\([0-9]+\\)\\(?:[+*]\\([0-9]+\\)\\)?\\)?\\(?:,\\|\\'\\)")))
        (ignore allow-negative)
        (while (and (not overflow) (not (string-empty-p remaining))
                    (string-match range-regexp remaining))
          (dotimes (index 3)
            (let ((part (match-string (1+ index) remaining)))
              (when (and part
                         (or (> (string-to-number part) 2147483647)
                             (< (string-to-number part) -2147483648)))
                (setq overflow t))))
          (setq remaining (substring remaining (match-end 0))))
        (if overflow "error: stoi" "error: invalid range format")))
     ((equal validator "bench-stoi") "error: stoi")
     ((equal validator "bench-stoul")
      (if (eq parameter :fit_params_target) "error: stoull" "error: stoul"))
     ((equal validator "bench-stof") "error: stof")
     ((equal validator "bench-bool-csv")
      (let ((invalid (cl-find-if-not (lambda (item) (member item '("0" "1")))
                                     (split-string value "," nil))))
        (format "error: invalid value: \"%s\"" (or invalid value))))
     ((equal validator "device-list")
      (let* ((trimmed (string-trim value))
             (device-list (car (split-string trimmed "," nil)))
             (device (car (split-string (or device-list "") "/" nil))))
        (if (string-empty-p trimmed) "error: no devices specified"
          (if (member trimmed '("auto" "none"))
              (format "error: invalid parameter for argument: %s" name)
            (if (string-empty-p (or device ""))
                "error: invalid device specification"
              (format "error: invalid device: %s" (string-trim device)))))))
     (t (format "error: invalid parameter for argument: %s" name)))))

(defun nl-llm-args--reference-error-detail (row value message)
  "Translate parser MESSAGE for ROW and VALUE to its b13726 exception text."
  (let ((kind (plist-get row :numeric-kind))
        (validator (plist-get row :validator))
        (names (plist-get row :names)))
    (cond
     ((equal validator "unsigned-list") "stoull")
     ((equal validator "empty-enum") "invalid value")
     ((equal validator "tensor-buffer")
      (if (string-match-p "=" value) "unknown buffer type" "invalid value"))
     ((equal validator "scaled-csv")
      (if (equal (plist-get row :value-transform) "scaled-lora")
          "lora-scaled format: FNAME:SCALE"
        "control-vector-scaled format: FNAME:SCALE"))
     ((equal validator "token-bias") "invalid input format")
     ((equal validator "int-list")
      (let* ((items (split-string value "," nil))
             (items (if (and items (string-empty-p (car (last items))))
                        (butlast items) items))
             (bad (cl-find-if
                   (lambda (item)
                     (or (string-empty-p item)
                         (not (string-match "\\`[ \\t]*[+-]?[0-9]+" item))
                         (let ((number (string-to-number (match-string 0 item))))
                           (or (< number -2147483648) (> number 2147483647)))))
                   items)))
        (format "invalid value: \"%s\"" (or bad value))))
     ((equal validator "float-list") "stof")
     ((equal validator "strict-double-list")
      (if (cl-every #'nl-llm-args--stod-prefix-p
                    (split-string value "," nil))
          "invalid value"
        "stod"))
     ((and (equal validator "positive-finite-reciprocal")
           (or (string-match-p "Invalid positive value" message)
               (string-match-p "Non-finite value" message)))
      "error: repeat-penalty must be finite and greater than 0")
     ((equal validator "gguf-size")
      (nl-llm-args--gguf-size-error value))
     ((equal validator "service-sock") "--service-sock path must end with .sock")
     ((equal validator "directory")
      (if (string-empty-p value) "not a directory:"
        (concat "not a directory: " value)))
     ((equal validator "server-parallel")
      (if (condition-case nil
              (progn (nl-llm-args--number-value row value (car names)) t)
            (user-error nil))
          "error: invalid value for n_parallel"
        (or (plist-get row :numeric-parser) "stoi")))
     ((equal validator "host-list") "--host requires at least one address")
     ((equal validator "connect-code")
      (format "error: invalid connect code '%s', must be 40 characters" value))
     ((string-match "Cannot read file for .*: \\(.*\\)\\'" message)
      (let ((path (match-string 1 message)))
        (setq path (replace-regexp-in-string "\\`[‘’']+\\|[‘’']+\\'" "" path))
        (format "error: failed to open file '%s'" path)))
     ((string-match "Invalid device list for .*: \\(.*\\)\\'" message)
      (let* ((items (split-string value "," nil))
             (device (or (cl-find-if-not
                          (lambda (item)
                            (or (equal item "none")
                                (member item (plist-get row :allowed-values))))
                          items)
                         (match-string 1 message))))
        (if (string-empty-p device) "invalid device:"
          (format "invalid device: %s" device))))
     ((and (cl-some (lambda (name) (string-match-p "cpu-range" name)) names)
           (string-match-p "CPU range" message))
      (nl-llm-args--cpu-range-error-detail value))
     ((and (cl-some (lambda (name) (string-prefix-p "--cache-type" name)) names)
           (string-match-p "Invalid value" message))
      (if (string-empty-p value) "Unsupported cache type:"
        (format "Unsupported cache type: %s" value)))
     ((equal validator "removed")
      (if (and (equal kind "int")
               (condition-case nil
                   (progn (nl-llm-args--number-value row value (car names)) nil)
                 (user-error t)))
          (or (plist-get row :numeric-parser) "stoi")
        (or (car (plist-get row :handler-errors))
            (mapconcat #'identity
                       (cl-remove-if
                        (lambda (line) (string-prefix-p "(env:" line))
                        (split-string (plist-get row :description) "\n" t))
                       " "))))
     ((member "--spec-type" names)
      (let ((bad (cl-find-if-not (lambda (item) (member item (plist-get row :allowed-values)))
                                 (split-string value "," nil))))
        (if (or (string-empty-p value) (null bad) (string-empty-p bad))
            "unknown speculative type:"
          (format "unknown speculative type: %s" bad))))
     ((member "--spec-draft-sampling" names)
      "invalid value, must be one of: greedy, probabilistic")
     ((member "--spec-ngram-map-k-min-hits" names)
      (if (condition-case nil
              (let ((parse-row (copy-sequence row)))
                (dolist (key '(:value-min :value-range :value-forbidden :validator))
                  (setq parse-row (plist-put parse-row key nil)))
                (nl-llm-args--number-value parse-row value (car names))
                t)
            (user-error nil))
          "ngram min hits must be at least 1"
        "stoi"))
     ((member "--log-colors" names)
      (format "error: unknown value for --log-colors: '%s'" value))
     ((member "--color" names)
      (format "error: unknown value for --color: '%s'" value))
     ((equal validator "reasoning-format")
      (if (string-empty-p value) "Unknown reasoning format:"
        (format "Unknown reasoning format: %s" value)))
     ((equal validator "truthy-auto")
      (format "error: unknown value for %s: '%s'"
              (let ((parameter (plist-get row :parameter)))
                (cond ((eq parameter :flash_attn_type) "--flash-attn")
                      ((eq parameter :enable_reasoning) "--reasoning")
                      ((eq parameter :color) "--color")
                      ((eq parameter :log_colors) "--log-colors")
                      (t (car (last names))))) value))
     ((and (equal validator "truthy-boolean")
           (eq (plist-get row :parameter) :fit_params))
      (format "error: unknown value for --fit: '%s'" value))
     ((and (member "--repeat-last-n" names)
           (string-match-p "Invalid value" message))
      (format "error: invalid repeat-last-n = %s" value))
     ((and (member "--dry-penalty-last-n" names)
           (string-match-p "Invalid value" message))
      (format "error: invalid dry-penalty-last-n = %s" value))
     ((and (member "--frequency-penalty" names)
           (string-match-p "Non-finite value" message))
      "error: frequency-penalty must be finite")
     ((and (cl-some (lambda (name) (string-match-p "ngram" name)) names)
           (string-match-p "Invalid value" message)
           (cl-some (lambda (name) (string-match-p "min-hits" name)) names))
      "ngram min hits must be at least 1")
     ((and (string-match-p "Invalid value" message)
           (cl-some (lambda (name) (string-match-p "size-m" name)) names))
      "ngram size M must be between 1 and 1024 inclusive")
     ((and (string-match-p "Invalid value" message)
           (cl-some (lambda (name) (string-match-p "size-n" name)) names))
      "ngram size N must be between 1 and 1024 inclusive")
     ((and (string-match-p "Invalid value" message)
           (cl-some (lambda (name) (and (string-match-p "spec-ngram" name)
                                         (string-match-p "n-max" name))) names))
      "ngram n-max must be between 0 and 1024 inclusive")
     ((and (cl-some (lambda (name) (string-match-p "cpu-mask" name)) names)
           (string-match-p "CPU mask" message))
      "invalid cpumask")
     ((member validator '("json" "json-schema-object"))
      (or (nl-llm-args--json-parse-error-detail
           value (equal validator "json-schema-object"))
          message))
     ((equal validator "strict-double-not-minus-one")
      (cond
       ((and (nl-llm-args--strict-double-string-p value)
             (= (string-to-number value) -1.0))
        "invalid value")
       ((and (nl-llm-args--stod-prefix-p value)
             (not (nl-llm-args--strict-double-string-p value)))
        "invalid value")
       (t (or (plist-get row :numeric-parser) "stod"))))
     ((and (plist-get row :handler-errors)
           (not (string-match-p
                 "\\(?:Invalid numeric value\\|Float out of range\\|Float underflow\\|Integer out of range\\|Unsigned integer out of range\\)"
                 message)))
      (car (plist-get row :handler-errors)))
     ((plist-get row :numeric-parser) (plist-get row :numeric-parser))
     ((and (equal kind "float") (string-match-p "Invalid value" message))
      "invalid value")
     ((string-match-p "Invalid value" message) "invalid value")
     ((equal kind "int") "stoi")
     ((equal (plist-get row :value-hint) "<0|1>") "stoul")
     ((and (equal kind "unsigned")
           (string-match-p "[0-9]\\.\\.\\." (or (plist-get row :value-hint) "")))
      "stoul")
     ((equal kind "unsigned") "stoull")
     ((equal kind "float") "stof")
     ((equal kind "double") "stod")
     ((and (plist-get row :allowed-values)
           (string-match-p "Invalid value" message))
      "invalid value")
     (t message))))

(defun nl-llm-args--float32-round (number)
  "Round finite NUMBER to the nearest IEEE-754 binary32 value."
  (if (= number 0) number
    (let* ((magnitude (abs number))
           (step (if (< magnitude 1.1754943508222875e-38)
                     (expt 2.0 -149)
                   (expt 2.0 (- (floor (/ (log magnitude) (log 2.0))) 23))))
           (rounded (* (float (round (/ magnitude step))) step)))
      (if (< number 0) (- rounded) rounded))))

(defun nl-llm-args--hex-float-value (text)
  "Convert the hexadecimal floating prefix TEXT like `strtof'."
  (unless (string-match
           "\\`\\([+-]?\\)0[xX]\\([[:xdigit:]]*\\)\\(?:\\.\\([[:xdigit:]]*\\)\\)?\\(?:[pP]\\([+-]?[0-9]+\\)\\)?"
           text)
    (user-error "Invalid hexadecimal float: %s" text))
  (let* ((negative (equal (match-string 1 text) "-"))
         (whole (match-string 2 text))
         (fraction (or (match-string 3 text) ""))
         (exponent (or (string-to-number (or (match-string 4 text) "0")) 0))
         (mantissa (float (if (string-empty-p whole) 0
                            (string-to-number whole 16))))
         (scale 16.0))
    (when (and (string-empty-p whole) (string-empty-p fraction))
      (user-error "Invalid hexadecimal float: %s" text))
    (dotimes (index (length fraction))
      (setq mantissa (+ mantissa
                        (/ (float (string-to-number
                                   (char-to-string (aref fraction index)) 16))
                           scale))
            scale (* scale 16.0)))
    (let ((multiplier
           (condition-case nil (expt 2.0 exponent)
             (arith-error (if (< exponent 0) 0.0 1e999))))
          result)
      (setq result (* mantissa multiplier))
      (if negative (- result) result))))

(defun nl-llm-args--number-value (row value label)
  "Convert VALUE using the numeric parser kind read from common/arg.cpp."
  (let* ((hint (plist-get row :value-hint))
         (kind (or (plist-get row :numeric-kind)
                   (if (member hint '("F" "P")) "float" "int")))
         (float-p (member kind '("float" "double")))
         (binary32-p (equal kind "float"))
         (pattern (if float-p
                      (concat "\\`[[:space:]]*\\([+-]?\\(?:0[xX]\\(?:[[:xdigit:]]+\\(?:\\.[[:xdigit:]]*\\)?\\|\\.[[:xdigit:]]+\\)\\(?:[pP][+-]?[0-9]+\\)?\\|[0-9]+\\(?:\\.[0-9]*\\)?\\|\\.[0-9]+\\)\\(?:[eE][+-]?[0-9]+\\)?\\|[+-]?\\(?:inf\\(?:inity\\)?\\|nan\\(?:([^)]*)\\)?\\)\\)"
                             (if (equal kind "double") "[[:space:]]*\\'" ""))
                    "\\`[[:space:]]*\\([+-]?[0-9]+\\)")))
    (unless (let ((case-fold-search t)) (string-match pattern value))
      (user-error "Invalid numeric value for %s: %s" label value))
    (let* ((literal (match-string 1 value))
           (lower (downcase literal))
           (negative (string-prefix-p "-" lower))
           (raw-number (if (string-match-p "[xX]" literal)
                           (nl-llm-args--hex-float-value literal)
                         (string-to-number literal)))
           (number (cond
                    ((and float-p (string-match-p "nan" lower)) (log -1.0))
                    ((and float-p (string-match-p "inf" lower))
                     (string-to-number (if negative "-1e999" "1e999")))
                    ((and float-p (= raw-number 0) negative) -0.0)
                    ((equal kind "double") raw-number)
                    ((equal kind "unsigned")
                     (mod (string-to-number lower) 18446744073709551616))
                    (binary32-p (nl-llm-args--float32-round raw-number))
                    (t (string-to-number literal))))
           (range (plist-get row :value-range))
           (minimum (plist-get row :value-min))
           (validator (plist-get row :validator))
           (forbidden (plist-get row :value-forbidden)))
      (when (and (equal kind "unsigned")
                 (or (> raw-number 18446744073709551615)
                     (< raw-number -18446744073709551615)))
        (user-error "Unsigned integer out of range for %s: %s" label value))
      (when (and (equal kind "int")
                 (or (< number -2147483648) (> number 2147483647)))
        (user-error "Integer out of range for %s: %s" label value))
      (when (and binary32-p (not (string-match-p "inf" lower))
                 (> (abs number) 3.4028234663852886e38))
        (user-error "Float out of range for %s: %s" label value))
      (when (and binary32-p (not (string-match-p "inf\\|nan" lower))
                 (/= raw-number 0)
                 (< (abs raw-number) 1.1754943508222875e-38))
        (user-error "Float underflow for %s: %s" label value))
      (when (and (member validator '("finite" "positive-finite-reciprocal"))
                 (or (not (= number number))
                     (> (abs number) (if binary32-p 3.4028234663852886e38
                                       1.7976931348623157e308))))
        (user-error "Non-finite value for %s: %s" label value))
      (when (and (equal validator "positive-finite-reciprocal") (<= number 0))
        (user-error "Invalid positive value for %s: %s" label value))
      (when (and (equal validator "strict-double-not-minus-one") (= number -1.0))
        (user-error "Invalid value for %s: %s" label value))
      (when (and range (or (< number (car range)) (> number (cdr range))))
        (user-error "Invalid value for %s: %s" label value))
      (when (and minimum (< number minimum))
        (user-error "Invalid value for %s: %s" label value))
      (when (member number forbidden)
        (user-error "Invalid value for %s: %s" label value))
      (when (eq (plist-get row :parameter) :sampling_temp)
        (setq number (max number 0.0)))
      (if (and (plist-get row :unsigned-parameter) (integerp number))
          (mod number 18446744073709551616)
        number))))
'''.splitlines()
    value_check_source = r'''(defun nl-llm-args--stod-prefix-p (text)
  "Return non-nil when `std::stod' can consume a numeric prefix of TEXT."
  (let ((case-fold-search t))
    (string-match
     "[[:space:]]*[+-]?\\(?:0[xX]\\(?:[[:xdigit:]]+\\(?:\\.[[:xdigit:]]*\\)?\\|\\.[[:xdigit:]]+\\)\\(?:[pP][+-]?[0-9]+\\)?\\|[0-9]+\\(?:\\.[0-9]*\\)?\\|\\.[0-9]+\\)\\(?:[eE][+-]?[0-9]+\\)?\\|[[:space:]]*[+-]?\\(?:inf\\(?:inity\\)?\\|nan\\)"
     text)))

(defun nl-llm-args--strict-double-string-p (text)
  "Return non-nil when TEXT is a complete `std::stod' numeric string."
    (string-match-p
     "\\`[[:space:]]*\\(?:[+-]?\\(?:[0-9]+\\(?:\\.[0-9]*\\)?\\|\\.[0-9]+\\)\\(?:[eE][+-]?[0-9]+\\)?\\|[+-]?\\(?:inf\\(?:inity\\)?\\|nan\\)\\)[[:space:]]*\\'"
     text))

(defun nl-llm-args--csv-fields (line)
  "Parse one CSV LINE with quoted fields and escaped quotes."
  (let ((index 0) (length (length line)) quoted field fields)
    (while (< index length)
      (let ((char (aref line index)))
        (cond
         ((= char ?\")
          (cond
           (quoted
            (if (and (< (1+ index) length)
                     (= (aref line (1+ index)) ?\"))
                (progn (push ?\" field) (setq index (1+ index)))
              (setq quoted nil)))
           (field (push ?\" field))
           (t (setq quoted t))))
         ((and (= char ?,) (not quoted))
          (push (apply #'string (nreverse field)) fields)
          (setq field nil))
         (t (push char field))))
      (setq index (1+ index)))
    (push (apply #'string (nreverse field)) fields)
    (nreverse fields)))

(defun nl-llm-args--stof-valid-p (text)
  "Return non-nil when TEXT has a valid `std::stof' prefix."
  (condition-case nil
      (progn
        (nl-llm-args--number-value
         '(:numeric-kind "float" :value-hint "F") text "numeric field")
        t)
    (error nil)))

(defun nl-llm-args--token-bias-value (text label)
  "Parse TEXT like b13726's logit-bias handler; LABEL is for errors."
  (unless (string-match "\\`[ \t\n\r\f\v]*\\([+-]?[0-9]+\\)" text)
    (user-error "Invalid token bias for %s: %s" label text))
  (let* ((token-text (match-string 1 text))
         (token (string-to-number token-text))
         (tail (substring text (match-end 0)))
         (space-end (if (string-match "\\`[ \t\n\r\f\v]*" tail)
                        (match-end 0) 0)))
    (unless (<= (- (expt 2 31)) token (1- (expt 2 31)))
      (user-error "Invalid token bias for %s: %s" label text))
    (when (>= space-end (length tail))
      (user-error "Invalid token bias for %s: %s" label text))
    (let* ((sign (aref tail space-end))
           (bias-text (substring tail (1+ space-end))))
      (unless (and (or (= sign ?+) (= sign ?-))
                   (nl-llm-args--stof-valid-p bias-text))
        (user-error "Invalid token bias for %s: %s" label text))
      (let ((bias (float (nl-llm-args--number-value
                          '(:numeric-kind "float" :value-hint "F")
                          bias-text label))))
        (vector token (if (= sign ?-) (- bias) bias))))))

(defun nl-llm-args--handler-values (text label kind)
  "Parse TEXT as the b13726 handler value transformation KIND."
  (cond
   ((equal kind "device-list")
    (if (equal text "none") '(nil)
      (append (nl-llm-args--csv-fields text) '(nil))))
   ((equal kind "mmproj-device") (not (equal text "none")))
   ((equal kind "batched-output-format") (equal text "jsonl"))
   ((equal kind "tensor-buffer-overrides")
    (mapcar (lambda (item)
              (let ((equals (string-match "=" item)))
                (vector (substring item 0 equals)
                        (substring item (1+ equals)))))
            (split-string text "," nil)))
   ((equal kind "kv-overrides")
    (mapcar
     (lambda (item)
       (let* ((equals (string-match "=" item))
              (key (substring item 0 equals))
              (typed (substring item (1+ equals)))
              (colon (string-match ":" typed))
              (type (substring typed 0 colon))
              (value (substring typed (1+ colon))))
         (vector key type
                 (cond ((equal type "int")
                        (nl-llm-args--atol-value value))
                       ((equal type "float")
                        (nl-llm-args--atof-value value))
                       ((equal type "bool") (equal value "true"))
                       (t value)))))
     (nl-llm-args--csv-fields text)))
   ((member kind '("tensor-split" "fit-target"))
    (let ((fields (split-string text "[,/]+" t)) values)
      (when (or (string-empty-p text) (string-match-p "\\`[,/]" text)
                (> (length fields) __MAX_DEVICES__))
        (user-error "Invalid per-device values for %s: %s" label text))
      (dolist (field fields)
        (let* ((row (if (equal kind "tensor-split")
                        '(:numeric-kind "float" :value-hint "F")
                      '(:numeric-kind "unsigned")))
               (number (nl-llm-args--number-value row field label)))
          (push (if (equal kind "tensor-split") (float number)
                  (mod (* number 1048576) 18446744073709551616)) values)))
      (setq values (nreverse values))
      (if (equal kind "tensor-split")
          (append values (make-list (- __MAX_DEVICES__ (length values)) 0.0))
        (if (= (length values) 1)
            (make-list __MAX_DEVICES__ (car values))
          (append values (make-list (- __MAX_DEVICES__ (length values)) __FIT_TARGET_DEFAULT__))))))
   (t (mapcar
   (lambda (item)
     (cond
      ((equal kind "lora-list") (vector item 1.0))
      ((equal kind "control-vector-list") (vector 1.0 item))
      (t
       (let ((parts (split-string item ":" nil)))
         (unless (= (length parts) 2)
           (user-error "Invalid scaled value for %s: %s" label item))
         (let ((scale (float (nl-llm-args--number-value
                              '(:numeric-kind "float" :value-hint "F")
                              (cadr parts) label))))
           (if (equal kind "scaled-lora")
               (vector (car parts) scale)
             (vector scale (car parts))))))))
   (nl-llm-args--csv-fields text)))))

(defun nl-llm-args--kv-override-valid-p (item)
  "Return whether ITEM follows b13726 string_parse_kv_override syntax."
  (let ((equals (string-match "=" item)))
    (and equals (< (string-bytes (substring item 0 equals)) 128)
         (let ((value (substring item (1+ equals))))
           (and (string-match "\\`\\(int\\|float\\|bool\\|str\\):\\(.*\\)\\'"
                              value)
                (or (not (equal (match-string 1 value) "bool"))
                    (member (match-string 2 value) '("true" "false")))
                (or (not (equal (match-string 1 value) "str"))
                    (<= (string-bytes (match-string 2 value)) 127)))))))

(defun nl-llm-args--atol-value (text)
  "Return C `atol' prefix conversion of TEXT on the supported 64-bit ABI."
  (if (not (string-match "\\`[ \t\n\r\f\v]*\\([+-]?[0-9]+\\)" text))
      0
    (let ((number (string-to-number (match-string 1 text))))
      (max (- (expt 2 63)) (min (1- (expt 2 63)) number)))))

(defun nl-llm-args--atof-value (text)
  "Return C `atof' prefix conversion of TEXT."
  (let ((case-fold-search t))
    (if (not (string-match
              "\\`[ \t\n\r\f\v]*\\([+-]?\\(?:inf\\(?:inity\\)?\\|nan\\(?:([^)]*)\\)?\\|0[xX]\\(?:[[:xdigit:]]+\\(?:\\.[[:xdigit:]]*\\)?\\|\\.[[:xdigit:]]+\\)\\(?:[pP][+-]?[0-9]+\\)?\\|[0-9]+\\(?:\\.[0-9]*\\)?\\|\\.[0-9]+\\)\\(?:[eE][+-]?[0-9]+\\)?\\)"
              text))
        0.0
      (let* ((literal (match-string 1 text))
             (lower (downcase literal)))
        (cond
         ((string-match-p "\\`[+-]?nan" lower) (log -1.0))
         ((string-match-p "\\`[+-]?inf" lower)
          (if (string-prefix-p "-" lower) -1e999 1e999))
         ((string-match-p "[xX]" literal)
          (nl-llm-args--hex-float-value literal))
         (t (let ((number (string-to-number literal)))
              (if (and (= number 0) (string-prefix-p "-" literal))
                  -0.0 number))))))))

(defun nl-llm-args--validate-value (row value label)
  "Check string VALUE against ROW's generated allowed values."
  (let ((allowed (plist-get row :allowed-values))
        (validator (plist-get row :validator)))
    (when (equal validator "int-list")
      (let ((items (if (string-empty-p value) nil (split-string value "," nil))))
        (when (and items (string-empty-p (car (last items))))
          (setq items (butlast items)))
        (when (or (and (not (string-empty-p value)) (null items))
                  (cl-some (lambda (item)
                             (or (string-empty-p item)
                                 (not (string-match "\\`[ \\t]*[+-]?[0-9]+" item))
                                 (let ((number (string-to-number (match-string 0 item))))
                                   (or (< number -2147483648) (> number 2147483647)))))
                           items))
          (user-error "invalid integer list"))))
    (when (member validator '("bench-enum" "bench-kv-type" "bench-truthy-auto"))
      (let ((items (if (string-empty-p value) nil
                     (split-string value "," nil))))
        (when (or (and (string-empty-p value) (not (member "" allowed)))
                  (cl-find-if-not (lambda (item) (member item allowed)) items))
          (user-error "invalid benchmark option value"))))
    (when (equal validator "bench-bool-csv")
      (let ((items (if (string-empty-p value) nil
                     (split-string value "," nil))))
        (when (cl-some (lambda (item)
                         (not (string-match-p "\\`[ \\t]*[01]" item))) items)
          (user-error "invalid benchmark boolean value"))))
    (when (member validator '("bench-int-range" "bench-int-range-negative"))
      (let ((remaining value)
            (allow-negative (equal validator "bench-int-range-negative")))
        (while (not (string-empty-p remaining))
          (unless (string-match
                   (if allow-negative
                       "\\`\\(-?[0-9]+\\)\\(?:-\\([0-9]+\\)\\(?:[+*]\\([0-9]+\\)\\)?\\)?\\(?:,\\|\\'\\)"
                     "\\`\\([0-9]+\\)\\(?:-\\([0-9]+\\)\\(?:[+*]\\([0-9]+\\)\\)?\\)?\\(?:,\\|\\'\\)")
                   remaining)
            (user-error "invalid benchmark range"))
          (when (cl-some (lambda (part)
                           (let ((number (string-to-number part)))
                             (or (< number -2147483648) (> number 2147483647))))
                         (delq nil (list (match-string 1 remaining)
                                         (match-string 2 remaining)
                                         (match-string 3 remaining))))
            (user-error "invalid benchmark range"))
          (setq remaining (substring remaining (match-end 0))))))
    (when (member validator '("bench-stoi" "bench-pg"))
      (let ((items (if (equal validator "bench-pg")
                       (split-string value "," nil) (list value))))
        (when (or (and (equal validator "bench-pg") (/= (length items) 2))
                  (cl-some (lambda (item)
                             (or (not (string-match "[ \\t]*[+-]?[0-9]+" item))
                                 (let ((number (string-to-number (match-string 0 item))))
                                   (or (< number -2147483648) (> number 2147483647)))))
                           items))
          (user-error "invalid benchmark integer"))))
    (when (equal validator "bench-stoul")
      (let ((items (if (string-empty-p value) nil (split-string value "," nil))))
        (when (or (string-empty-p value)
                  (cl-some (lambda (item)
                             (or (not (string-match "[ \\t]*[+-]?[0-9]+" item))
                                 (> (abs (string-to-number (match-string 0 item)))
                                    (1- (expt 2 64)))))
                           items))
          (user-error "invalid benchmark unsigned integer"))))
    (when (equal validator "bench-stof")
      (let ((items (if (string-empty-p value) nil
                     (split-string value "[,;/]+" nil))))
        (when (or (string-empty-p value)
                  (cl-some (lambda (item) (not (nl-llm-args--stof-valid-p item))) items))
          (user-error "invalid benchmark float"))))
    (when (equal validator "gguf-size")
      (unless (and (> (length value) 0)
                   (member (substring value -1) '("M" "G")))
        (user-error "error: supported units are M (megabytes) or G (gigabytes), but got: %s"
                    (if (string-empty-p value) "" (substring value -1))))
      (let ((number-start (string-match "[+-]?[0-9]+" value)))
        (unless (and number-start
                     (> (string-to-number (match-string 0 value)) 0))
          (user-error "error: size must be a positive value"))))
    (when (equal validator "unsupported-rpc")
      (user-error "RPC not supported in this build"))
    (when (and (equal validator "service-sock")
               (not (string-suffix-p ".sock" value)))
      (user-error "invalid service socket suffix"))
    (when (and (equal validator "directory")
               (or (string-empty-p value) (not (file-directory-p value))))
      (user-error "not a directory"))
    (when (and (equal validator "server-parallel")
               (= (nl-llm-args--number-value row value label) 0))
      (user-error "invalid parallel count"))
    (when (and (equal validator "connect-code")
               (/= (string-bytes (replace-regexp-in-string "[- ]" "" value)) 40))
      (user-error "invalid connect code length"))
    (when (and (equal validator "host-list")
               (cl-every (lambda (host) (string-empty-p (string-trim host)))
                         (nl-llm-args--csv-fields value)))
      (user-error "host list is empty"))
    (when (and (equal validator "device-list")
               (not (let ((items (split-string value "," nil)))
                      (and items
                           (if (plist-get row :local-parser)
                               (cl-every
                                (lambda (combo)
                                  (let ((combo (string-trim combo)))
                                    (or (member combo '("auto" "none"))
                                        (and (not (string-empty-p combo))
                                             (cl-every
                                              (lambda (device)
                                                (let ((device (string-trim device)))
                                                  (and (not (member device '("auto" "none")))
                                                       (member device allowed))))
                                              (split-string combo "/" nil))))))
                                items)
                             (if (equal items '("none")) t
                               (and (not (member "none" items))
                                    (cl-every (lambda (item) (member item allowed))
                                              items))))))))
      (user-error "Invalid device list for %s: %s" label value))
    (when (and (equal (plist-get row :value-transform) "mmproj-device")
               (not (equal value "none"))
               (/= (length (nl-llm-args--csv-fields value)) 1))
      (user-error "Only one device is allowed for %s: %s" label value))
    (when (and (equal validator "tensor-buffer")
               (not (if (equal (plist-get row :value-transform)
                               "bench-tensor-buffer-overrides")
                        (cl-every
                         (lambda (group)
                           (cl-every
                            (lambda (item)
                              (let ((equals (string-match "=" item)))
                                (and equals
                                     (member (substring item (1+ equals)) allowed))))
                            (split-string group ";" t)))
                         (split-string value "," nil))
                      (and (not (string-empty-p value))
                           (cl-every
                            (lambda (item)
                              (let ((equals (string-match "=" item)))
                                (and equals
                                     (member (substring item (1+ equals)) allowed))))
                            (split-string value "," nil))))))
      (user-error "Invalid tensor buffer override for %s: %s" label value))
    (when (equal validator "kv-override")
      (let* ((items (nl-llm-args--csv-fields value))
             (invalid (or (and (string-empty-p value) "")
                          (cl-find-if-not #'nl-llm-args--kv-override-valid-p
                                          items))))
        (when invalid
          (user-error "error: Invalid type for KV override:%s"
                      (if (string-empty-p invalid) "" (concat " " invalid))))))
    (when (equal validator "unsigned-list")
      (let ((items (split-string value "[,/]+" t))
            (limit (plist-get row :value-limit)))
        (unless (and (not (string-empty-p value))
                     (not (string-match-p "\\`[,/]" value))
                     items (<= (length items) limit)
                     (cl-every
                      (lambda (item)
                        (condition-case nil
                            (progn
                              (nl-llm-args--number-value
                               '(:numeric-kind "unsigned") item label)
                              t)
                          (error nil)))
                      items))
          (user-error "Invalid unsigned list for %s: %s" label value))))
    (when (and (member validator '("readable-file" "json-file"))
               (not (and (file-regular-p value) (file-readable-p value))))
      (user-error "Cannot read file for %s: %s" label value))
    (when (equal validator "readable-file-list")
      (let ((missing (cl-find-if-not
                      (lambda (path) (and (file-regular-p path) (file-readable-p path)))
                      (nl-llm-args--csv-fields value))))
        (when missing
          (signal 'user-error
                  (list (format "error: failed to open file '%s'" missing))))))
    (when (equal validator "json-file")
      (condition-case nil
          (with-temp-buffer
            (insert-file-contents value)
            (if (fboundp 'json-parse-string)
                (json-parse-string (buffer-string))
              (json-read-from-string (buffer-string))))
        (error (user-error "Invalid JSON file for %s: %s" label value))))
    (when (and (equal validator "csv-enum")
               (not (equal (plist-get row :value-transform) "spec-types"))
               (not (and (not (string-empty-p value))
                         (cl-every
                          (lambda (item) (member item allowed))
                          (split-string value "," nil)))))
      (user-error "Invalid value for %s: %s" label value))
    (when (equal validator "json")
      (condition-case nil
          (if (fboundp 'json-parse-string)
              (json-parse-string value)
            (json-read-from-string value))
        (error (user-error "Invalid JSON for %s: %s" label value))))
    (when (equal validator "json-schema-object")
      (unless (string-match-p "\\`[ \t\r\n]*{" value)
        (user-error "Invalid JSON schema for %s: %s" label value))
      (condition-case nil
          (if (fboundp 'json-parse-string)
              (json-parse-string value)
            (json-read-from-string value))
        (error (user-error "Invalid JSON schema for %s: %s" label value))))
    (when (equal validator "removed")
      (user-error "Option has been removed: %s" label))
    (when (and (equal validator "strict-double-list")
               (not (and (not (string-empty-p value))
                         (cl-every #'nl-llm-args--strict-double-string-p
                                   (split-string value "," nil)))))
      (user-error "Invalid numeric list for %s: %s" label value))
    (when (and (equal validator "float-list")
               (not (and (not (string-empty-p value))
                         (not (string-match-p "\\`[,/]" value))
                         (let ((items (split-string value "[,/]+" t)))
                           (and items (cl-every #'nl-llm-args--stof-valid-p items))))))
      (user-error "Invalid float list for %s: %s" label value))
    (when (and (equal validator "scaled-csv")
               (not (cl-every
                     (lambda (item)
                       (let ((parts (split-string item ":" nil)))
                         (and (= (length parts) 2)
                              (nl-llm-args--stof-valid-p (cadr parts)))))
                     (nl-llm-args--csv-fields value))))
      (user-error "Invalid scaled file list for %s: %s" label value))
    (when (and allowed
               (not (plist-get row :local-parser))
               (not (member validator '("device-list" "tensor-buffer"
                                        "kv-override" "csv-enum" "unsigned-list")))
               (not (member value allowed)))
      (user-error "Invalid value for %s: %s" label value))
    (when (and (equal (plist-get row :value-hint) "lo-hi")
               (not (nl-llm-args--cpu-range-valid-p value)))
      (user-error "Invalid CPU range for %s: %s" label value))
    (when (and (equal (plist-get row :validator) "cpu-mask")
               (not (nl-llm-args--cpu-mask-valid-p value)))
      (user-error "Invalid CPU mask for %s: %s" label value))
    (let ((validated
           (if (and allowed (member "auto" allowed)
                    (member "on" allowed) (member "off" allowed))
               (cond ((member value '("enabled" "true" "1")) "on")
                     ((member value '("disabled" "false" "0")) "off")
                     ((equal value "-1") "auto")
                     (t value))
             value)))
      (cond
       ((equal validator "token-bias")
        (nl-llm-args--token-bias-value validated label))
       ((equal (plist-get row :value-transform) "batched-output-format")
        (equal validated "jsonl"))
       ((member (plist-get row :value-transform) '("int-list"))
        (if (string-empty-p validated) nil
          (mapcar (lambda (item)
                    (string-to-number
                     (progn (string-match "[ \\t]*[+-]?[0-9]+" item)
                            (match-string 0 item))))
                  (let ((items (split-string validated "," nil)))
                    (if (and items (string-empty-p (car (last items))))
                        (butlast items) items)))))
       ((equal (plist-get row :value-transform) "bench-string-list")
        (split-string validated "," nil))
       ((member (plist-get row :value-transform)
                '("bench-enum-csv" "bench-kv-type-csv"))
        (split-string validated "," nil))
       ((equal (plist-get row :value-transform) "bench-truthy-auto-csv")
        (mapcar (lambda (item)
                  (cond ((member item '("on" "enabled" "true" "1")) "enabled")
                        ((member item '("off" "disabled" "false" "0")) "disabled")
                        ((member item '("auto" "-1")) "auto")
                        (t (user-error "invalid benchmark flash attention value"))))
                (split-string validated "," nil)))
       ((equal (plist-get row :value-transform) "bench-bool-list")
        (mapcar (lambda (item)
                  (if (equal (string-trim item) "1") "true" "false"))
                (split-string validated "," nil)))
       ((equal (plist-get row :value-transform) "bench-numa")
        (if (equal validated "") "distribute" validated))
       ((equal (plist-get row :value-transform) "bench-pg-pair")
        (vconcat (mapcar #'string-to-number (split-string validated "," nil))))
       ((equal (plist-get row :value-transform) "bench-unsigned-csv")
        (mapcar (lambda (item)
                  (if (string-match "[ \t]*[+-]?[0-9]+" item)
                      (string-to-number (match-string 0 item))
                    (user-error "invalid benchmark unsigned integer")))
                (split-string validated "," nil)))
       ((member (plist-get row :value-transform)
                '("bench-int-range" "bench-int-range-negative"))
        (unless (fboundp 'nl-llm-cli-bench-parse-int-range)
          (require 'nl-llm-cli))
        (nl-llm-cli-bench-parse-int-range
         validated
         (equal (plist-get row :value-transform)
                "bench-int-range-negative")))
       ((member (plist-get row :value-transform)
                '("scaled-lora" "scaled-control-vector"
                  "lora-list" "control-vector-list"
                  "device-list" "mmproj-device"
                  "tensor-split" "fit-target"
                  "tensor-buffer-overrides" "kv-overrides"))
        (nl-llm-args--handler-values
         validated label (plist-get row :value-transform)))
       ((equal (plist-get row :value-transform) "template-kwargs")
        (cons :template-kwargs (nl-llm-args--template-kwargs validated)))
       ((equal (plist-get row :value-transform) "template-reasoning-effort")
        (if (equal validated "default")
            (cons :template-kwargs (list (cons "reasoning_effort" :delete)))
          (cons :template-kwargs (list (cons "reasoning_effort" (json-encode validated))))))
       ((equal (plist-get row :value-transform) "system-prompt-file")
        (with-temp-buffer
          (insert-file-contents validated)
          (let ((content (buffer-string)))
            (if (and (> (length content) 0)
                     (= (aref content (1- (length content))) ?\n))
                (substring content 0 -1)
              content))))
       (t validated)))))
'''.splitlines()
    fit_target_default = reference_fit_target_default()
    value_check_source = [
        line.replace("__MAX_DEVICES__", str(max_devices)).replace(
            "__FIT_TARGET_DEFAULT__", str(fit_target_default))
        for line in value_check_source]
    environment_source = [
        "(defun nl-llm-args--environment-value (row value)",
        '  "Convert VALUE read from ROW\'s reference environment variable."',
        "  (cond",
        '     ((equal (plist-get row :argument-kind) "void")',
        '      (if (member value \'("1" "true" "on" "enabled"))',
        '          (plist-get row :positive-value)',
        '        :nl-llm-args-ignore-environment))',
        '     ((equal (plist-get row :argument-kind) "bool")',
        '      (cond ((member value \'("1" "true" "on" "enabled"))',
        '             (plist-get row :positive-value))',
        '            ((member value \'("0" "false" "off" "disabled"))',
        '             (not (plist-get row :positive-value)))',
        '            (t (user-error "invalid boolean value"))))',
        "     ((nl-llm-args--numeric-row-p row)",
        "      (nl-llm-args--number-value",
        "       row (nl-llm-args--validate-value row value (plist-get row :environment))",
        "       (plist-get row :environment)))",
        "     (t (nl-llm-args--validate-value row value",
        "                                      (plist-get row :environment)))))",
        ""]
    ini_source = r'''(defun nl-llm-args-parse-ini (text &optional preset program)
  "Parse preset TEXT, selecting PRESET or the reference default section.
Global `*' options are applied first; unknown keys are ignored like config.ini."
  (let ((lines (split-string text "\r\n\\|\n\\|\r"))
        (sections (make-hash-table :test 'equal))
        (key-index (make-hash-table :test 'equal))
        (section "default"))
    (dolist (row nl-llm-args-option-table)
      (when (and (not (plist-get row :local-parser))
                 (or (null program)
                     (member program (plist-get row :programs))))
        (dolist (name (plist-get row :names))
          (puthash (replace-regexp-in-string "\\`-+" "" name) row key-index))
        (let ((environment (plist-get row :environment)))
          (when environment (puthash environment row key-index)))))
    (dolist (raw lines)
      (let ((line (string-trim
                   (replace-regexp-in-string "[ \t]+[;#].*\\'" "" raw))))
        (cond
         ((or (string-empty-p line) (string-prefix-p ";" line)
              (string-prefix-p "#" line)))
         ((string-match "\\`\\[\\([^]]+\\)\\]\\'" line)
          (setq section (string-trim (match-string 1 line))))
         ((string-match "\\`\\([[:alnum:]_.-]+\\)[ \t]*=[ \t]*\\(.*\\)\\'" line)
          (let* ((key (match-string 1 line))
                 (value (string-trim (match-string 2 line)))
                 (values (or (gethash section sections)
                             (let ((table (make-hash-table :test 'equal)))
                               (puthash section table sections) table))))
            (puthash key value values)))
         (t (user-error "Invalid preset line: %s" line)))))
    (let ((result nil)
          (sections-to-apply (delete-dups (list "*" (or preset "default")))))
      (dolist (name sections-to-apply)
        (let ((values (gethash name sections)))
          (when values
            (maphash
             (lambda (key value)
               (unless (equal key "version")
                 (let ((row (gethash key key-index)))
                   (when row
                     (let* ((parameter (plist-get row :parameter))
                            (negative (member (concat "--" key)
                                              (plist-get row :negated)))
                            (positive (plist-get row :positive-value))
                            (truth (and (member value '("1" "true" "on" "enabled")) t))
                            (falsehood (member value
                                               '("0" "false" "off" "disabled")))
                            (parsed
                             (if (plist-get row :takes-value)
                                 (nl-llm-args--parse-option-value row value key)
                               (progn
                                 (unless (or truth falsehood)
                                   (user-error "Invalid preset boolean for %s: %s"
                                               key value))
                                 (if (if negative (not positive) positive)
                                     truth (not truth))))))
                       (setq result (plist-put result parameter parsed))
                       (setq result
                             (nl-llm-args--apply-side-effects
                              result
                              (append (plist-get row :side-effect-assignments)
                                      (plist-get row :callback-effects))
                              parsed)))))))
             values))))
      result)))
'''.splitlines()
    ini_source.extend([
        "",
        "(defun nl-llm-args-read-ini (path &optional preset program)",
        '  "Read preset PATH and parse its selected section named PRESET."',
        "  (with-temp-buffer",
        "    (insert-file-contents path)",
        "    (nl-llm-args-parse-ini (buffer-string) preset program)))"])
    system_config_source = r'''(defun nl-llm-args--system-ini-defaults (&optional platform program)
  "Read system and user config.ini files in reference precedence order.
PLATFORM defaults to `system-type'; tests may supply a platform symbol."
  (let* ((windows (eq (or platform system-type) 'windows-nt))
         (home (getenv "HOME"))
         (config-home (if windows (getenv "APPDATA")
                        (or (getenv "XDG_CONFIG_HOME")
                            (and home (expand-file-name ".config" home)))))
         (program-data (and windows (getenv "PROGRAMDATA")))
         (paths (if windows
                    (and program-data
                         (list (expand-file-name "llama.cpp/config.ini"
                                                 program-data)
                               (expand-file-name "llama/config.ini"
                                                 program-data)))
                  '("/etc/llama.cpp/config.ini" "/etc/llama/config.ini")))
         (legacy (and config-home
                      (expand-file-name "llama.cpp/config.ini" config-home)))
         (user (and config-home
                    (expand-file-name "llama/config.ini" config-home)))
         (result nil))
    ;; common_params_parse_ex moves the old user file once, then reads the
    ;; current path. If the destination exists, preserve both files.
    (when (and legacy user (file-exists-p legacy)
               (not (or (file-exists-p user) (file-symlink-p user))))
      (condition-case nil
          (progn
            (make-directory (file-name-directory user) t)
            (rename-file legacy user))
        (file-error nil)))
    (setq paths (append paths
                        (and user (list (if (file-readable-p user) user legacy)))))
    (dolist (path paths result)
      (when (and path (file-readable-p path))
        (let ((preset (nl-llm-args-read-ini path nil program)) key value)
          (while preset
            (setq key (pop preset) value (pop preset)
                  result (plist-put result key value))))))))
'''.splitlines()
    environment_defaults_source = r'''(defun nl-llm-args--merge-template-kwargs (result target key value)
  "Merge KEY and JSON VALUE into the template kwargs alist in RESULT."
  (let* ((old (plist-get result target))
         (next (cons (cons key value) (assoc-delete-all key (copy-sequence old)))))
    (plist-put result target next)))

(defun nl-llm-args--template-kwargs (value)
  "Convert JSON VALUE to the key/dump-value pairs used by common_params."
  (let* ((json-object-type 'alist)
         (json-array-type 'vector)
         (json-key-type 'string)
         (parsed (json-read-from-string value)))
    (cond
     ((hash-table-p parsed)
      (let (pairs) (maphash (lambda (key item)
                              (push (cons key (json-encode item)) pairs)) parsed)
            (nreverse pairs)))
     ((and (listp parsed) (or (null parsed) (consp (car parsed))))
      (mapcar (lambda (item) (cons (car item) (json-encode (cdr item)))) parsed))
     ((vectorp parsed)
      (let (pairs) (dotimes (index (length parsed))
                     (push (cons (number-to-string index)
                                 (json-encode (aref parsed index))) pairs))
            (nreverse pairs)))
     (t (list (cons "" (json-encode parsed)))))))

(defun nl-llm-args--store-handler-value (result parameter value)
  "Store parsed handler VALUE, merging template-map values when tagged."
  (if (and (consp value) (eq (car value) :template-kwargs))
      (let ((next result))
        (dolist (pair (cdr value))
          (if (eq (cdr pair) :delete)
              (setq next (plist-put next parameter
                                    (assoc-delete-all (car pair)
                                                      (plist-get next parameter))))
            (setq next (nl-llm-args--merge-template-kwargs
                        next parameter (car pair) (cdr pair)))))
        next)
    (plist-put result parameter value)))

(defun nl-llm-args--apply-side-effects (result side-effects handler-value)
  "Apply source-derived handler SIDE-EFFECTS to RESULT using HANDLER-VALUE."
  (dolist (assignment side-effects)
    (let* ((target (car assignment)) (effect (cdr assignment))
           (value (cond ((not (stringp effect)) effect)
                        ((equal effect "value") handler-value)
                        ((equal effect "not-value") (not handler-value))
                        ((equal effect "mib-to-bytes") (* handler-value 1048576))
                        ((equal effect "clear") (if (string-match-p "json_schema\\'" (symbol-name target)) "" []))
                        ((equal effect "bool-true") t)
                        ((equal effect "agent-tools") (if handler-value '("all") []))
                        ((equal effect "agent-proxy") (and handler-value t))
                        ((string-prefix-p "constant:" effect) (string-to-number (substring effect 9)))
                        ((string-prefix-p "constant-string:" effect) (substring effect 16))
                        ((equal effect "zero-only:-1") (if (= handler-value 0) -1 :skip))
                        ((string-prefix-p "max:" effect)
                         (let ((fields (split-string effect ":")))
                           (max (or (plist-get result (intern (concat ":" (nth 1 fields))))
                                    (if (equal (nth 1 fields) "sampling_n_prev") 64 0))
                                (or (plist-get result (intern (concat ":" (nth 2 fields)))) 0))))
                        ((string-prefix-p "multiply:" effect)
                         (let ((fields (split-string effect ":")))
                           (* (string-to-number (nth 1 fields))
                              (or (plist-get result (intern (concat ":" (nth 2 fields)))) 0))))
                        ((string-prefix-p "push-constant:" effect)
                         (let ((previous (or (plist-get result target) '(0))))
                           (append previous (list (string-to-number (substring effect 14))))))
                        ((equal effect "preserve-reasoning")
                         (plist-get
                          (nl-llm-args--merge-template-kwargs
                           result target "preserve_reasoning"
                           (if handler-value "true" "false"))
                          target))
                        ((equal effect "enable-thinking")
                         (if (= handler-value 1)
                             (plist-get (nl-llm-args--merge-template-kwargs
                                         result target "enable_thinking" "true") target)
                           (if (= handler-value 0)
                               (plist-get (nl-llm-args--merge-template-kwargs
                                           result target "enable_thinking" "false") target)
                             :skip)))
                        (t effect))))
      (unless (eq value :skip) (setq result (plist-put result target value)))))
  result)

(defun nl-llm-args--environment-defaults (result &optional program)
  "Apply environment values for generated option rows to RESULT."
  (dolist (row (sort (copy-sequence nl-llm-args-option-table)
                     (lambda (left right)
                       (< (plist-get left :source-order)
                          (plist-get right :source-order))))
                     )
    (let* ((environment (plist-get row :environment))
           (value (and environment (getenv environment))))
      (when (and value
                 (or (null program)
                     (member program (plist-get row :programs))))
        (let ((parsed (if (plist-get row :takes-value)
                          (nl-llm-args--parse-option-value
                           row value environment)
                        (nl-llm-args--environment-value row value))))
          (unless (eq parsed :nl-llm-args-ignore-environment)
            (setq result
                  (nl-llm-args--store-handler-value
                   result (plist-get row :parameter) parsed))
            (setq result
                  (nl-llm-args--apply-side-effects
                   result (append (plist-get row :side-effect-assignments)
                                  (plist-get row :callback-effects)) parsed)))))))
  result)
'''.splitlines()
    generated = "\n".join([
        ";;; nl-llm-args.el --- llama.cpp command-line argument metadata  -*- lexical-binding: t; -*-",
        ";; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.",
        ";; Generated option rows: python3 test/generate-cli-options.py.",
        "",
        "(require 'cl-lib)",
        "(require 'json)",
        "",
        '(declare-function nl-llm-cli-bench-parse-int-range "nl-llm-cli" (text &optional allow-negative))',
        "",
        f"(defconst nl-llm-args--reference-help {lisp_string(help_text)}",
        '  "Exact `llama-cli --help` text from the pinned reference build.")',
        "",
        f"(defconst nl-llm-args--reference-version {lisp_string(version_text)}",
        '  "Exact `llama-cli --version` text from the pinned reference build.")',
        "",
        f"(defconst nl-llm-args--builtin-chat-templates '({' '.join(lisp_string(name) for name in builtin_chat_templates)})",
        '  "Built-in chat template names reported by the pinned llama.cpp build.")',
        "",
        f"(defconst nl-llm-args--reference-completion {lisp_string(completion_text)}",
        '  "Exact `llama-cli --completion-bash` output from the reference.")',
        "",
        f"(defconst nl-llm-args--completion-help {lisp_string(completion_help)}",
        '  "Exact `llama-completion --help` output from the reference.")',
        f"(defconst nl-llm-args--completion-version {lisp_string(completion_version)}",
        '  "Exact `llama-completion --version` output from the reference.")',
        f"(defconst nl-llm-args--completion-script {lisp_string(completion_script)}",
        '  "Exact `llama-completion --completion-bash` output from the reference.")',
        "",
        "(defconst nl-llm-args-option-table",
        "  '(",
        *rows,
        "  )",
        '  "Option rows generated from the pinned reference program output.")',
        "",
        "(defconst nl-llm-args-program-option-names",
        "  '(",
        *(f"    ({lisp_string(program)} . ({' '.join(lisp_string(name) for name in names)}))"
          for program, names in program_names.items()),
        "  )",
        '  "Option spellings extracted from each reference program help output.")',
        "",
        "(defconst nl-llm-args-source-option-table",
        "  '(",
        *source_rows,
        "  )",
        '  "Every common_arg row generated from common/arg.cpp in source order.")',
        "",
        "(defconst nl-llm-args--option-index",
        "  (let ((index (make-hash-table :test 'equal)))",
        "    (dolist (row nl-llm-args-option-table index)",
        "      (dolist (name (plist-get row :names))",
        "        (unless (gethash name index) (puthash name row index)))))",
        '  "Option lookup index built once from the generated table.")',
        "",
        "(defconst nl-llm-args--option-candidates-index",
        "  (let ((index (make-hash-table :test 'equal)))",
        "    (dolist (row nl-llm-args-option-table index)",
        "      (dolist (name (plist-get row :names))",
        "        (puthash name (cons row (gethash name index)) index))))",
        '  "All tool-specific rows for each common argument spelling.")',
        "",
        "(defconst nl-llm-args--environment-index",
        "  (let ((index (make-hash-table :test 'equal)))",
        "    (dolist (row nl-llm-args-option-table index)",
        "      (let ((environment (plist-get row :environment)))",
        "        (when environment (puthash environment row index)))))",
        '  "Environment name lookup index built once from the generated table.")',
        "",
        "(defconst nl-llm-args--option-names",
        "  '(" + " ".join(lisp_string(name) for name in all_names) + ")",
        '  "All option spellings extracted from reference bash completion.")',
        "",
        "(defun nl-llm-args-option-names ()",
        '  "Return all option spellings advertised by the reference CLI."',
        "  (let ((seen (make-hash-table :test 'equal)) names)",
        "    (dolist (row nl-llm-args-option-table (nreverse names))",
        "      (when (member \"llama-cli\" (plist-get row :programs))",
        "        (dolist (name (plist-get row :names))",
        "          (unless (gethash name seen)",
        "            (puthash name t seen)",
        "            (push name names)))))))",
        "",
        "(defun nl-llm-args-reference-option-names ()",
        '  "Return option spellings from the reference completion output."',
        "  nl-llm-args--option-names)",
        "",
        "",
        "(defun nl-llm-args-missing-options (advertised parsed)",
        '  "Return names in ADVERTISED absent from PARSED, preserving order."',
        "  (let ((seen (make-hash-table :test 'equal)) missing)",
        "    (dolist (name parsed) (puthash name t seen))",
        "    (dolist (name advertised)",
        "      (unless (gethash name seen) (push name missing)))",
        "    (nreverse missing)))",
        "",
        "(defun nl-llm-args-help ()",
        '  "Return the pinned reference CLI help text without starting a process."',
        "  nl-llm-args--reference-help)",
        "",
        "(defun nl-llm-args-version ()",
        '  "Return the pinned reference CLI version text without starting a process."',
        "  nl-llm-args--reference-version)",
        "",
        "(defun nl-llm-args-bash-completion ()",
        '  "Return the pinned reference bash completion script."',
        "  nl-llm-args--reference-completion)",
        "",
        *environment_source,
        *value_check_source,
        *ini_source,
        *system_config_source,
        *environment_defaults_source,
        *numeric_value_source,
        '(defun nl-llm-args--cpu-range-endpoint (text)',
        '  "Return a parsed CPU endpoint below 512, or nil like reference stoull."',
        '  (when (string-match "\\\\`[[:space:]]*\\\\([+-]?\\\\)\\\\([0-9]+\\\\)" text)',
        '    (let ((negative (equal (match-string 1 text) "-"))',
        '          (number (string-to-number (match-string 2 text))))',
        '      (when (and (<= number 511) (or (not negative) (= number 0))) number))))',
        '',
        '(defun nl-llm-args--cpu-range-valid-p (value)',
        '  "Return whether VALUE parses like common.cpp parse_cpu_range."',
        '  (let ((dash (string-match "-" value)))',
        '    (when dash',
        '      (let* ((start (if (= dash 0) 0',
        '                      (nl-llm-args--cpu-range-endpoint (substring value 0 dash))))',
        '             (end (if (= dash (1- (length value))) 511',
        '                     (nl-llm-args--cpu-range-endpoint (substring value (1+ dash))))))',
        '        (and start end t)))))',
        '',
        '(defun nl-llm-args--cpu-mask-valid-p (value)',
        '  "Return whether VALUE has the hex prefix and digit rules of parse_cpu_mask."',
        '  (let* ((start (if (string-prefix-p "0x" value) 2 0))',
        '         (end (+ start (min 128 (- (length value) start))))',
        '         (valid t))',
        '    (while (and valid (< start end))',
        '      (unless (string-match-p "\\\\`[0-9A-Fa-f]\\\\\'" (substring value start (1+ start)))',
        '        (setq valid nil))',
        '      (setq start (1+ start)))',
        '    valid))',
        '',
        '(defun nl-llm-args--hardware-concurrency ()',
        '  "Return the online processor count used by the reference on Linux."',
        '  (let ((count 0))',
        '    (when (file-readable-p "/proc/cpuinfo")',
        '      (with-temp-buffer',
        '        (insert-file-contents "/proc/cpuinfo")',
        '        (goto-char (point-min))',
        '        (while (re-search-forward "^processor[ \\t]*:" nil t)',
        '          (setq count (1+ count)))))',
        '    (if (> count 0) count (or (num-processors) 1))))',
        '',
        '(defun nl-llm-args--resolve-thread-counts (result)',
        '  "Apply b13726 post-handler behavior to nonpositive thread values."',
        '  (let ((keys \'(:cpuparams_n_threads :cpuparams_batch_n_threads',
        '                :speculative_draft_cpuparams_n_threads',
        '                :speculative_draft_cpuparams_batch_n_threads)))',
        '    (when (cl-some (lambda (key) (plist-member result key)) keys)',
        '      (let ((threads (nl-llm-args--hardware-concurrency)))',
        '        (dolist (key keys)',
        '          (let ((value (plist-get result key)))',
        '            (when (and (numberp value) (<= value 0))',
        '              (setq result (plist-put result key threads)))))))',
        '    result))',
        '',
        '(defun nl-llm-args--final-checks (result &optional program)',
        '  "Apply post-parse checks from common_params_parse_ex to RESULT."',
        "  (dolist (fields '((:cpuparams_batch_n_threads :cpuparams :cpuparams_batch)",
        "                   (:speculative_draft_cpuparams_n_threads :cpuparams :speculative_draft_cpuparams)",
        "                   (:speculative_draft_cpuparams_batch_n_threads :cpuparams_batch :speculative_draft_cpuparams_batch)))",
        "    (when (or (null (plist-get result (car fields)))",
        "              (< (plist-get result (car fields)) 0))",
        "      (dolist (pair '((:strict_cpu 0) (:priority 0) (:poll 50) (:mask_valid nil)))",
        "        (let* ((source (cadr fields)) (target (caddr fields))",
        "               (suffix (car pair))",
        "               (primary (intern (format \":%s_%s\" (substring (symbol-name source) 1) (substring (symbol-name suffix) 1))))",
        "               (batch (intern (format \":%s_%s\" (substring (symbol-name target) 1) (substring (symbol-name suffix) 1))))",
        "               (value (if (plist-member result primary) (plist-get result primary) (cadr pair))))",
        "          (setq result (plist-put result batch value))))))",
        '  (when (and (plist-member result :model_path)',
        '             (string-empty-p (or (plist-get result :model_path) ""))',
        '             (not (plist-get result :model_hf_repo))',
        '             (not (equal program "llama-server"))',
        '             (not (or (plist-get result :usage)',
        '                      (plist-get result :completion)',
        '                      (not (string-empty-p (or (plist-get result :server_base) ""))))))',
        '    (user-error "error: --model or -hf is required"))',
        '  (let ((template (plist-get result :chat_template)))',
        '    (when (and (stringp template) (not (string-empty-p template))',
        '               (not (plist-get result :use_jinja))',
        '               (not (member template nl-llm-args--builtin-chat-templates))',
        '               (not (equal program "llama-server"))',
        '               (not (and (equal program "llama-cli")',
        '                         (plist-get result :usage))))',
        '      (user-error "error: the supplied chat template is not supported: %s\\n\\nnote: llama.cpp was started without --jinja, we only support commonly used templates" template)))',
        '  (when (and (plist-get result :prompt_cache_all)',
        '             (or (plist-get result :interactive)',
        '                 (plist-get result :interactive_first)))',
        '    (user-error "error: --prompt-cache-all not supported in interactive mode yet\\n"))',
        '  (when (and (plist-get result :sampling_ignore_eos)',
        '             (not (string-empty-p (or (plist-get result :sampling_grammar) ""))))',
        '    (user-error "error: --ignore-eos is not supported with --grammar or --json-schema\\n"))',
        "  (dolist (key '(:model_hf_repo :speculative_draft_mparams_hf_repo))",
        '    (let ((repo (plist-get result key)))',
        '      (when (and (not (equal program "llama-server"))',
        '                 repo (not (string-empty-p repo))',
        '                 (not (string-match-p "\\\\`[^/]+/[^/:]+\\\\(:[^/]+\\\\)?" repo)))',
        '        (user-error "error: invalid HF repo format, expected <user>/<model>[:quant]\\n"))))',
        "  (dolist (key '(:model_url :mmproj_url))",
        '    (let ((url (plist-get result key)))',
        '      (when (and (not (equal program "llama-server"))',
        '                 url (not (string-empty-p url))',
        '                 (or (not (eq key :model_url))',
        '                     (not (plist-get result :offline))))',
        '        (unless (string-match "\\\\`\\\\([^:]+\\\\)://\\\\(.*\\\\)" url)',
        '          (user-error "invalid URL: no scheme"))',
        '        (let ((scheme (match-string 1 url)) (authority (match-string 2 url)))',
        "          (unless (member scheme '(\"http\" \"https\"))",
        '            (user-error "unsupported URL scheme: %s" scheme))',
        '          (when (string-empty-p (car (split-string authority "[/@?]")))',
        '            (user-error "error: invalid URL format"))))))',
        '  (unless (assoc "preserve_reasoning" (plist-get result :default_template_kwargs))',
        '    (setq result (nl-llm-args--merge-template-kwargs result :default_template_kwargs "preserve_reasoning" "true")))',
        '  result)',
        '',
        "(defun nl-llm-args--parse-option-value (row value name &optional program)",
        '  "Convert VALUE for option ROW and report source-style errors under NAME."',
        "  (condition-case err",
        "      (let ((validated (nl-llm-args--validate-value row value name)))",
        "        (let ((transform (plist-get row :value-transform)))",
        "          (cond",
        "           ((member transform '(\"split-mode\" \"rope-scaling\" \"numa\" \"reasoning-format\" \"load-mode\"))",
        "            (or (cdr (assoc validated (pcase transform",
        "                  (\"split-mode\" '((\"none\" . 0) (\"layer\" . 1) (\"row\" . 2) (\"tensor\" . 3)))",
        "                  (\"rope-scaling\" '((\"none\" . 0) (\"linear\" . 1) (\"yarn\" . 2)))",
        "                  (\"numa\" '((\"\" . 1) (\"distribute\" . 1) (\"isolate\" . 2) (\"numactl\" . 3) (\"disabled\" . 0) (\"mirror\" . 4)))",
        "                  (\"reasoning-format\" '((\"none\" . 0) (\"auto\" . 1) (\"deepseek-legacy\" . 2) (\"deepseek\" . 3)))",
        "                  (\"load-mode\" '((\"auto\" . -1) (\"none\" . 0) (\"mmap\" . 1) (\"mlock\" . 2) (\"mmap+mlock\" . 3) (\"dio\" . 4))))))",
        "                (user-error \"error: invalid value\")))",
        "           ((equal transform \"gpu-layers\")",
        "            (cond ((equal validated \"auto\") -1) ((equal validated \"all\") -2)",
        "                  (t (nl-llm-args--number-value (plist-put row :numeric-kind \"int\") validated name))))",
        "           ((equal transform \"dry-sequence-breaker\")",
        "            validated)",
        "           ((equal transform \"absolute-path\") (expand-file-name validated))",
        "           ((equal transform \"directory-path\") (file-name-as-directory validated))",
        "           ((equal transform \"connect-code\")",
        "            (replace-regexp-in-string \"[- ]\" \"\" validated))",
        "           ((equal transform \"host-list\")",
        "            (cl-remove-if #'string-empty-p",
        "                          (mapcar #'string-trim (nl-llm-args--csv-fields validated))))",
        "           ((equal transform \"csv-list\")",
        "            (nl-llm-args--csv-fields validated))",
        "           ((equal transform \"csv-nonempty-list\")",
        "            (cl-remove-if #'string-empty-p",
        "                          (nl-llm-args--csv-fields validated)))",
        "           ((equal transform \"pooling\")",
        "            (or (cdr (assoc validated '((\"none\" . 0) (\"mean\" . 1) (\"cls\" . 2) (\"last\" . 3) (\"rank\" . 4))))",
        "                (user-error \"error: invalid value\")))",
        "           ((equal transform \"reasoning-toggle\")",
        "            (cond ((member validated '(\"on\" \"yes\" \"true\" \"1\")) 1)",
        "                  ((member validated '(\"off\" \"no\" \"false\" \"0\")) 0)",
        "                  ((member validated '(\"auto\" \"default\" \"-1\")) -1)",
        "                  (t (user-error \"error: unknown value for --reasoning: '%s'\" validated))))",
        "           ((equal transform \"truthy-bool\")",
        "            (cond ((member validated '(\"on\" \"yes\" \"true\" \"1\" \"enabled\")) t)",
        "                  ((member validated '(\"off\" \"no\" \"false\" \"0\" \"disabled\")) nil)",
        "                  (t (user-error \"error: unknown boolean value: '%s'\" validated))))",
        "           ((equal transform \"truthy-auto-bool\")",
        "            (cond ((member validated '(\"on\" \"yes\" \"true\" \"1\")) t)",
        "                  ((member validated '(\"off\" \"no\" \"false\" \"0\" \"auto\" \"default\")) nil)",
        "                  (t (user-error \"error: unknown boolean value: '%s'\" validated))))",
        "           ((equal transform \"flash-attn\")",
        "            (cond ((member validated '(\"on\" \"yes\" \"true\" \"1\")) 1)",
        "                  ((member validated '(\"off\" \"no\" \"false\" \"0\")) 0)",
        "                  ((member validated '(\"auto\" \"default\")) -1)",
        "                  (t (user-error \"error: unknown value for --flash-attn: '%s'\" validated))))",
        "           ((equal transform \"spec-types\")",
        "            (let ((map '((\"none\" . 0) (\"draft-simple\" . 1) (\"draft-eagle3\" . 2)",
        "                         (\"draft-mtp\" . 3) (\"draft-dflash\" . 4) (\"draft-dspark\" . 5)",
        "                         (\"draft-dflash2\" . 6) (\"draft-lilicorr\" . 7) (\"ngram-simple\" . 8)",
        "                         (\"ngram-map-k\" . 9) (\"ngram-map-k4v\" . 10) (\"ngram-mod\" . 11)",
        "                         (\"ngram-cache\" . 12)))",
        "                  (types (split-string validated \",\" nil)) out)",
        "              (dolist (type types)",
        "                (let ((item (assoc type map)))",
        "                  (unless item (user-error \"unknown speculative type: %s\" type))",
        "                  (if (= (cdr item) 0) (setq out '(0) types nil)",
        "                    (push (cdr item) out))))",
        "              (nreverse out)))",
        "           ((equal transform \"sampler-seq\")",
        "            (let ((map '((?d . 1) (?k . 2) (?y . 6) (?p . 3) (?s . 11)",
        "                         (?m . 4) (?t . 7) (?x . 8) (?i . 9) (?e . 10) (?a . 12))) out)",
        "              (dolist (char (string-to-list validated) (nreverse out))",
        "                (let ((item (assq char map))) (when item (push (cdr item) out))))))",
        "           ((equal transform \"float-list\")",
        "            (mapcar (lambda (part) (string-to-number (string-trim part))) (split-string validated \",\" t)))",
        "           ((equal transform \"bench-tensor-split\")",
        "            (mapcar (lambda (part)",
        "                      (vconcat",
        "                       (nl-llm-args--handler-values",
        "                        (replace-regexp-in-string \";\" \"/\" part t t)",
        "                        name \"tensor-split\")))",
        "                    (split-string validated \",\" nil)))",
        "           ((equal transform \"bench-device-list\")",
        "            (mapcar (lambda (combo)",
        "                      (setq combo (string-trim combo))",
        "                      (cond ((equal combo \"auto\") \"auto\")",
        "                            ((equal combo \"none\") \"none\")",
        "                            (t (vconcat (mapcar #'string-trim",
        "                                               (split-string combo \"/\" nil))))))",
        "                    (split-string validated \",\" nil)))",
        "           ((equal transform \"bench-tensor-buffer-overrides\")",
        "            (mapcar (lambda (group)",
        "                      (vconcat",
        "                       (mapcar (lambda (item)",
        "                                 (let ((equals (string-match \"=\" item)))",
        "                                   (vector (substring item 0 equals)",
        "                                           (substring item (1+ equals)))))",
        "                               (split-string group \";\" t))))",
        "                    (split-string validated \",\" nil)))",
        "           ((equal transform \"reciprocal-float\")",
        "            (let ((number (nl-llm-args--number-value row validated name)))",
        "              (cond ((not (= number number)) number)",
        '                    ((= number 0) (string-to-number (if (string-prefix-p "-" validated) "-1.0e+INF" "1.0e+INF")))',
        "                    (t (let ((reciprocal (/ 1.0 number)))",
        "                         (if (> (abs reciprocal) 3.4028234663852886e38)",
        '                             (string-to-number (if (< reciprocal 0) "-1.0e+INF" "1.0e+INF"))',
        "                           (nl-llm-args--float32-round reciprocal)))))))",
        "           ((equal transform \"conditional-float-min-one\")",
        "            (let ((number (nl-llm-args--number-value row validated name)))",
        "              (if (>= number 1.0) number :skip)))",
        "           ((equal transform \"uint32\")",
        "            (logand (nl-llm-args--number-value row validated name) #xffffffff))",
        "           ((equal transform \"numeric-bool\")",
        "            (not (zerop (nl-llm-args--number-value row validated name))))",
        "           ((nl-llm-args--numeric-row-p row)",
        "            (nl-llm-args--number-value row validated name))",
        "           (t validated))))",
        "    (error",
        "     (let* ((detail (nl-llm-args--reference-error-detail",
        "                     row value (error-message-string err)))",
        "            (binary-error (and (not (multibyte-string-p detail))",
        "                               (cl-some (lambda (byte) (> byte 127))",
        "                                        (string-to-list detail)))))",
        "       (signal 'user-error",
        "               (list (if binary-error",
        '                         (if (equal (plist-get row :validator) "gguf-size")',
        "                             detail",
        '                           (concat (encode-coding-string (format "error while handling argument \\\"%s\\\": " name) \'utf-8-unix t)',
        "                                   detail))",
        "                       (cond",
        '                     ((equal program "llama-bench")',
        '                      (nl-llm-args--bench-error-detail row value name))',
        '                     ((equal (plist-get row :validator) "gguf-size") detail)',
        '                     (t (format "error while handling argument \\\"%s\\\": %s"',
        "                               name detail))))))))))",
        "",
        "(cl-defun nl-llm-args-parse (arguments &optional program)",
        '  "Parse the generated llama-cli option subset from ARGUMENTS.',
        "Return a plist on success, or signal `user-error' for an unknown option.",
        "When PROGRAM is non-nil, accept only its generated reference option names.",
        "Value options are converted when their reference hint is numeric.",
        '"',
        "  (let ((remaining arguments)",
        "        (seen-args (make-hash-table :test 'equal))",
        "        (positionals nil)",
        "        (side-effects nil)",
        "        (handler-value nil)",
        "        (result (nl-llm-args--environment-defaults",
        "                 (nl-llm-args--system-ini-defaults nil (or program \"llama-cli\"))",
        "                 (or program \"llama-cli\"))))",
        "    (when (equal program \"llama-gguf-split\")",
        "      (let ((parsed (nl-llm-args--parse-gguf-split arguments)))",
        "        (when (and (plist-get parsed :input)",
        "                   (not (file-readable-p (plist-get parsed :input))))",
        "          (user-error \"gguf_split:  failed to open input GGUF from %s\"",
        "                      (plist-get parsed :input)))",
        "        (cl-return-from nl-llm-args-parse parsed)))",
        "    (unless (equal program \"llama-bench\")",
        "      (setq result (plist-put result :fit_params_min_ctx 4096)))",
        "    (while remaining",
        "      (setq side-effects nil)",
        "      (let* ((arg (pop remaining))",
        "             (name (if (string-prefix-p \"--\" arg)",
        "                        (replace-regexp-in-string \"_\" \"-\" arg) arg))",
        "             (candidates (gethash name nl-llm-args--option-candidates-index))",
        "             (row (if program",
        "                      (cl-find-if (lambda (candidate)",
        "                                   (member program (plist-get candidate :programs)))",
        "                                 candidates)",
        "                    (or (cl-find-if (lambda (candidate)",
        "                                      (member \"llama-cli\" (plist-get candidate :programs)))",
        "                                    candidates)",
        "                        (car candidates)))))",
        "            (unless (or (and row",
        "                             (or (null program)",
        "                                 (member program (plist-get row :programs)))",
        "                             (not (and (equal program \"llama-gguf-split\")",
        "                                       (string-prefix-p \"-\" name)",
        "                                       (not (string-prefix-p \"--\" name)))))",
        "                        (and (equal program \"llama-gguf-split\")",
        "                             (not (string-prefix-p \"--\" name))))",
        '              (user-error (cond ((equal program "llama-gguf-split")',
        '                              "error: unknown argument: %s")',
        '                             ((equal program "llama-bench")',
        '                              "error: invalid parameter for argument: %s")',
        '                             (t "error: invalid argument: %s")) name))',
        "            (when (and (equal program \"llama-gguf-split\")",
        "                       (not (string-prefix-p \"--\" name)))",
        "              (setq positionals (cons arg remaining) remaining nil row nil))",
        "            (when row",
        "            (setq handler-value nil)",
        "            (setq side-effects (append (plist-get row :side-effect-assignments)",
        "                                       (plist-get row :callback-effects)))",
        "            (when (gethash name seen-args)",
        "              (unless (equal name \"--spec-type\")",
        "                (princ (format \"DEPRECATED: argument '%s' specified multiple times, use comma-separated values instead (only last value will be used)\\n\" name))))",
        "            (puthash name t seen-args)",
        "            (let ((environment (plist-get row :environment)))",
        "              (when (and environment (getenv environment))",
        "                (princ (format \"warn: %s environment variable is set, but will be overwritten by command line argument %s\\n\" environment name))))",
        "            (let ((parameter (plist-get row :parameter)))",
        "              (if (plist-get row :takes-value)",
        "                  (let ((count (or (plist-get row :value-count) 1)) values)",
        "                    (dotimes (_ count)",
        "                      (let ((value (pop remaining)))",
        '                        (unless value (user-error "error while handling argument \\\"%s\\\": expected value for argument" name))',
        "                        (setq value",
        "                              (if (and (equal program \"llama-bench\")",
        "                                       (equal (plist-get row :value-transform)",
        "                                              \"bench-tensor-buffer-overrides\")",
        "                                       (or (member \"-h\" remaining)",
        "                                           (member \"--help\" remaining)))",
        "                                  value",
        "                                (nl-llm-args--parse-option-value row value name program)))",
        "                        (push value values)))",
        "                    (setq values (nreverse values))",
        "                    (setq handler-value (if (= count 1) (car values) values))",
        "                    (if (plist-get row :parameter-keys)",
        "                        (cl-mapc (lambda (key value)",
        "                                  (setq result (plist-put result key value)))",
        "                                (plist-get row :parameter-keys) values)",
        "                      (let ((parsed-values (if (= count 1) (car values) values)))",
        "                        (if (and (eq parsed-values :skip)",
        '                                 (equal (plist-get row :value-transform) "conditional-float-min-one")',
        "                                 (not (plist-member result parameter)))",
        "                            (setq result (plist-put result parameter",
        "                                                   (nl-llm-args--float32-round",
        "                                                    (string-to-number (plist-get row :default-text))))))",
        "                        (unless (eq parsed-values :skip)",
        "                        (if (and (consp parsed-values) (eq (car parsed-values) :template-kwargs))",
        "                            (setq result (nl-llm-args--store-handler-value result parameter parsed-values))",
        "                          (if (or (plist-get row :append-values)",
        "                                (member (plist-get row :value-transform)",
        "                                        '(\"spec-types\" \"dry-sequence-breaker\")))",
        "                            (let ((previous (or (plist-get result parameter)",
        "                                                (and (equal (plist-get row :value-transform) \"spec-types\") '(0))))",
        "                                  (new-values (cond",
        "                                               ((equal (plist-get row :value-transform) \"dry-sequence-breaker\")",
        "                                                (if (equal parsed-values \"none\") nil (list parsed-values)))",
        "                                               ((and (null parsed-values)",
        "                                                     (member (plist-get row :value-transform)",
        "                                                             '(\"int-list\" \"csv-nonempty-list\" \"bench-int-range\"",
        "                                                               \"bench-int-range-negative\"))) nil)",
        "                                               ((and (listp parsed-values) parsed-values) parsed-values)",
        "                                               (t (list parsed-values)))))",
        "                              (when (or previous new-values)",
        "                                (setq result",
        "                                      (plist-put result parameter",
        "                                               (if (equal (plist-get row :value-transform) \"dry-sequence-breaker\")",
        "                                                   (if (equal parsed-values \"none\") nil",
        "                                                     (append (or previous nil) new-values))",
        "                                                 (if previous",
        "                                                     (append (if (listp previous) previous (list previous))",
        "                                                             new-values)",
        "                                                   new-values))))))",
        "                          (setq result (plist-put result parameter parsed-values))))))))",
        "                (let ((assignments (plist-get row :constant-assignments)))",
        "                  (if assignments",
        "                      (dolist (assignment assignments)",
        "                        (setq result (plist-put result (car assignment)",
        "                                               (cdr assignment))))",
        "                    (let ((value (if (member name (plist-get row :negated))",
        "                                     (not (plist-get row :positive-value))",
        "                                   (plist-get row :positive-value))))",
        "                      (setq handler-value value)",
        "                      (setq result (plist-put result parameter value)))))))))",
        "      (setq result (nl-llm-args--apply-side-effects result side-effects handler-value)))",
        "    (when (equal program \"llama-bench\")",
        "      (dolist (row nl-llm-args-option-table)",
        "        (let ((parameter (plist-get row :parameter))",
        "              (default (plist-get row :default-text))",
        "              (transform (plist-get row :value-transform))",
        "              (validator (plist-get row :validator)))",
        "          (when (and (member program (plist-get row :programs))",
        "                     (or (not (plist-member result parameter))",
        "                         (null (plist-get result parameter)))",
        "                     (stringp default) (not (equal default \"unused\"))",
        "                     (or (member transform '(\"bench-int-range\" \"bench-int-range-negative\" \"bench-string-list\"))",
        "                         (equal validator \"bench-stoi\")))",
        "            (setq result",
        "                  (plist-put result parameter",
        "                             (nl-llm-args--parse-option-value",
        "                              row default (car (plist-get row :names)) program)))))))",
        "    (when (equal program \"llama-gguf-split\")",
        "      (unless (or (gethash \"--help\" seen-args)",
        "                  (gethash \"--version\" seen-args)",
        "                  (= (length positionals) 2))",
        "        (user-error \"error: bad arguments\"))",
        "      (when (= (length positionals) 2)",
        "        (setq result (plist-put result :input (car positionals)))",
        "        (setq result (plist-put result :output (cadr positionals)))",
        "        (unless (file-readable-p (car positionals))",
        "          (user-error \"gguf_split:  failed to open input GGUF from %s\"",
        "                      (car positionals)))))",
        "    (nl-llm-args--final-checks (nl-llm-args--resolve-thread-counts result) program)))",
        "",
        "(provide 'nl-llm-args)",
        ";;; nl-llm-args.el ends here",
        "",
    ])
    (ROOT / "lisp/nl-llm-args.el").write_text(generated, encoding="utf-8")
    print(f"options={len(options)} unique_names={len(set(n for row, _, _ in options for n in row))} programs={len(program_names)}")


if __name__ == "__main__":
    main()
