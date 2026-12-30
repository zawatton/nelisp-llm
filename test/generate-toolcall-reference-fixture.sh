#!/usr/bin/env bash
set -euo pipefail
. /tmp/nelisp-cloud/env
. /tmp/llm/env.sh
ref=${LLAMA_TEST_CHAT_PEG:-/tmp/llama-ref/build/bin/test-chat-peg-parser}
test -x "$ref"
out=$(mktemp)
auto=$(mktemp)
template=$(mktemp)
chat=$(mktemp)
random=$(mktemp)
oracle=$(mktemp)
json=$(mktemp)
python_peg=$(mktemp)
dsml=$(mktemp)
dsml_oracle=$(mktemp)
reasoning=$(mktemp)
reasoning_oracle=$(mktemp)
lfm2=$(mktemp)
lfm2_oracle=$(mktemp)
kimi=$(mktemp)
kimi_oracle=$(mktemp)
token_trigger=$(mktemp)
token_only_trigger=$(mktemp)
token_long_trigger=$(mktemp)
multi_token_trigger=$(mktemp)
token_sequence_trigger=$(mktemp)
token_failure_trigger=$(mktemp)
json_random=$(mktemp)
python_normalization=$(mktemp)
cohere_markdown=$(mktemp)
mistral_json=$(mktemp)
minicpm5=$(mktemp)
gigachat_v3=$(mktemp)
apertus=$(mktemp)
inkling=$(mktemp)
ministral3=$(mktemp)
k2_horizon=$(mktemp)
kimi_k3=$(mktemp)
ling3=$(mktemp)
deepseek_dsml=$(mktemp)
deepseek_v4=$(mktemp)
deepseek_v41=$(mktemp)
functionary_v32=$(mktemp)
functionary_nonparallel=$(mktemp)
harmony_xml=$(mktemp)
harmony_xml_grammar=$(mktemp)
harmony_xml_grammar_output=$(mktemp)
olala=$(mktemp)
llm_jp_harmony=$(mktemp)
translate_gemma=$(mktemp)
minimax_m3=$(mktemp)
minimax_m3_output=$(mktemp)
gemma4=$(mktemp)
trap 'rm -f "$out" "$auto" "$template" "$chat" "$random" "$oracle" "$json" "$python_peg" "$dsml" "$dsml_oracle" "$reasoning" "$reasoning_oracle" "$lfm2" "$lfm2_oracle" "$kimi" "$kimi_oracle" "$token_trigger" "$token_only_trigger" "$token_long_trigger" "$multi_token_trigger" "$token_sequence_trigger" "$token_failure_trigger" "$json_random" "$python_normalization" "$cohere_markdown" "$mistral_json" "$minicpm5" "$gigachat_v3" "$apertus" "$inkling" "$ministral3" "$k2_horizon" "$kimi_k3" "$ling3" "$deepseek_dsml" "$deepseek_v4" "$deepseek_v41" "$functionary_v32" "$functionary_nonparallel" "$harmony_xml" "$harmony_xml_grammar" "$harmony_xml_grammar_output" "$olala" "$llm_jp_harmony" "$translate_gemma" "$minimax_m3" "$minimax_m3_output" "$gemma4" "$random.json"' EXIT
"$ref" >"$out"
grep -q '^failures *: 0$' "$out"
# The reference test prints wall-clock benchmark numbers; normalize only those
# fields so regenerated fixtures remain reproducible while retaining all cases.
sed -E -i 's/avg=[0-9]+us rate=[0-9]+\/s/avg=<timing>/' "$out"
(cd /tmp/llama-ref/src && /tmp/llama-ref/build/bin/test-chat-auto-parser >"$auto" 2>&1)
grep -q '^failures *: 0$' "$auto"
(cd /tmp/llama-ref/src && /tmp/llama-ref/build/bin/test-chat-template >"$template" 2>&1)
grep -q 'All tests passed successfully' "$template"
(cd /tmp/llama-ref/src && /tmp/llama-ref/build/bin/test-chat >"$chat" 2>&1)
grep -q 'All tests passed!' "$chat"
c++ -std=c++17 -O2 \
  -I/tmp/llama-ref/src/common \
  -I/tmp/llama-ref/src/vendor/nlohmann/.. \
  -I/tmp/llama-ref/src/src/../include \
  -I/tmp/llama-ref/src/ggml/src/../include \
  test/reference-peg-random.cpp \
  -L/tmp/llama-ref/build/bin -Wl,-rpath,/tmp/llama-ref/build/bin \
  /tmp/llama-ref/build/common/libllama-common-base.a \
  -lllama-common -lllama -lggml -lggml-cpu -lggml-base -o "$oracle"
"$oracle" >"$random"
test "$(wc -l < "$random")" -eq 3009
c++ -std=c++17 -O2 \
  -I/tmp/llama-ref/src/common \
  -I/tmp/llama-ref/src/vendor/nlohmann/.. \
  -I/tmp/llama-ref/src/src/../include \
  -I/tmp/llama-ref/src/ggml/src/../include \
  test/reference-peg-json.cpp \
  -L/tmp/llama-ref/build/bin -Wl,-rpath,/tmp/llama-ref/build/bin \
  /tmp/llama-ref/build/common/libllama-common-base.a \
  -lllama-common -lllama -lggml -lggml-cpu -lggml-base -o "$json"
"$json" >"$random.json"
test "$(wc -l < "$random.json")" -eq 18
c++ -std=c++17 -O2 \
  -I/tmp/llama-ref/src/common \
  -I/tmp/llama-ref/src/vendor/nlohmann/.. \
  -I/tmp/llama-ref/src/src/../include \
  -I/tmp/llama-ref/src/ggml/src/../include \
  test/reference-python-peg.cpp \
  -L/tmp/llama-ref/build/bin -Wl,-rpath,/tmp/llama-ref/build/bin \
  /tmp/llama-ref/build/common/libllama-common-base.a \
  -lllama-common -lllama -lggml -lggml-cpu -lggml-base -o "$python_peg"
"$python_peg" >test/fixtures/llama-b13726-python-peg.tsv
c++ -std=c++17 -O2 \
  -I/tmp/llama-ref/src/common \
  -I/tmp/llama-ref/src/vendor/nlohmann/.. \
  -I/tmp/llama-ref/src/src/../include \
  -I/tmp/llama-ref/src/ggml/src/../include \
  test/reference-dsml.cpp \
  -L/tmp/llama-ref/build/bin -Wl,-rpath,/tmp/llama-ref/build/bin \
  /tmp/llama-ref/build/common/libllama-common-base.a \
  -lllama-common -lllama -lggml -lggml-cpu -lggml-base -o "$dsml_oracle"
"$dsml_oracle" >"$dsml"
test "$(wc -l < "$dsml")" -eq 3
c++ -std=c++17 -O2 \
  -I/tmp/llama-ref/src/common \
  -I/tmp/llama-ref/src/vendor/nlohmann/.. \
  -I/tmp/llama-ref/src/src/../include \
  -I/tmp/llama-ref/src/ggml/src/../include \
  test/reference-reasoning.cpp \
  -L/tmp/llama-ref/build/bin -Wl,-rpath,/tmp/llama-ref/build/bin \
  /tmp/llama-ref/build/common/libllama-common-base.a \
  -lllama-common -lllama -lggml -lggml-cpu -lggml-base -o "$reasoning_oracle"
"$reasoning_oracle" >"$reasoning"
c++ -std=c++17 -O2 \
  -I/tmp/llama-ref/src/common \
  -I/tmp/llama-ref/src/vendor/nlohmann/.. \
  -I/tmp/llama-ref/src/src/../include \
  -I/tmp/llama-ref/src/ggml/src/../include \
  test/reference-lfm2.cpp \
  -L/tmp/llama-ref/build/bin -Wl,-rpath,/tmp/llama-ref/build/bin \
  /tmp/llama-ref/build/common/libllama-common-base.a \
  -lllama-common -lllama -lggml -lggml-cpu -lggml-base -o "$lfm2_oracle"
"$lfm2_oracle" >"$lfm2"
test "$(wc -l < "$lfm2")" -eq 4
c++ -std=c++17 -O2 \
  -I/tmp/llama-ref/src/common \
  -I/tmp/llama-ref/src/vendor/nlohmann/.. \
  -I/tmp/llama-ref/src/src/../include \
  -I/tmp/llama-ref/src/ggml/src/../include \
  test/reference-kimi-k2.cpp \
  -L/tmp/llama-ref/build/bin -Wl,-rpath,/tmp/llama-ref/build/bin \
  /tmp/llama-ref/build/common/libllama-common-base.a \
  -lllama-common -lllama -lggml -lggml-cpu -lggml-base -o "$kimi_oracle"
"$kimi_oracle" >"$kimi"
test "$(wc -l < "$kimi")" -eq 2
c++ -std=c++17 -O2 \
  -I/tmp/llama-ref/src/common \
  -I/tmp/llama-ref/src/vendor/nlohmann/.. \
  -I/tmp/llama-ref/src/src/../include \
  -I/tmp/llama-ref/src/ggml/src/../include \
  test/reference-token-trigger.cpp \
  -L/tmp/llama-ref/build/bin -Wl,-rpath,/tmp/llama-ref/build/bin \
  /tmp/llama-ref/build/common/libllama-common-base.a \
  -lllama-common -lllama -lggml -lggml-cpu -lggml-base -o "$token_trigger"
"$token_trigger" >"$token_trigger.gbnf"
c++ -std=c++17 -O2 \
  -I/tmp/llama-ref/src/common \
  -I/tmp/llama-ref/src/vendor/nlohmann/.. \
  -I/tmp/llama-ref/src/src/../include \
  -I/tmp/llama-ref/src/ggml/src/../include \
  test/reference-token-only-trigger.cpp \
  -L/tmp/llama-ref/build/bin -Wl,-rpath,/tmp/llama-ref/build/bin \
  /tmp/llama-ref/build/common/libllama-common-base.a \
  -lllama-common -lllama -lggml -lggml-cpu -lggml-base -o "$token_only_trigger"
"$token_only_trigger" >"$token_only_trigger.gbnf"
c++ -std=c++17 -O2 \
  -I/tmp/llama-ref/src/common \
  -I/tmp/llama-ref/src/vendor/nlohmann/.. \
  -I/tmp/llama-ref/src/src/../include \
  -I/tmp/llama-ref/src/ggml/src/../include \
  test/reference-token-long-trigger.cpp \
  -L/tmp/llama-ref/build/bin -Wl,-rpath,/tmp/llama-ref/build/bin \
  /tmp/llama-ref/build/common/libllama-common-base.a \
  -lllama-common -lllama -lggml -lggml-cpu -lggml-base -o "$token_long_trigger"
"$token_long_trigger" >"$token_long_trigger.gbnf"
c++ -std=c++17 -O2 \
  -I/tmp/llama-ref/src/common \
  -I/tmp/llama-ref/src/vendor/nlohmann/.. \
  -I/tmp/llama-ref/src/src/../include \
  -I/tmp/llama-ref/src/ggml/src/../include \
  test/reference-multi-token-trigger.cpp \
  -L/tmp/llama-ref/build/bin -Wl,-rpath,/tmp/llama-ref/build/bin \
  /tmp/llama-ref/build/common/libllama-common-base.a \
  -lllama-common -lllama -lggml -lggml-cpu -lggml-base -o "$multi_token_trigger"
"$multi_token_trigger" >"$multi_token_trigger.gbnf"
c++ -std=c++17 -O2 \
  -I/tmp/llama-ref/src/common \
  -I/tmp/llama-ref/src/vendor/nlohmann/.. \
  -I/tmp/llama-ref/src/src/../include \
  -I/tmp/llama-ref/src/ggml/src/../include \
  test/reference-token-sequence-trigger.cpp \
  -L/tmp/llama-ref/build/bin -Wl,-rpath,/tmp/llama-ref/build/bin \
  /tmp/llama-ref/build/common/libllama-common-base.a \
  -lllama-common -lllama -lggml -lggml-cpu -lggml-base -o "$token_sequence_trigger"
"$token_sequence_trigger" >"$token_sequence_trigger.gbnf"
c++ -std=c++17 -O2 \
  -I/tmp/llama-ref/src/common \
  -I/tmp/llama-ref/src/vendor/nlohmann/.. \
  -I/tmp/llama-ref/src/src/../include \
  -I/tmp/llama-ref/src/ggml/src/../include \
  test/reference-token-failure-trigger.cpp \
  -L/tmp/llama-ref/build/bin -Wl,-rpath,/tmp/llama-ref/build/bin \
  /tmp/llama-ref/build/common/libllama-common-base.a \
  -lllama-common -lllama -lggml -lggml-cpu -lggml-base -o "$token_failure_trigger"
"$token_failure_trigger" >"$token_failure_trigger.gbnf"
c++ -std=c++17 -O2 \
  -I/tmp/llama-ref/src/common \
  -I/tmp/llama-ref/src/vendor/nlohmann/.. \
  -I/tmp/llama-ref/src/src/../include \
  -I/tmp/llama-ref/src/ggml/src/../include \
  test/reference-peg-json-random.cpp \
  -L/tmp/llama-ref/build/bin -Wl,-rpath,/tmp/llama-ref/build/bin \
  /tmp/llama-ref/build/common/libllama-common-base.a \
  -lllama-common -lllama -lggml -lggml-cpu -lggml-base -o "$json_random"
"$json_random" >test/fixtures/llama-b13726-peg-json-random.tsv
c++ -std=c++17 -O2 test/reference-python-json-normalization.cpp -o "$python_normalization"
"$python_normalization" >test/fixtures/llama-b13726-python-json-normalization.tsv
c++ -std=c++17 -O2 \
  -I/tmp/llama-ref/src/common \
  -I/tmp/llama-ref/src/vendor/nlohmann/.. \
  -I/tmp/llama-ref/src/src/../include \
  -I/tmp/llama-ref/src/ggml/src/../include \
  test/reference-cohere-markdown.cpp \
  -L/tmp/llama-ref/build/bin -Wl,-rpath,/tmp/llama-ref/build/bin \
  /tmp/llama-ref/build/common/libllama-common-base.a \
  -lllama-common -lllama -lggml -lggml-cpu -lggml-base -o "$cohere_markdown"
"$cohere_markdown" >test/fixtures/llama-b13726-cohere-markdown.tsv
c++ -std=c++17 -O2 \
  -I/tmp/llama-ref/src/common \
  -I/tmp/llama-ref/src/vendor/nlohmann/.. \
  -I/tmp/llama-ref/src/src/../include \
  -I/tmp/llama-ref/src/ggml/src/../include \
  test/reference-mistral-json-tools.cpp \
  -L/tmp/llama-ref/build/bin -Wl,-rpath,/tmp/llama-ref/build/bin \
  /tmp/llama-ref/build/common/libllama-common-base.a \
  -lllama-common -lllama -lggml -lggml-cpu -lggml-base -o "$mistral_json"
"$mistral_json" >test/fixtures/llama-b13726-mistral-json-tools.tsv
c++ -std=c++17 -O2 \
  -I/tmp/llama-ref/src/common \
  -I/tmp/llama-ref/src/vendor/nlohmann/.. \
  -I/tmp/llama-ref/src/src/../include \
  -I/tmp/llama-ref/src/ggml/src/../include \
  test/reference-minicpm5.cpp \
  -L/tmp/llama-ref/build/bin -Wl,-rpath,/tmp/llama-ref/build/bin \
  /tmp/llama-ref/build/common/libllama-common-base.a \
  -lllama-common -lllama -lggml -lggml-cpu -lggml-base -o "$minicpm5"
"$minicpm5" >test/fixtures/llama-b13726-minicpm5.tsv
c++ -std=c++17 -O2 \
  -I/tmp/llama-ref/src/common \
  -I/tmp/llama-ref/src/vendor/nlohmann/.. \
  -I/tmp/llama-ref/src/src/../include \
  -I/tmp/llama-ref/src/ggml/src/../include \
  test/reference-gigachat-v3.cpp \
  -L/tmp/llama-ref/build/bin -Wl,-rpath,/tmp/llama-ref/build/bin \
  /tmp/llama-ref/build/common/libllama-common-base.a \
  -lllama-common -lllama -lggml -lggml-cpu -lggml-base -o "$gigachat_v3"
"$gigachat_v3" >test/fixtures/llama-b13726-gigachat-v3.tsv
c++ -std=c++17 -O2 \
  -I/tmp/llama-ref/src/common \
  -I/tmp/llama-ref/src/vendor/nlohmann/.. \
  -I/tmp/llama-ref/src/src/../include \
  -I/tmp/llama-ref/src/ggml/src/../include \
  test/reference-apertus.cpp \
  -L/tmp/llama-ref/build/bin -Wl,-rpath,/tmp/llama-ref/build/bin \
  /tmp/llama-ref/build/common/libllama-common-base.a \
  -lllama-common -lllama -lggml -lggml-cpu -lggml-base -o "$apertus"
"$apertus" >test/fixtures/llama-b13726-apertus.tsv
c++ -std=c++17 -O2 \
  -I/tmp/llama-ref/src/common \
  -I/tmp/llama-ref/src/vendor/nlohmann/.. \
  -I/tmp/llama-ref/src/src/../include \
  -I/tmp/llama-ref/src/ggml/src/../include \
  test/reference-inkling.cpp \
  -L/tmp/llama-ref/build/bin -Wl,-rpath,/tmp/llama-ref/build/bin \
  /tmp/llama-ref/build/common/libllama-common-base.a \
  -lllama-common -lllama -lggml -lggml-cpu -lggml-base -o "$inkling"
"$inkling" >test/fixtures/llama-b13726-inkling.tsv
c++ -std=c++17 -O2 \
  -I/tmp/llama-ref/src/common \
  -I/tmp/llama-ref/src/vendor/nlohmann/.. \
  -I/tmp/llama-ref/src/src/../include \
  -I/tmp/llama-ref/src/ggml/src/../include \
  test/reference-ministral3.cpp \
  -L/tmp/llama-ref/build/bin -Wl,-rpath,/tmp/llama-ref/build/bin \
  /tmp/llama-ref/build/common/libllama-common-base.a \
  -lllama-common -lllama -lggml -lggml-cpu -lggml-base -o "$ministral3"
"$ministral3" >test/fixtures/llama-b13726-ministral3.tsv
c++ -std=c++17 -O2 \
  -I/tmp/llama-ref/src/common \
  -I/tmp/llama-ref/src/vendor/nlohmann/.. \
  -I/tmp/llama-ref/src/src/../include \
  -I/tmp/llama-ref/src/ggml/src/../include \
  test/reference-k2-horizon.cpp \
  -L/tmp/llama-ref/build/bin -Wl,-rpath,/tmp/llama-ref/build/bin \
  /tmp/llama-ref/build/common/libllama-common-base.a \
  -lllama-common -lllama -lggml -lggml-cpu -lggml-base -o "$k2_horizon"
"$k2_horizon" >test/fixtures/llama-b13726-k2-horizon.tsv
c++ -std=c++17 -O2 \
  -I/tmp/llama-ref/src/common \
  -I/tmp/llama-ref/src/vendor/nlohmann/.. \
  -I/tmp/llama-ref/src/src/../include \
  -I/tmp/llama-ref/src/ggml/src/../include \
  test/reference-kimi-k3.cpp \
  -L/tmp/llama-ref/build/bin -Wl,-rpath,/tmp/llama-ref/build/bin \
  /tmp/llama-ref/build/common/libllama-common-base.a \
  -lllama-common -lllama -lggml -lggml-cpu -lggml-base -o "$kimi_k3"
"$kimi_k3" >test/fixtures/llama-b13726-kimi-k3.tsv
c++ -std=c++17 -O2 \
  -I/tmp/llama-ref/src/common \
  -I/tmp/llama-ref/src/vendor/nlohmann/.. \
  -I/tmp/llama-ref/src/src/../include \
  -I/tmp/llama-ref/src/ggml/src/../include \
  test/reference-ling3.cpp \
  -L/tmp/llama-ref/build/bin -Wl,-rpath,/tmp/llama-ref/build/bin \
  /tmp/llama-ref/build/common/libllama-common-base.a \
  -lllama-common -lllama -lggml -lggml-cpu -lggml-base -o "$ling3"
"$ling3" >test/fixtures/llama-b13726-ling3.tsv
c++ -std=c++17 -O2 \
  -I/tmp/llama-ref/src/common \
  -I/tmp/llama-ref/src/vendor/nlohmann/.. \
  -I/tmp/llama-ref/src/src/../include \
  -I/tmp/llama-ref/src/ggml/src/../include \
  test/reference-deepseek-dsml.cpp \
  -L/tmp/llama-ref/build/bin -Wl,-rpath,/tmp/llama-ref/build/bin \
  /tmp/llama-ref/build/common/libllama-common-base.a \
  -lllama-common -lllama -lggml -lggml-cpu -lggml-base -o "$deepseek_dsml"
"$deepseek_dsml" >test/fixtures/llama-b13726-deepseek-dsml.tsv
c++ -std=c++17 -O2 \
  -I/tmp/llama-ref/src/common \
  -I/tmp/llama-ref/src/vendor/nlohmann/.. \
  -I/tmp/llama-ref/src/src/../include \
  -I/tmp/llama-ref/src/ggml/src/../include \
  test/reference-deepseek-v4.cpp \
  -L/tmp/llama-ref/build/bin -Wl,-rpath,/tmp/llama-ref/build/bin \
  /tmp/llama-ref/build/common/libllama-common-base.a \
  -lllama-common -lllama -lggml -lggml-cpu -lggml-base -o "$deepseek_v4"
"$deepseek_v4" >test/fixtures/llama-b13726-deepseek-v4.tsv
c++ -std=c++17 -O2 \
  -I/tmp/llama-ref/src/common \
  -I/tmp/llama-ref/src/vendor/nlohmann/.. \
  -I/tmp/llama-ref/src/src/../include \
  -I/tmp/llama-ref/src/ggml/src/../include \
  test/reference-deepseek-v41.cpp \
  -L/tmp/llama-ref/build/bin -Wl,-rpath,/tmp/llama-ref/build/bin \
  /tmp/llama-ref/build/common/libllama-common-base.a \
  -lllama-common -lllama -lggml -lggml-cpu -lggml-base -o "$deepseek_v41"
"$deepseek_v41" >test/fixtures/llama-b13726-deepseek-v41.tsv
c++ -std=c++17 -O2 \
  -I/tmp/llama-ref/src/common \
  -I/tmp/llama-ref/src/vendor/nlohmann/.. \
  -I/tmp/llama-ref/src/src/../include \
  -I/tmp/llama-ref/src/ggml/src/../include \
  test/reference-functionary-v3-2.cpp \
  -L/tmp/llama-ref/build/bin -Wl,-rpath,/tmp/llama-ref/build/bin \
  /tmp/llama-ref/build/common/libllama-common-base.a \
  -lllama-common -lllama -lggml -lggml-cpu -lggml-base -o "$functionary_v32"
"$functionary_v32" >test/fixtures/llama-b13726-functionary-v3-2.tsv
c++ -std=c++17 -O2 \
  -I/tmp/llama-ref/src/common \
  -I/tmp/llama-ref/src/vendor/nlohmann/.. \
  -I/tmp/llama-ref/src/src/../include \
  -I/tmp/llama-ref/src/ggml/src/../include \
  test/reference-functionary-nonparallel.cpp \
  -L/tmp/llama-ref/build/bin -Wl,-rpath,/tmp/llama-ref/build/bin \
  /tmp/llama-ref/build/common/libllama-common-base.a \
  -lllama-common -lllama -lggml -lggml-cpu -lggml-base -o "$functionary_nonparallel"
"$functionary_nonparallel" >test/fixtures/llama-b13726-functionary-nonparallel.tsv
c++ -std=c++17 -O2 \
  -I/tmp/llama-ref/src/common \
  -I/tmp/llama-ref/src/vendor/nlohmann/.. \
  -I/tmp/llama-ref/src/src/../include \
  -I/tmp/llama-ref/src/ggml/src/../include \
  test/reference-harmony-xml.cpp \
  -L/tmp/llama-ref/build/bin -Wl,-rpath,/tmp/llama-ref/build/bin \
  /tmp/llama-ref/build/common/libllama-common-base.a \
  -lllama-common -lllama -lggml -lggml-cpu -lggml-base -o "$harmony_xml"
"$harmony_xml" >test/fixtures/llama-b13726-harmony-xml.tsv
"$harmony_xml" --nonparallel >test/fixtures/llama-b13726-harmony-xml-nonparallel.tsv
c++ -std=c++17 -O2 \
  -I/tmp/llama-ref/src/common \
  -I/tmp/llama-ref/src/vendor/nlohmann/.. \
  -I/tmp/llama-ref/src/src/../include \
  -I/tmp/llama-ref/src/ggml/src/../include \
  test/reference-harmony-xml-grammar.cpp \
  -L/tmp/llama-ref/build/bin -Wl,-rpath,/tmp/llama-ref/build/bin \
  /tmp/llama-ref/build/common/libllama-common-base.a \
  -lllama-common -lllama -lggml -lggml-cpu -lggml-base -o "$harmony_xml_grammar"
"$harmony_xml_grammar" >"$harmony_xml_grammar_output"
awk -F '\t' '$1 != "random" && $1 != "schema-random"' "$harmony_xml_grammar_output" >test/fixtures/llama-b13726-harmony-xml-integer-grammar.txt
awk -F '\t' '$1 == "schema-error" { print; next }
  $1 == "schema-random" &&
  (($3 >= 200) || ($3 >= 100 && $3 < 112)) && !seen[$4]++ { print }' \
  "$harmony_xml_grammar_output" >test/fixtures/llama-b13726-harmony-xml-schema-random.tsv
c++ -std=c++17 -O2 \
  -I/tmp/llama-ref/src/common \
  -I/tmp/llama-ref/src/vendor/nlohmann/.. \
  -I/tmp/llama-ref/src/src/../include \
  -I/tmp/llama-ref/src/ggml/src/../include \
  test/reference-harmony-xml-schema-parse.cpp \
  -L/tmp/llama-ref/build/bin -Wl,-rpath,/tmp/llama-ref/build/bin \
  /tmp/llama-ref/build/common/libllama-common-base.a \
  -lllama-common -lllama -lggml -lggml-cpu -lggml-base -o "$harmony_xml_grammar"
"$harmony_xml_grammar" >test/fixtures/llama-b13726-harmony-xml-schema-parse.tsv
c++ -std=c++17 -O2 \
  -I/tmp/llama-ref/src/common \
  -I/tmp/llama-ref/src/vendor/nlohmann/.. \
  -I/tmp/llama-ref/src/src/../include \
  -I/tmp/llama-ref/src/ggml/src/../include \
  test/reference-olala.cpp \
  -L/tmp/llama-ref/build/bin -Wl,-rpath,/tmp/llama-ref/build/bin \
  /tmp/llama-ref/build/common/libllama-common-base.a \
  -lllama-common -lllama -lggml -lggml-cpu -lggml-base -o "$olala"
"$olala" >test/fixtures/llama-b13726-olala.tsv
c++ -std=c++17 -O2 \
  -I/tmp/llama-ref/src/common \
  -I/tmp/llama-ref/src/vendor/nlohmann/.. \
  -I/tmp/llama-ref/src/src/../include \
  -I/tmp/llama-ref/src/ggml/src/../include \
  test/reference-llm-jp-harmony.cpp \
  -L/tmp/llama-ref/build/bin -Wl,-rpath,/tmp/llama-ref/build/bin \
  /tmp/llama-ref/build/common/libllama-common-base.a \
  -lllama-common -lllama -lggml -lggml-cpu -lggml-base -o "$llm_jp_harmony"
"$llm_jp_harmony" >test/fixtures/llama-b13726-llm-jp-harmony.tsv
c++ -std=c++17 -O2 \
  -I/tmp/llama-ref/src/common \
  -I/tmp/llama-ref/src/vendor/nlohmann/.. \
  -I/tmp/llama-ref/src/src/../include \
  -I/tmp/llama-ref/src/ggml/src/../include \
  test/reference-translate-gemma.cpp \
  -L/tmp/llama-ref/build/bin -Wl,-rpath,/tmp/llama-ref/build/bin \
  /tmp/llama-ref/build/common/libllama-common-base.a \
  -lllama-common -lllama -lggml -lggml-cpu -lggml-base -o "$translate_gemma"
"$translate_gemma" >test/fixtures/llama-b13726-translate-gemma.tsv
c++ -std=c++17 -O2 \
  -I/tmp/llama-ref/src/common \
  -I/tmp/llama-ref/src/vendor/nlohmann/.. \
  -I/tmp/llama-ref/src/src/../include \
  -I/tmp/llama-ref/src/ggml/src/../include \
  test/reference-minimax-m3.cpp \
  -L/tmp/llama-ref/build/bin -Wl,-rpath,/tmp/llama-ref/build/bin \
  /tmp/llama-ref/build/common/libllama-common-base.a \
  -lllama-common -lllama -lggml -lggml-cpu -lggml-base -o "$minimax_m3"
"$minimax_m3" >"$minimax_m3_output"
awk 'NR <= 511' "$minimax_m3_output" >test/fixtures/llama-b13726-minimax-m3-1.tsv
awk 'NR > 511' "$minimax_m3_output" >test/fixtures/llama-b13726-minimax-m3-2.tsv
c++ -std=c++17 -O2 \
  -I/tmp/llama-ref/src/common \
  -I/tmp/llama-ref/src/vendor/nlohmann/.. \
  -I/tmp/llama-ref/src/src/../include \
  -I/tmp/llama-ref/src/ggml/src/../include \
  test/reference-gemma4.cpp \
  -L/tmp/llama-ref/build/bin -Wl,-rpath,/tmp/llama-ref/build/bin \
  /tmp/llama-ref/build/common/libllama-common-base.a \
  -lllama-common -lllama -lggml -lggml-cpu -lggml-base -o "$gemma4"
"$gemma4" >test/fixtures/llama-b13726-gemma4.tsv
mkdir -p test/fixtures
cp "$out" test/fixtures/llama-b13726-chat-peg.txt
cp "$auto" test/fixtures/llama-b13726-chat-auto-parser.txt
cp "$template" test/fixtures/llama-b13726-chat-template.txt
cp "$chat" test/fixtures/llama-b13726-chat.txt
cp "$random" test/fixtures/llama-b13726-peg-random.tsv
cp "$random.json" test/fixtures/llama-b13726-peg-json.tsv
cp "$dsml" test/fixtures/llama-b13726-dsml.tsv
cp "$reasoning" test/fixtures/llama-b13726-reasoning.tsv
cp "$lfm2" test/fixtures/llama-b13726-lfm2.tsv
cp "$kimi" test/fixtures/llama-b13726-kimi-k2.tsv
cp "$token_trigger.gbnf" test/fixtures/llama-b13726-token-trigger.gbnf
cp "$token_only_trigger.gbnf" test/fixtures/llama-b13726-token-only-trigger.gbnf
cp "$token_long_trigger.gbnf" test/fixtures/llama-b13726-token-long-trigger.gbnf
cp "$multi_token_trigger.gbnf" test/fixtures/llama-b13726-multi-token-trigger.gbnf
cp "$token_sequence_trigger.gbnf" test/fixtures/llama-b13726-token-sequence-trigger.gbnf
cp "$token_failure_trigger.gbnf" test/fixtures/llama-b13726-token-failure-trigger.gbnf
head -1 "$random"
wc -c test/fixtures/llama-b13726-chat-*.txt
