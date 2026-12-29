;;; grammar-lazy-reference-fixture.el --- b13726 trigger data -*- lexical-binding: t; -*-
(setq nl-llm-grammar-lazy-reference-fixture
  '(
    ("tool:([a-z]+)" "call tool:open" 10)
    ("^JSON:(.*)$" "JSON:{\"ok\":true}" 5)
    ("x()([a-z]+)" "xabc" 1)
    ("^tool:(.*)$" "prefix tool:open" -1)
    ("^tool:([a-z]+)$" "tool:open\n" -1)
    ("trigger" "prefix trigger suffix" 7)
    ("\u65e5" "prefix \u65e5 suffix" 7)
    ))
(setq nl-llm-grammar-lazy-token-reference-fixture
  '(
    ("token" 1)
    ("utf8" 1)
    ("opaque" 0)
    ))
