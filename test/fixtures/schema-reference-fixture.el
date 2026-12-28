;;; schema-reference-fixture.el --- generated reference data -*- lexical-binding: t; -*-
(setq nl-llm-schema-reference-fixture
  '(
    ("minimum-zero" "{\"type\":\"integer\",\"minimum\":0}" "root ::= ([0] | [1-9] [0-9]{0,15})\nspace ::= | \" \" | \"\\n\"{1,2} [ \\t]{0,20}\n")
    ("minimum-one" "{\"type\":\"integer\",\"minimum\":1}" "root ::= ([1-9] [0-9]{0,15})\nspace ::= | \" \" | \"\\n\"{1,2} [ \\t]{0,20}\n")
    ("minimum-three" "{\"type\":\"integer\",\"minimum\":3}" "root ::= ([1-2] [0-9]{1,15} | [3-9] [0-9]{0,15})\nspace ::= | \" \" | \"\\n\"{1,2} [ \\t]{0,20}\n")
    ("minimum-nine" "{\"type\":\"integer\",\"minimum\":9}" "root ::= ([1-8] [0-9]{1,15} | [9] [0-9]{0,15})\nspace ::= | \" \" | \"\\n\"{1,2} [ \\t]{0,20}\n")
    ("minimum-ten" "{\"type\":\"integer\",\"minimum\":10}" "root ::= ([1] ([0-9]{1,15}) | [2-9] [0-9]{1,15})\nspace ::= | \" \" | \"\\n\"{1,2} [ \\t]{0,20}\n")
    ))
