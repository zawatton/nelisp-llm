#!/usr/bin/env python3
"""Generate a hand-picked b13726 parity table and reference fixtures."""

import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REF = Path(os.environ["LLAMA_REF"])
BIN = REF / "build/bin/test-chat-template"
CASES = [
    ("empty source", "", {}),
    ("plain literal", "alpha beta", {}),
    ("leading spaces", "  alpha", {}),
    ("literal newline", "a\nb", {}),
    ("literal tab", "a\tb", {}),
    ("UTF-8 literal", "café", {}),
    ("string variable", "{{ name }}", {"name": "Ada"}),
    ("positive integer", "{{ value }}", {"value": 47}),
    ("zero integer", "{{ value }}", {"value": 0}),
    ("negative literal", "{{ -7 }}", {}),
    ("true literal", "{{ true }}", {}),
    ("false literal", "{{ false }}", {}),
    ("missing variable", "{{ absent }}", {}),
    ("dotted member", "{{ user.name }}", {"user": {"name": "Ada"}}),
    ("missing dotted member", "{{ user.absent }}", {"user": {"name": "Ada"}}),
    ("index zero", "{{ items[0] }}", {"items": ["a", "b"]}),
    ("index one", "{{ items[1] }}", {"items": ["a", "b"]}),
    ("index out of range", "{{ items[8] }}", {"items": ["a", "b"]}),
    ("quoted key", "{{ data['x'] }}", {"data": {"x": "ok"}}),
    ("nested index member", "{{ rows[0].name }}", {"rows": [{"name": "Ada"}]}),
    ("addition", "{{ 2 + 3 }}", {}),
    ("multiplication precedence", "{{ 2 + 3 * 4 }}", {}),
    ("parenthesized arithmetic", "{{ (2 + 3) * 4 }}", {}),
    ("subtraction", "{{ 9 - 4 }}", {}),
    ("negative operand", "{{ 8 + -3 }}", {}),
    ("multiplication", "{{ 6 * 7 }}", {}),
    ("division", "{{ 3 / 2 }}", {}),
    ("floor division", "{{ 7 // 2 }}", {}),
    ("modulo", "{{ 7 % 3 }}", {}),
    ("float modulo", "{{ 7.5 % 2 }},{{ c % 2 }},{{ 7.5 % b }},{{ c % 3 }},{{ 6.0 % b }}", {"b": -2, "c": -7.5}),
    ("division infinities and nan", "{{ 1 / 0 }},{{ 1.0 / 0.0 }},{{ 0.0 / 0.0 }}", {}),
    ("float floor division infinities and nan", "{{ 1.0 // 0.0 }},{{ 0.0 // 0.0 }}", {}),
    ("large integer multiplication", "{{ 999999999999999999 * 999999999999999999 }}", {}),
    ("large integer subtraction", "{{ -999999999999999999 - 999999999999999999 }}", {}),
    ("string concatenation", "{{ 'a' ~ 'b' }}", {}),
    ("equal true", "{{ role == 'user' }}", {"role": "user"}),
    ("equal false", "{{ role == 'assistant' }}", {"role": "user"}),
    ("not equal", "{{ role != 'assistant' }}", {"role": "user"}),
    ("greater than", "{{ 4 > 3 }}", {}),
    ("less than", "{{ 3 < 4 }}", {}),
    ("greater or equal", "{{ 4 >= 4 }}", {}),
    ("less or equal", "{{ 4 <= 4 }}", {}),
    ("string comparisons", "{{ 'b' > 'a' }},{{ 'VBD' > 'VB' }},{{ 'a' <= 'a' }},{{ 'Z' < 'a' }},{{ 'ab' >= 'b' }}", {}),
    ("string repetition", "{{ 'ab' * 3 }},{{ 3 * 'ab' }}", {}),
    ("chained comparison", "{{ 1 <= x <= 100 }}", {"x": 42}),
    ("chained comparison short circuit", "{{ 2 < 1 < absent }}", {}),
    ("string membership true", "{{ 'Ad' in name }}", {"name": "Ada"}),
    ("string membership false", "{{ 'xy' in name }}", {"name": "Ada"}),
    ("sequence membership", "{{ 'b' in items }}", {"items": ["a", "b"]}),
    ("object key membership", "{{ 'a' in data }},{{ 'missing' not in data }}", {"data": {"a": 1}}),
    ("numeric boolean array equality", "{{ [0, 1.0, false] == [false, 1, 0.0] }}", {}),
    ("numeric boolean object equality", "{{ {0: 1, none: 2, 1.0: 3, '0': 4, true: 5} == {false: 1, none: 2, 1: 5, '0': 4} }}", {}),
    ("string and array are distinct", "{{ 'a' == [97] }},{{ [97] == 'a' }}", {}),
    ("sameas boolean", "{{ 'yes' if x is sameas(false) }}", {"x": False}),
    ("sameas integer", "{{ 'yes' if x is sameas(1) }}", {"x": 1}),
    ("sameas outside small integer cache", "{{ 'yes' if 257 is sameas(257) else 'no' }}", {}),
    ("sameas object", "{{ 'yes' if x is sameas(x) }}", {"x": {"y": False}}),
    ("sameas undefined", "{{ 'yes' if x is sameas(x) else 'no' }}", {}),
    ("is ne on none", "{{ 'yes' if none is ne(1) }}", {}),
    ("is ne on undefined", "{{ 'yes' if x is ne(1) }}", {}),
    ("is eq on array", "{{ 'yes' if x is eq([1, 2]) }}", {"x": [1, 2]}),
    ("is ne on object", "{{ 'yes' if x is ne({'a': 1}) }}", {"x": {}}),
    ("is ne on boolean", "{{ 'yes' if x is ne(2) }}", {"x": True}),
    ("is lt and gt", "{{ 'yes' if x is lt 3 and x is gt 1 }}", {"x": 2}),
    ("undefined membership", "{{ 'x' in absent }}|{{ 'x' not in absent }}", {}),
    ("and true", "{{ enabled and count > 1 }}", {"enabled": True, "count": 2}),
    ("and false", "{{ enabled and count > 1 }}", {"enabled": False, "count": 2}),
    ("or fallback", "{{ false or 'fallback' }}", {}),
    ("not false", "{{ not false }}", {}),
    ("upper filter", "{{ value|upper }}", {"value": "hello"}),
    ("lower filter", "{{ value|lower }}", {"value": "HELLO"}),
    ("trim filter", "{{ value|trim }}", {"value": "  hi  "}),
    ("strip alias", "{{ value|strip }}", {"value": "  hi  "}),
    ("string length", "{{ value|length }}", {"value": "abcd"}),
    ("array length", "{{ items|length }}", {"items": [1, 2, 3]}),
    ("count alias", "{{ items|count }}", {"items": [1, 2, 3]}),
    ("tojson mapping", "{{ data|tojson }}", {"data": {"a": 1, "b": "ok"}}),
    ("tojson sequence", "{{ items|tojson }}", {"items": [1, "x", True]}),
    ("tojson keyword positional ordering", "{{ data|tojson(indent=2, true) }}",
     {"data": {"accent": "é", "count": 2}}),
    ("tojson floats", "{{ data|tojson }}", {"data": [0.1, 1.0, 100.0, 8.3, 123456789.0, 48.858844, 0.30000000000000004, -0.0, 5.960464477539063e-08]}),
    ("tojson float exponent formatting", "{{ data|tojson }}", {"data": [1e15, 1e16, 0.0001, 0.00001, 1.5e10, -2.5e-7, 5e-324, 1.7976931348623157e308]}),
    ("string filter", "{{ value|string }}", {"value": 12}),
    ("if true", "{% if enabled %}yes{% else %}no{% endif %}", {"enabled": True}),
    ("if false else", "{% if enabled %}yes{% else %}no{% endif %}", {"enabled": False}),
    ("nested if", "{% if outer %}{% if inner %}a{% else %}b{% endif %}{% endif %}",
     {"outer": True, "inner": False}),
    ("sequence loop", "{% for x in items %}[{{ x }}]{% endfor %}", {"items": [1, 2]}),
    ("empty loop", "{% for x in items %}x{% endfor %}", {"items": []}),
    ("string loop", "{% for x in value %}{{ x }}{% endfor %}", {"value": "ab"}),
    ("truthy string", "{% if value %}yes{% else %}no{% endif %}", {"value": "x"}),
    ("falsey zero", "{% if value %}yes{% else %}no{% endif %}", {"value": 0}),
    ("array string coercion representation", "{{ '' ~ data }}", {"data": [1, "two", True]}),
    ("mapping string coercion representation", "{{ '' ~ data }}", {"data": {"a": 1, "b": "two"}}),
    ("mapping key iteration", "{% for key in data %}{{ key }}={{ data[key] }};{% endfor %}",
     {"data": {"a": 1, "b": "ok"}}),
    ("parenthesized conditional expression", "{{ (item if enabled else fallback)|tojson }}",
     {"item": [1, 2], "enabled": True, "fallback": [3]}),
    ("default keyword positional ordering",
     "{{ none|default(boolean=true, 'fallback') }}|"
     "{{ none|default(default='ignored') }}|"
     "{{ none|default('fallback', x=true) }}", {}),
    ("string methods used as filters",
     "{{ '  hi  '|lstrip|rstrip|tojson }}|"
     "{{ 'a-b-c'|split('-', 1)|tojson }}|"
     "{{ 'a-b-c'|rsplit('-', 1)|tojson }}|"
     "{{ 'Ab9'|isalnum }}|{{ 'Alpha'|startswith('Al') }}|"
     "{{ 'Alpha'|endswith('ha') }}|{{ '{}:{}'|format('x', 'y')|tojson }}", {}),
    ("none string and safe filters",
     "{{ none }}|{{ none|string }}|{{ none|safe }}", {}),
    ("array string filter", "{{ [1, 'x']|string }}", {}),
    ("string slice filter arities",
     "{{ 'abcdef'|slice(1, 4, 2) }}|"
     "{{ 'abcdef'|slice(1, 6, 2) }}", {}),
    ("strip keyword chars",
     "{{ '. a._ .'|strip(chars=' .') }}|"
     "{{ '. a._ .'|lstrip(chars=' .') }}|"
     "{{ '. a._ .'|rstrip(chars=' .') }}|"
     "{{ '. a._ .'|strip(chars=none) }}", {}),
    ("attribute sort option keywords",
     "{{ rows|sort(reverse=true, case_sensitive=false, attribute='name')|tojson }}|"
     "{{ rows|min(case_sensitive=false, attribute='name')|tojson }}|"
     "{{ rows|max(case_sensitive=true, attribute='name')|tojson }}|"
     "{{ rows|unique(case_sensitive=false, attribute='name')|tojson }}",
     {"rows": [{"name": "b", "rank": 2}, {"name": "A", "rank": 1},
                {"name": "a", "rank": 3}, {"name": "B", "rank": 4}]}),
    ("join delimiter and attribute keywords",
     "{{ values|join(d=';') }}|{{ rows|join('|', attribute='name') }}|"
     "{{ rows|join(attribute='rank', d=':') }}",
     {"values": ["Ada", 3, "Lin"],
      "rows": [{"name": "Ada", "rank": 3}, {"name": "Lin", "rank": 7}]}),
    ("tojson all option keywords",
     "{{ data|tojson(ensure_ascii=true, indent=1, "
     "separators=[',', ': '], sort_keys=true) }}",
     {"data": {"z": [1, "😀"], "a": {"é": False, "x": None}}}),
    ("tojson empty object", "{{ data|tojson }}", {"data": {}}),
    ("int radix prefixes and float fallback",
     "{{ '0xff'|int(base=16) }}|{{ '+0b101'|int(base=0) }}|"
     "{{ '.5'|int }}|{{ '1e3'|int }}|{{ '1.'|int }}", {}),
    ("float stod string prefixes",
     "{{ '3junk'|float|string }}|{{ '.5'|float|string }}|"
     "{{ 'nan(foo)'|float|string }}|{{ '0x1.8p2'|float|string }}|"
     "{{ '2e+'|float|string }}", {}),
    ("int nonfinite as_int default",
     "{{ 'oops'|int(default=1.0 / 0.0) }}", {}),
    ("sum integer start and mixed numbers",
     "{{ [1, 2, 3]|sum }}|{{ [1, 2, 3]|sum(start=10) }}|"
     "{{ [1.5, 2, -0.5]|sum(start=4) }}", {}),
    ("sum mapping attribute positional and keyword",
     "{{ rows|sum('price', 10) }}|{{ rows|sum(attribute='price') }}|"
     "{{ rows|sum(start=2, attribute='price') }}",
     {"rows": [{"price": 3}, {"price": 7}]}),
    ("sum empty and zero start types",
     "{{ []|sum }}|{{ []|sum(start=2.5)|string }}", {}),
    ("sort mixed scalar comparison and ignored keyword",
     "{{ [1, 10, '2']|sort|tojson }}|"
     "{{ [3, 1]|sort(unexpected=8)|tojson }}", {}),
    ("sort explicit none attribute is missing on records",
     "{{ rows|sort(attribute=none)|tojson }}|"
     "{{ rows|sort(reverse=true, case_sensitive=true, attribute='rank')|tojson }}",
     {"rows": [{"rank": 2}, {"rank": 1}, {"rank": 3}]}),
    ("min max mixed number strings and ignored keyword",
     "{{ [10, 2, '1']|min }}|{{ [10, 2, '1']|max }}|"
     "{{ [3, 1]|min(unexpected=8) }}", {}),
    ("min max explicit none and named attributes",
     "{{ rows|min(attribute=none)|tojson }}|"
     "{{ rows|min(attribute='rank')|tojson }}|"
     "{{ rows|max(case_sensitive=true, attribute='rank')|tojson }}",
     {"rows": [{"rank": 3}, {"rank": 1}, {"rank": 2}]}),
    ("unique numeric string boolean equality classes",
     "{{ [1, 1.0, '1', false, 0, '0']|unique|tojson }}|"
     "{{ [[1], [1.0], [2]]|unique|tojson }}", {}),
    ("unique missing attribute and case sensitivity",
     "{{ rows|unique(attribute=none)|tojson }}|"
     "{{ rows|unique(case_sensitive=true, attribute='name')|tojson }}|"
     "{{ ['A', 'a', 'A']|unique(unexpected=8)|tojson }}",
     {"rows": [{"name": "A"}, {"name": "a"}, {"name": "A"}]}),
    ("unique none receiver uses the empty array builtin",
     "{{ none|unique|tojson }}", {}),
    ("map filter arguments attributes and defaults",
     "{{ ['2', 'bad']|map('int', default=7)|tojson }}|"
     "{{ rows|map(attribute='rank', default=9)|tojson }}|"
     "{{ [1, 2]|map(default=9)|tojson }}|"
     "{{ none|map|tojson }}",
     {"rows": [{"rank": 2}, {}, {"rank": 5}]}),
    ("select reject tests and attribute comparisons",
     "{{ [0, 1, 2, 3]|select('odd')|tojson }}|"
     "{{ [0, 1, 2, 3]|reject('even')|tojson }}|"
     "{{ rows|selectattr('rank', 'ge', 2)|tojson }}|"
     "{{ rows|rejectattr('name', 'equalto', 'A')|tojson }}",
     {"rows": [{"name": "A", "rank": 1}, {"name": "b", "rank": 2},
               {"name": "C", "rank": 3}]}),
    ("select type and missing attribute tests",
     "{{ [1, 'x', none, false]|select('number')|tojson }}|"
     "{{ rows|selectattr('missing', 'undefined')|tojson }}|"
     "{{ [true, false, true]|select('true')|tojson }}|"
     "{{ none|select|tojson }}",
     {"rows": [{"name": "a"}, {"name": "b"}]}),
    ("select numeric and boolean compare plus sameas",
     "{{ [1, 1.0, true, false, 2]|select('equalto', 1)|tojson }}|"
     "{{ [1, 1.0, true, false, 2]|reject('sameas', 1)|tojson }}|"
     "{{ [1, 2, 3, 4]|select('divisibleby', 2)|tojson }}", {}),
    ("reverse ignores extra arguments",
     "{{ [1, 2, 3]|reverse('ignored')|tojson }}", {}),
    ("first last ignore extras on arrays",
     "{{ [1, 2, 3]|first('ignored') }}|"
     "{{ [1, 2, 3]|last('ignored') }}|"
     "{{ []|first|default('empty') }}|"
     "{{ []|last|default('empty') }}", {}),
    ("length counts UTF-8 bytes and object keys",
     "{{ 'café😀'|length }}|{{ 'café😀'|count }}|"
     "{{ data|length }}|{{ []|length }}",
     {"data": {"a": 1, "é": 2}}),
    ("list array copy", "{{ items|list|tojson }}", {"items": [1, "x", True]}),
    ("list mapping keys", "{{ data|list|tojson }}", {"data": {"a": 1, "b": 2}}),
    ("list undefined", "{{ absent|list|tojson }}", {}),
    ("keys values items mapping",
     "{{ data|keys|tojson }}|{{ data|values|tojson }}|{{ data|items|tojson }}",
     {"data": {"a": 1, "b": 2}}),
    ("items none and undefined",
     "{{ none|items|tojson }}|{{ absent|items|tojson }}", {}),
    ("empty mapping filters",
     "{{ data|list|tojson }}|{{ data|keys|tojson }}|"
     "{{ data|values|tojson }}|{{ data|items|tojson }}|"
     "{{ data.dictsort()|tojson }}", {"data": {}}),
    ("join numeric and string arrays",
     "{{ [1, 'x', 2.5]|join('|') }}|{{ ['a', 'b']|join(d=';') }}", {}),
    ("append ignores extra arguments",
     "{% set xs = [1] %}{{ xs.append(2, 3)|tojson }}|{{ xs|tojson }}", {}),
    ("mapping get method and filter",
     "{{ data.get('a') }}|{{ data.get('missing', 'fallback') }}|"
     "{{ data|get('b') }}|{{ data|get('missing', 'other') }}",
     {"data": {"a": 1, "b": 2}}),
    ("abs signed int64 minimum",
     "{{ value|abs }}", {"value": -9223372036854775808}),
    ("abs preserves negative float zero",
     "{{ value|abs|tojson }}", {"value": -0.0}),
    ("tojson converts numeric separators",
     "{{ data|tojson(separators=[1, 2]) }}|"
     "{{ data|tojson(separators='ignored') }}",
     {"data": {"a": 1, "b": 2}}),
    ("tojson separator as_string conversions",
     "{{ data|tojson(separators=[none, ':']) }}|"
     "{{ data|tojson(separators=[true, ':']) }}|"
     "{{ data|tojson(separators=[2.5, ':']) }}|"
     "{{ data|tojson(separators=[[1, 'x'], ':']) }}",
     {"data": {"a": 1, "b": 2}}),
    ("tojson indent narrows to C int",
     "{{ data|tojson(indent=2147483648) }}|"
     "{{ data|tojson(indent=4294967297) }}",
     {"data": {"a": {"b": 1}, "c": 2}}),
    ("tojson boolean options use as_bool",
     "{{ data|tojson(ensure_ascii=1, sort_keys=1) }}|"
     "{{ data|tojson(ensure_ascii=0, sort_keys=0) }}|"
     "{{ data|tojson(ensure_ascii=[1], sort_keys={'x': 1}) }}",
     {"data": {"z": 1, "é": 2}}),
    ("tojson string options use as_bool",
     "{{ data|tojson(ensure_ascii='', sort_keys='') }}|"
     "{{ data|tojson(ensure_ascii='yes', sort_keys='yes') }}",
     {"data": {"z": 1, "é": 2}}),
    ("replace coerces count and ignores extra arguments",
     "{{ 'ab'.replace('a', 'X', true) }}|"
     "{{ 'ab'.replace('a', 'Y', 1.9, 'ignored') }}|"
     "{{ 'ab'.replace('', '_', 2) }}",
     {}),
    ("split converts delimiter and maxsplit via value methods",
     "{{ 'a-b-c'.split(12)|tojson }}|"
     "{{ 'a-b-c'.split('-', true)|tojson }}|"
     "{{ 'a-b-c'.rsplit('-', false)|tojson }}|"
     "{{ 'a-b-c'.split(none)|tojson }}|"
     "{{ 'a-b-c'.rsplit('-', 2.9)|tojson }}",
     {}),
    ("title treats vertical tab and form feed as whitespace",
     "{{ value|title }}",
     {"value": "alpha\vBETA\fGAMMA DELTA"}),
    ("startswith endswith ignore extra arguments",
     "{{ 'abc'.startswith('a', 'ignored') }}|"
     "{{ 'abc'.endswith('bc', 'ignored') }}",
     {}),
    ("strip uses b13726 unicode whitespace",
     "{{ value|strip|tojson }}|{{ value|lstrip|tojson }}|"
     "{{ value|rstrip|tojson }}|{{ value.lstrip()|tojson }}|"
     "{{ value.rstrip()|tojson }}",
     {"value": "\t\n\v\f\r\x1c\x1d\x1e\x1f "
               "\x85\u00a0\u1680\u2000\u2001\u2002\u2003"
               "\u2004\u2005\u2006\u2007\u2008\u2009\u200a"
               "\u2028\u2029\u202f\u205f\u3000x"
               "\t\n\v\f\r\x1c\x1d\x1e\x1f "
               "\x85\u00a0\u1680\u2000\u2001\u2002\u2003"
               "\u2004\u2005\u2006\u2007\u2008\u2009\u200a"
               "\u2028\u2029\u202f\u205f\u3000"}),
    ("macro keyword arguments accept out-of-order input",
     "{% macro greet(first, last, greeting='Hello') %}"
     "{{ greeting }}, {{ first }} {{ last }}{% endmacro %}"
     "{{ greet(last='Smith', first='John') }},"
     "{{ greet(last='Doe', greeting='Hi', first='Jane') }}",
     {}),
    ("macro and filter arguments accept unpacking",
     "{% macro add(a, b, c=0) %}{{ a + b + c }}{% endmacro %}"
     "{{ add(*[1, 2]) }},{{ add(1, **{'b': 2, 'c': 3}) }},"
     "{{ add(*xs, **kw) }}|{{ 'a-b'|replace(*['-', '+']) }}|"
     "{{ data|tojson(**json_options) }}",
     {"xs": [1, 2], "kw": {"c": 5}, "data": {"z": 2, "a": 1},
      "json_options": {"indent": 1, "sort_keys": True}}),
    ("macro binding ignores extras and honors first keyword",
     "{% macro f(x) %}{{ x }}{% endmacro %}"
     "{{ f(1, 2) }}|{{ f(1, x=2) }}|{{ f(x=1, x=2) }}|"
     "{% set fallback = 'early' %}{% macro defaulted(x=fallback) %}"
     "{{ x }}{% endmacro %}{% set fallback = 'late' %}{{ defaulted() }}", {}),
    ("caller accepts keyword arguments",
     "{% macro invoke() %}{{ caller(name='Ada') }}{% endmacro %}"
     "{% call(name) invoke() %}{{ name }}{% endcall %}", {}),
    ("caller ignores extra arguments",
     "{% macro invoke() %}{{ caller('ignored') }}{% endmacro %}"
     "{% call invoke() %}body{% endcall %}", {}),
    ("caller argument slots match macro binding",
     "{% macro invoke() %}{{ caller(1, 2) }}|{{ caller(1, 2, 3) }}|"
     "{{ caller(1, first=2) }}|{{ caller(first=1, first=2) }}"
     "{% endmacro %}{% call(first) invoke() %}{{ first }}{% endcall %}", {}),
    # Direct cases from src/tests/test-jinja.cpp's indent section.
    ("indent standard subsequent lines",
     "{{ data|indent(2) }}", {"data": "foo\nbar"}),
    ("indent first and subsequent lines",
     "{{ data|indent(width=3,first=true) }}", {"data": "foo\nbar"}),
    ("indent blank and first lines",
     "{{ data|indent(width=5,blank=true,first=true) }}",
     {"data": "foo\n\nbar"}),
    ("indent default width",
     "{{ data|indent() }}", {"data": "foo\nbar"}),
    ("indent single line",
     "{{ data|indent }}", {"data": "foo"}),
    ("indent trailing newline blank",
     "{{ data|indent(blank=true) }}", {"data": "foo\n"}),
    ("indent leading newline",
     "{{ data|indent(2) }}", {"data": "\nfoo"}),
    ("indent leading blank lines",
     "{{ data|indent(2) }}", {"data": "\n\nfoo\nbar"}),
    ("indent blank with leading blank lines",
     "{{ data|indent(2, blank=true) }}", {"data": "\n\nfoo"}),
    ("indent first with leading newline",
     "{{ data|indent(2, first=true) }}", {"data": "\nfoo"}),
    ("indent first and blank with leading lines",
     "{{ data|indent(2, first=true, blank=true) }}", {"data": "\n\nfoo"}),
    ("indent only newlines",
     "{{ data|indent(2) }}", {"data": "\n\n"}),
    ("indent blank only newlines",
     "{{ data|indent(2, blank=true) }}", {"data": "\n\n"}),
    ("indent first only newlines",
     "{{ data|indent(2, first=true) }}", {"data": "\n\n"}),
    ("indent custom string width",
     "{{ data|indent(width='>>>>') }}", {"data": "foo\nbar"}),
    ("reference backspace formfeed vertical-tab escapes",
     r"""{{ "\b" }}|{{ "\f" }}|{{ "\v" }}""", {}),
    ("reference hexadecimal escape consumes two digits",
     r"""{{ '\xE9' }}|{{ '\x414' }}""", {}),
    ("safe filter on undefined", "{{ absent|safe }}", {}),
    ("trim filter on undefined", "{{ absent|trim }}", {}),
    ("range converts later numeric and Boolean arguments",
     "{{ range(4, false)|tojson }}|{{ range(4, 1.5)|tojson }}|{{ range(0, 5, 2.5)|tojson }}", {}),
    ("dict preserves numeric keys and numeric key equality",
     "{{ dict([[1, 'x']])[1] }}|{{ dict([[true, 't'], [1, 'i']])|tojson }}|{{ dict([[true, 't']])[1] }}|{{ dict([[false, 'f']])[0] }}", {}),
    ("tuple keys preserve tuple identity and representation",
     "{{ dict([[(1, 2), 'tuple']])|tojson }}|{{ dict([[(1, 2), 'tuple']])[(1, 2)] }}|{{ (1, 2)|string }}", {}),
    ("sum explicit undefined start defaults to zero",
     "{{ [1, 2]|sum(start=absent) }}", {}),
    ("tuple and array identity across sequence filters",
     "{{ (1, 2) == [1, 2] }}|{{ ((1, 2)|reverse) == (2, 1) }}|"
     "{{ ((2, 1)|sort) == (1, 2) }}|"
     "{{ ((1, 2)|map('int')) == (1, 2) }}|"
     "{{ (1, 2)|slice(0, 2, 1) == (1, 2) }}|"
     "{{ ((1, 1, 2)|unique) == [1, 2] }}|"
     "{{ ((1, 1, 2)|unique) == (1, 2) }}", {}),
    ("empty tuple distinct from empty array",
     "{{ () == [] }}|{{ ()|string }}|{{ ()|tojson }}|{{ ()|length }}|"
     "{{ 'x' if () else 'empty' }}|{{ ()|reverse == () }}|"
     "{{ ()|sort == () }}|{{ ()|slice(0, 0, 1) == () }}|"
     "{{ ()|unique == [] }}|{{ ()|unique == () }}", {}),
    ("integer parser Unicode whitespace",
     "{{ '\u00a01'|int }}|{{ '\u008542\u0085'|int }}|"
     "{{ '\u200342\u202f'|int }}|{{ '\u3000'|int(5) }}|"
     "{{ '\u001c7\u001f'|int }}", {}),
    ("string indexing slicing and iteration use UTF-8 bytes",
     "{{ 'é😀a'|length }}|{{ 'é😀a'[0]|tojson }}|"
     "{{ 'é😀a'[1]|tojson }}|{{ 'é😀a'[0:2]|tojson }}|"
     "{{ 'é😀a'[::-1]|tojson }}|{% for byte in 'é😀a' %}"
     "{{ byte|tojson }}{% endfor %}", {}),
    ("string builtins search and replace UTF-8 bytes",
     "{% set first = value[0] %}{% set last = value[-1] %}"
     "{{ value.replace(first, 'X')|tojson }}|{{ value.split(first)|tojson }}|"
     "{{ value.rsplit(last)|tojson }}|{{ value.startswith(first) }}|"
     "{{ value.endswith(last) }}", {"value": "é😀a"}),
    ("string membership searches UTF-8 bytes",
     "{{ value[0] in value }}|{{ value[1] in value }}|"
     "{{ value[2] in value }}|{{ 'é' in value }}|{{ value in value }}|"
     "{{ 'z' in value }}|{{ value[0] not in value }}",
     {"value": "é😀a"}),
    ("hash membership and lookup use numeric and Boolean key equality",
     "{{ true in namespace([[1, 'one']]) }}|"
     "{{ 1 in namespace([[true, 'true']]) }}|"
     "{{ 1.0 in namespace([[1, 'one']]) }}|"
     "{{ '1' in namespace([[1, 'one']]) }}|"
     "{{ namespace([[1, 'one']])[true] }}|"
     "{{ namespace([[true, 'true']])[1] }}|"
     "{{ namespace([[1, 'one']])[1.0] }}", {}),
    ("append keeps a keyword in the first raw argument slot",
     "{% set values = [1] %}{{ values.append(item=2, 3)|tojson }}|"
     "{{ values|tojson }}", {}),
    ("sequence options use raw positional slots after keywords",
     "{{ ['b', 'A'].sort(unexpected=1, true)|tojson }}|"
     "{{ ['b', 'A']|sort(unexpected=1, true)|tojson }}|"
     "{{ ['B', 'a'].min(unexpected=1, true) }}|"
     "{{ ['B', 'b'].unique(unexpected=1, true)|tojson }}|"
     "{{ [1, 2].sum(start=5, 3) }}|"
     "{{ [{'name': 'a'}, {'name': 'b'}]|join(d='-', 'name')|tojson }}|"
     "{{ {'b': 1, 'a': 2}.dictsort(case_sensitive=true, 'value')|tojson }}",
     {}),
    ("string numeric filters retain raw keyword slots",
     "{{ 'bad'|int(base=8, 12) }}|"
     "{{ 'bad'|float(ignored=1, 8)|tojson }}", {}),
    ("map attribute reads its original argument slot",
     "{{ [{'name': 'Ada'}]|map(unexpected=1, 'name')|tojson }}", {}),
    ("divisibleby -1 with INT64_MIN",
     "{{ x is divisibleby(-1) }}", {"x": -(1 << 63)}),
]


def elisp(value):
    if value is True:
        return "t"
    if value is False:
        return ":false"
    if value is None:
        return "nil"
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, list):
        return "[" + " ".join(elisp(item) for item in value) + "]"
    if isinstance(value, dict):
        if not value:
            return "#s(hash-table test equal)"
        return "(" + " ".join(
            "(" + elisp(key) + " . " + elisp(item) + ")"
            for key, item in value.items()) + ")"
    raise TypeError(type(value))


def main():
    registry = []
    for number, (name, template, values) in enumerate(CASES, 1):
        stem = f"chat-hand-{number:02d}"
        template_path = ROOT / "fixtures" / f"{stem}.jinja"
        json_path = ROOT / "fixtures" / f"{stem}.json"
        expected_path = ROOT / "fixtures" / f"{stem}.expected"
        template_path.write_text(template, encoding="utf-8")
        json_path.write_text(json.dumps(values, ensure_ascii=False,
                                        separators=(",", ":")), encoding="utf-8")
        subprocess.run([str(BIN), "--no-common", "--json", str(json_path),
                        "--output", str(expected_path), str(template_path)],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       check=True)
        registry.append((name, template, values, expected_path.name))

    rows = " ".join("[" + " ".join(map(elisp, row)) + "]" for row in registry)
    (ROOT / "fixtures/chat-hand-data.el").write_text(
        ";;; Generated by gen-chat-hand-cases.py.\n"
        f"(setq nl-llm-chat-hand-cases [{rows}])\n", encoding="utf-8")
    print(f"reference hand cases: {len(CASES)}")


if __name__ == "__main__":
    main()
