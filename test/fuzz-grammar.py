#!/usr/bin/env python3
"""Generate deterministic grammar and JSON-schema inputs for b13726 fuzzing."""
import base64
import json
import random
import sys


random.seed(int(sys.argv[1]))
n = int(sys.argv[2])
b = lambda value: base64.b64encode(
    value.encode() if isinstance(value, str) else value).decode()
AL = 'abcxyz01 é漢"\n'


def lit():
    text = ''.join(random.choice(AL) for _ in range(random.randint(1, 3)))
    return '"' + text.replace('"', r'\"').replace('\n', r'\n') + '"'


def cls():
    items = random.sample(
        ['a-c', 'x-z', '0-9', 'é', '漢', r'\n', r'\"', ' ', 'b',
         r'\x41', r'\u00e9'], random.randint(1, 3))
    return '[' + random.choice(['', '', '^']) + ''.join(items) + ']'


def term(depth, rules):
    value = random.random()
    if value < .35 or depth <= 0:
        result = lit()
    elif value < .6:
        result = cls()
    elif value < .68:
        result = '.'
    elif value < .82 and rules:
        result = random.choice(rules)
    else:
        result = '(' + alt(depth - 1, rules) + ')'
    quantifier = random.random()
    if quantifier < .45:
        result += random.choice(['*', '+', '?', '{2}', '{1,3}', '{0,2}', '{2,}'])
    return result


def seq(depth, rules):
    return ' '.join(term(depth, rules) for _ in range(random.randint(1, 3)))


def alt(depth, rules):
    return ' | '.join(seq(depth, rules) for _ in range(random.randint(1, 3)))


grammar_file = open('g.in', 'w', encoding='ascii')
for _ in range(n):
    names = ['r%d' % index for index in range(random.randint(0, 3))]
    grammar = 'root ::= ' + alt(2, names) + '\n'
    for index, name in enumerate(names):
        refs = names[index + 1:] if random.random() < .85 else names
        grammar += name + ' ::= ' + alt(1, refs) + '\n'
    if random.random() < .06:
        index = random.randrange(len(grammar))
        grammar = grammar[:index] + random.choice('()[]{}|"*:') + grammar[index + 1:]
    for _ in range(4):
        text = ''.join(random.choice(AL) for _ in range(random.randint(0, 6))).encode()
        if random.random() < .15:
            text = text[:-1]
        grammar_file.write(b(grammar) + '\t' + b(text) + '\n')
grammar_file.close()


def schema(depth):
    value = random.random()
    if depth <= 0 or value < .4:
        return random.choice([
            lambda: {'type': 'integer', 'minimum': random.randint(-50, 20),
                     'maximum': random.randint(21, 900)},
            lambda: {'type': 'integer', 'minimum': random.randint(-5000, 5000)},
            lambda: {'type': 'integer', 'exclusiveMaximum': random.randint(-500, 5000)},
            lambda: {'type': 'string', 'minLength': random.randint(0, 3),
                     'maxLength': random.randint(3, 9)},
            lambda: {'type': 'string', 'format': random.choice(
                ['date', 'time', 'date-time', 'uuid'])},
            lambda: {'enum': random.sample(['a', 'b"q', 1, None, True, 2.5, '漢'], 3)},
            lambda: {'const': random.choice(['x', 3, None])},
            lambda: {'type': random.choice(
                ['number', 'boolean', 'null', 'string', 'integer', 'object', 'array'])},
            lambda: {'type': ['string', 'null']},
            lambda: {'type': 'string', 'pattern': random.choice([
                '^a+b?$', '^[a-c]{2,4}$', '^(ab|cd)*x$', r'^\d{3}-\w+$',
                '^a.c$', r'^[^\\"]+$', r'^[^\\\]\"]+$'])},
            lambda: {},
        ])()
    if value < .7:
        keys = random.sample(['a', 'b', 'ab', 'abc', 'num', 'x y', 'é'],
                             random.randint(1, 4))
        result = {'type': 'object',
                  'properties': {key: schema(depth - 1) for key in keys}}
        if random.random() < .7:
            result['required'] = random.sample(keys, random.randint(0, len(keys)))
        choice = random.random()
        if choice < .3:
            result['additionalProperties'] = False
        elif choice < .5:
            result['additionalProperties'] = schema(0)
        elif choice < .6:
            result['additionalProperties'] = True
        return result
    if value < .82:
        result = {'type': 'array', 'items': schema(depth - 1)}
        if random.random() < .5:
            result['minItems'] = random.randint(0, 3)
        if random.random() < .5:
            result['maxItems'] = random.randint(3, 6)
        return result
    if value < .87:
        return {'type': 'array', 'prefixItems': [
            schema(depth - 1) for _ in range(random.randint(1, 3))]}
    if value < .95:
        return {random.choice(['anyOf', 'oneOf']): [
            schema(depth - 1) for _ in range(random.randint(1, 3))]}
    return {'allOf': [
        {'type': 'object', 'properties': {'p%d' % index: schema(0)},
         'required': ['p%d' % index]} for index in range(2)]}


schema_file = open('s.in', 'w', encoding='ascii')
for index in range(n):
    value = schema(3)
    if random.random() < .1:
        value = {'$defs': {'T': schema(1)}, 'type': 'object',
                 'properties': {'t': {'$ref': '#/$defs/T'},
                                'u': {'type': 'array',
                                      'items': {'$ref': '#/$defs/T'}}}}
    schema_file.write(b(json.dumps(value, ensure_ascii=False)) + '\n')
schema_file.close()
