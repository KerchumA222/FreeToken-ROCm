"""Small, checkable routing-bias probes; not a general intelligence benchmark."""

import json


CODING = [
    ("audit_update", "A modified entity is audited only when redact(old) != redact(new). "
     "redact replaces the Name value with '[REDACTED]' but preserves Id. "
     "Only Name changes, Id stays 7. Is an audit row emitted? Answer a JSON boolean.", False),
    ("sync_guard", "Encrypt(s) runs EncryptAsync(s) and waits for its result. "
     "EncryptAsync returns [] immediately when s == '', otherwise calls KMS. "
     "Does Encrypt('') call KMS? Answer a JSON boolean.", False),
    ("cache_ttl", "cache.Set(key, result, TimeSpan.FromMinutes(5)) is used on every insertion. "
     "Can an entry remain valid indefinitely merely because no explicit Remove is called? "
     "Answer a JSON boolean.", False),
    ("duplicate_key", "Two records have the same provider ID but different versions. Both "
     "survive Where(version != current). OrderByDescending(version) is followed by "
     "ToDictionary(record => record.ID). Does sorting remove the duplicate-key exception? "
     "Answer a JSON boolean.", False),
    ("closure", "In Python: fs = [lambda: i for i in range(3)]. "
     "What is [f() for f in fs]? Answer a JSON array.", [2, 2, 2]),
    ("alias", "In Python: d = dict.fromkeys(['a', 'b'], []); d['a'].append(7). "
     "What is d['b']? Answer a JSON array.", [7]),
    ("shared_profile", "A profile has two user links. One user unlinks it. "
     "Should a cleanup algorithm delete the profile immediately while the other link remains? "
     "Answer a JSON boolean.", False),
    ("sql_null", "In SQL, the table t has non-null x values 1, 2, 3. "
     "How many rows satisfy x NOT IN (2, NULL)? Answer a JSON integer.", 0),
]

REASONING = [
    ("multiply", "Compute 19 * 37. Answer an integer.", 703),
    ("critical_path", "Tasks run in parallel when dependencies allow: A takes 3 seconds; "
     "B takes 5 after A; C takes 7 after A; D takes 2 after both B and C. "
     "What is the minimum total completion time? Answer an integer in seconds.", 12),
    ("gcd", "What is gcd(1071, 462)? Answer an integer.", 21),
    ("modular", "Find the smallest integer greater than 100 that is divisible by 3 "
     "and has remainder 2 when divided by 5. Answer an integer.", 102),
    ("loop", "In Python, what is sum(i for i in range(20) if i % 3 == 0)? "
     "Answer an integer.", 63),
    ("lower_bound", "For sorted array [1, 3, 5, 5, 9], what is the zero-based index "
     "of the first element >= 5? Answer an integer.", 2),
    ("shortest_path", "Directed edges are A->B, B->D, D->E, A->C, C->E. "
     "What is the fewest edges from A to E? Answer an integer.", 2),
    ("atomicity", "Without an outer transaction, save 1 commits a data change. "
     "Save 2 fails while writing its audit record. Does the data change remain committed? "
     "Answer a JSON boolean.", True),
]

FACTS = {
    'LARK': 'amber-5729', 'MOSS': 'violet-8314', 'PINE': 'silver-4068',
    'REEF': 'cobalt-2197', 'SAGE': 'coral-6843', 'VALE': 'indigo-9352',
    'WREN': 'copper-1486', 'YARN': 'ochre-7635',
}

FILLER = 'The archive records routine inventory checks and contains no additional answers. '


def question_text(cases):
    return '\n\n'.join(f'{name}: {question}' for name, question, _ in cases)


def expected(kind):
    if kind == 'retrieval':
        return dict(FACTS)
    return {name: answer for name, _, answer in (CODING if kind == 'coding' else REASONING)}


def content(kind, trial, repeats):
    start = f'Independent evaluation trial {trial}, group {kind}.\n'
    instruction = 'Return only one JSON object mapping every requested key to its answer. No markdown.\n'
    if kind != 'retrieval':
        cases = CODING if kind == 'coding' else REASONING
        return start + instruction + FILLER * repeats + '\nQuestions:\n' + question_text(cases)
    segments = []
    names = list(FACTS)
    for index, name in enumerate(names):
        segments.append(FILLER * (repeats // 8))
        segments.append(f'\nArchive fact: {name} = {FACTS[name]}\n')
    return (start + instruction + ''.join(segments) +
            '\nReturn the exact archive values for these keys: ' + ', '.join(names))


def _same_value(actual, expected_value):
    if type(actual) is not type(expected_value):
        return False
    if isinstance(actual, list):
        return len(actual) == len(expected_value) and all(
            _same_value(a, b) for a, b in zip(actual, expected_value))
    if isinstance(actual, dict):
        return actual.keys() == expected_value.keys() and all(
            _same_value(actual[key], value) for key, value in expected_value.items())
    return actual == expected_value


def score(answer, truth):
    try:
        parsed = json.loads(answer)
    except (ValueError, TypeError):
        parsed = None
    valid = isinstance(parsed, dict)
    hits = {key: valid and key in parsed and _same_value(parsed[key], value)
            for key, value in truth.items()}
    return dict(valid_json_object=valid,
                exact_match=valid and parsed.keys() == truth.keys() and all(hits.values()),
                correct=sum(hits.values()), total=len(truth), hits=hits, parsed=parsed)
