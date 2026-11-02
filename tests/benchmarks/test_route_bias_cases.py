import importlib.util
import json
from pathlib import Path


spec = importlib.util.spec_from_file_location(
    'route_bias_cases', Path(__file__).parents[2] / 'benchmarks' / 'route_bias_cases.py')
cases = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cases)


def test_answer_keys_and_complete_score():
    for kind in ['coding', 'reasoning', 'retrieval']:
        truth = cases.expected(kind)
        result = cases.score(json.dumps(truth), truth)
        assert result['exact_match']
        assert result['correct'] == result['total'] == 8


def test_score_is_not_substring_matching():
    result = cases.score('The answer is 703', {'multiply': 703})
    assert not result['valid_json_object']
    assert result['correct'] == 0


def test_score_rejects_bool_as_integer_and_missing_keys():
    result = cases.score('{"x": true}', {'x': 1})
    assert result['correct'] == 0
    assert not result['exact_match']
    assert cases.score('{}', {'x': False})['correct'] == 0


def test_extra_keys_fail_whole_object_but_preserve_per_item_score():
    result = cases.score('{"x": 1, "extra": 9}', {'x': 1})
    assert not result['exact_match']
    assert result['correct'] == 1


def test_nested_types_are_checked():
    result = cases.score('{"x": [2.0]}', {'x': [2]})
    assert result['correct'] == 0
    assert not result['exact_match']


def test_trials_differ_near_beginning_and_archive_is_complete():
    assert cases.content('coding', 1, 5)[:40] != cases.content('coding', 2, 5)[:40]
    archive = cases.content('retrieval', 1, 80)
    for key, value in cases.FACTS.items():
        assert archive.count(f'{key} = {value}') == 1


def test_arithmetic_and_python_answer_keys():
    truth = cases.expected('reasoning')
    assert truth['multiply'] == 19 * 37
    assert truth['critical_path'] == 3 + max(5, 7) + 2
    assert truth['loop'] == sum(i for i in range(20) if i % 3 == 0)
    assert truth['modular'] == next(x for x in range(101, 120) if x % 3 == 0 and x % 5 == 2)
    fs = [lambda: i for i in range(3)]
    assert cases.expected('coding')['closure'] == [f() for f in fs]
