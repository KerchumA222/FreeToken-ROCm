import pytest

from freetoken.server.args import parse_args


def test_kv_cache_dtype_defaults_to_upstream_storage():
    args, _ = parse_args(["--model", "/models/anon", "--dtype", "bfloat16"])
    # upstream's "auto" (the model dtype); "model" is kept as an alias of it
    assert args.kv_cache_dtype == "auto"


@pytest.mark.parametrize("cache_dtype", ["turboquant_4bit_nc", "int8_per_token_head"])
def test_kv_cache_dtype_can_be_opted_into(cache_dtype):
    args, _ = parse_args([
        "--model", "/models/anon", "--dtype", "bfloat16",
        "--kv-cache-dtype", cache_dtype,
    ])
    assert args.kv_cache_dtype == cache_dtype


def test_swa_full_tokens_ratio_defaults_to_upstream_and_can_be_set():
    args, _ = parse_args(["--model", "/models/anon", "--dtype", "bfloat16"])
    # None defers to the model's ModelConfig.swa_full_tokens_ratio, then 0.2
    assert args.swa_full_tokens_ratio is None
    args, _ = parse_args(["--model", "/models/anon", "--dtype", "bfloat16", "--swa-full-tokens-ratio", "0.05"])
    assert args.swa_full_tokens_ratio == 0.05
