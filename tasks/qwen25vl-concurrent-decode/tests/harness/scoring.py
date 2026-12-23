import math

SCORE_VERSION = "qvd-batched-decode-pooled-v2-inrun-starter"

EPS = 0.001
GAP_CEIL = 2.0
NEAR_FRAC = 0.025

SUITES = ("batch-4-low", "batch-8-high", "batch-16-high", "batch-32-high")


def speedup(throughput, starter_throughput):
    if not math.isfinite(throughput) or throughput < 0:
        raise ValueError("throughput must be finite and nonnegative")
    if not math.isfinite(starter_throughput) or starter_throughput <= 0:
        raise ValueError("starter throughput must be finite and positive")
    return throughput / starter_throughput


def geomean(values):
    if not values:
        raise ValueError("geomean requires at least one value")
    if any((not math.isfinite(v)) or v <= 0 for v in values):
        raise ValueError("geomean requires finite positive values")
    return math.exp(sum(math.log(v) for v in values) / len(values))


def batch_measurement(total_tokens, duration):
    if type(total_tokens) is not int or total_tokens <= 0:
        raise ValueError("positive integer token count required")
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("positive finite duration required")
    rate = total_tokens / duration
    if not math.isfinite(rate):
        raise ValueError("nonfinite decode rate")
    return {"generated_tokens": total_tokens, "duration_s": duration, "throughput_tok_s": rate}


def median(values):
    values = sorted(values)
    n = len(values)
    mid = n // 2
    return values[mid] if n % 2 else (values[mid - 1] + values[mid]) / 2.0


def validate_tokens(tokens, count, vocab_size):
    if not isinstance(tokens, list) or len(tokens) != count:
        raise ValueError(f"expected exactly {count} token IDs")
    if any(type(t) is not int or not 0 <= t < vocab_size for t in tokens):
        raise ValueError("token IDs must be integers within the model vocabulary")
    return tokens


def validate_batch_tokens(batch_tokens, n_requests, count, vocab_size, first_tokens):
    if not isinstance(batch_tokens, list) or len(batch_tokens) != n_requests:
        raise ValueError(f"expected one token list per request ({n_requests})")
    out = []
    for index, tokens in enumerate(batch_tokens):
        validate_tokens(tokens, count, vocab_size)
        if tokens[0] != first_tokens[index]:
            raise ValueError(f"request {index}: output must begin with its supplied first_token")
        out.append(tokens)
    return out


def per_token_correctness(gaps, argmax_matches):
    if not gaps or len(gaps) != len(argmax_matches):
        raise ValueError("nonempty aligned token gaps required")
    if not all(math.isfinite(g) and g >= 0 for g in gaps):
        raise ValueError("nonfinite or negative reference gap")
    near = sum(EPS < g <= GAP_CEIL for g in gaps)
    bad = sum(g > GAP_CEIL for g in gaps)
    return {"tokens": len(gaps), "argmax_matches": sum(argmax_matches),
            "ties": sum(not match and gap <= EPS for gap, match in zip(gaps, argmax_matches)),
            "near": near, "bad": bad, "max_gap": max(gaps), "passed": bad == 0}


def pooled_suite_correctness(request_rows):
    tokens = sum(row["tokens"] for row in request_rows)
    near = sum(row["near"] for row in request_rows)
    if not tokens:
        raise ValueError("missing scored fidelity tokens for suite")
    return {"tokens": tokens, "near": near, "near_fraction": near / tokens,
            "near_fraction_cap": NEAR_FRAC, "gap_ceiling": GAP_CEIL,
            "max_gap": max(row["max_gap"] for row in request_rows),
            "passed": all(row["passed"] for row in request_rows) and near / tokens <= NEAR_FRAC}


def aggregate_throughput(per_suite_median_tok_s):
    if set(per_suite_median_tok_s) != set(SUITES):
        raise ValueError(f"expected exactly these suites: {SUITES}")
    return geomean([per_suite_median_tok_s[name] for name in SUITES])
