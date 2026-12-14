from __future__ import annotations

import argparse
import ast
import gc
import json
import math
import os
import subprocess
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from nanoforge.data.sft_dataset import extract_python_blocks, format_sft_prompt
from nanoforge.model.generate import GenerationConfig, generate_tokens, load_model_from_checkpoint
from nanoforge.tokenizer import load_tokenizer
from nanoforge.tokenizer.special_tokens import END_TURN_TOKEN, EOT_TOKEN


@dataclass(frozen=True)
class PythonTask:
    task_id: str
    instruction: str
    signature: str
    test_code: str


BENCHMARK_TASKS: list[PythonTask] = [
    PythonTask("py_01", "Write a function reverse_string(s) that returns s reversed.", "def reverse_string(s: str) -> str:", "assert reverse_string('abc') == 'cba'\nassert reverse_string('') == ''"),
    PythonTask("py_02", "Write a function is_palindrome(s) ignoring case and spaces.", "def is_palindrome(s: str) -> bool:", "assert is_palindrome('Race car')\nassert not is_palindrome('python')"),
    PythonTask("py_03", "Write a function factorial(n) for non-negative integer n.", "def factorial(n: int) -> int:", "assert factorial(0) == 1\nassert factorial(5) == 120"),
    PythonTask("py_04", "Write a function is_prime(n) that returns True iff n is prime.", "def is_prime(n: int) -> bool:", "assert not is_prime(1)\nassert is_prime(2)\nassert is_prime(17)\nassert not is_prime(18)"),
    PythonTask("py_05", "Write a function fibonacci(n) returning the nth Fibonacci number (fib(0)=0, fib(1)=1).", "def fibonacci(n: int) -> int:", "assert fibonacci(0) == 0\nassert fibonacci(1) == 1\nassert fibonacci(7) == 13"),
    PythonTask("py_06", "Write a function count_vowels(s) returning the number of vowels (a,e,i,o,u) case-insensitively.", "def count_vowels(s: str) -> int:", "assert count_vowels('Hello World') == 3\nassert count_vowels('xyz') == 0"),
    PythonTask("py_07", "Write a function flatten(nested) flattening one level of a list of lists.", "def flatten(nested: list[list]) -> list:", "assert flatten([[1, 2], [3], [], [4, 5]]) == [1, 2, 3, 4, 5]"),
    PythonTask("py_08", "Write a function unique_preserve_order(items) removing duplicates while keeping first order.", "def unique_preserve_order(items: list) -> list:", "assert unique_preserve_order([3, 1, 2, 1, 3, 4]) == [3, 1, 2, 4]"),
    PythonTask("py_09", "Write a function two_sum(nums, target) returning indices (i, j) where nums[i]+nums[j]==target.", "def two_sum(nums: list[int], target: int) -> tuple[int, int]:", "i, j = two_sum([2, 7, 11, 15], 9)\nassert i != j and [2, 7, 11, 15][i] + [2, 7, 11, 15][j] == 9"),
    PythonTask("py_10", "Write a function binary_search(nums, target) returning index or -1 in a sorted list.", "def binary_search(nums: list[int], target: int) -> int:", "assert binary_search([1, 3, 5, 7, 9], 7) == 3\nassert binary_search([1, 3, 5], 2) == -1"),
    PythonTask("py_11", "Write a function gcd(a, b) returning the greatest common divisor.", "def gcd(a: int, b: int) -> int:", "assert gcd(48, 18) == 6\nassert gcd(7, 13) == 1"),
    PythonTask("py_12", "Write a function lcm(a, b) returning the least common multiple of positive ints.", "def lcm(a: int, b: int) -> int:", "assert lcm(4, 6) == 12\nassert lcm(3, 5) == 15"),
    PythonTask("py_13", "Write a function is_anagram(a, b) checking if two strings are anagrams (case-insensitive, ignore spaces).", "def is_anagram(a: str, b: str) -> bool:", "assert is_anagram('Listen', 'Silent')\nassert not is_anagram('hello', 'world')"),
    PythonTask("py_14", "Write a function word_frequency(text) returning a dict of lowercase word counts.", "def word_frequency(text: str) -> dict[str, int]:", "assert word_frequency('Hi hi there') == {'hi': 2, 'there': 1}"),
    PythonTask("py_15", "Write a function merge_sorted(a, b) merging two sorted lists into one sorted list.", "def merge_sorted(a: list[int], b: list[int]) -> list[int]:", "assert merge_sorted([1, 4, 6], [2, 3, 7]) == [1, 2, 3, 4, 6, 7]"),
    PythonTask("py_16", "Write a function max_subarray_sum(nums) implementing Kadane's algorithm.", "def max_subarray_sum(nums: list[int]) -> int:", "assert max_subarray_sum([-2, 1, -3, 4, -1, 2, 1, -5, 4]) == 6\nassert max_subarray_sum([-5, -2, -8]) == -2"),
    PythonTask("py_17", "Write a function valid_parens(s) checking balanced (), [], {} brackets.", "def valid_parens(s: str) -> bool:", "assert valid_parens('({[]})')\nassert not valid_parens('([)]')"),
    PythonTask("py_18", "Write a function chunk_list(items, size) splitting items into sublists of length size.", "def chunk_list(items: list, size: int) -> list[list]:", "assert chunk_list([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]"),
    PythonTask("py_19", "Write a function transpose(matrix) transposing a 2D list of lists.", "def transpose(matrix: list[list]) -> list[list]:", "assert transpose([[1, 2, 3], [4, 5, 6]]) == [[1, 4], [2, 5], [3, 6]]"),
    PythonTask("py_20", "Write a function dot_product(a, b) computing the dot product of two numeric lists.", "def dot_product(a: list[float], b: list[float]) -> float:", "assert dot_product([1, 2, 3], [4, 5, 6]) == 32"),
    PythonTask("py_21", "Write a function sum_digits(n) returning the sum of decimal digits of abs(n).", "def sum_digits(n: int) -> int:", "assert sum_digits(1234) == 10\nassert sum_digits(-405) == 9"),
    PythonTask("py_22", "Write a function second_largest(nums) returning the second largest unique integer.", "def second_largest(nums: list[int]) -> int:", "assert second_largest([10, 20, 20, 5, 15]) == 15"),
    PythonTask("py_23", "Write a function invert_dict(d) swapping keys and values.", "def invert_dict(d: dict) -> dict:", "assert invert_dict({'a': 1, 'b': 2}) == {1: 'a', 2: 'b'}"),
    PythonTask("py_24", "Write a function camel_to_snake(name) converting CamelCase to snake_case.", "def camel_to_snake(name: str) -> str:", "assert camel_to_snake('CamelCaseName') == 'camel_case_name'"),
    PythonTask("py_25", "Write a function snake_to_camel(name) converting snake_case to PascalCase.", "def snake_to_camel(name: str) -> str:", "assert snake_to_camel('snake_case_name') == 'SnakeCaseName'"),
    PythonTask("py_26", "Write a function longest_common_prefix(strs) returning the longest common prefix.", "def longest_common_prefix(strs: list[str]) -> str:", "assert longest_common_prefix(['flower', 'flow', 'flight']) == 'fl'\nassert longest_common_prefix(['dog', 'car']) == ''"),
    PythonTask("py_27", "Write a function rotate_list(nums, k) rotating nums right by k positions.", "def rotate_list(nums: list, k: int) -> list:", "assert rotate_list([1, 2, 3, 4, 5], 2) == [4, 5, 1, 2, 3]"),
    PythonTask("py_28", "Write a function run_length_encode(s) returning list of (char, count) tuples.", "def run_length_encode(s: str) -> list[tuple[str, int]]:", "assert run_length_encode('aaabbc') == [('a', 3), ('b', 2), ('c', 1)]\nassert run_length_encode('') == []"),
    PythonTask("py_29", "Write a function caesar_cipher(text, shift) shifting lowercase ASCII letters by shift.", "def caesar_cipher(text: str, shift: int) -> str:", "assert caesar_cipher('abc xyz', 2) == 'cde zab'"),
    PythonTask("py_30", "Write a function is_power_of_two(n) returning True iff n is a positive power of 2.", "def is_power_of_two(n: int) -> bool:", "assert is_power_of_two(1) and is_power_of_two(16)\nassert not is_power_of_two(0) and not is_power_of_two(12)"),
    PythonTask("py_31", "Write a function celsius_to_fahrenheit(c) converting Celsius to Fahrenheit.", "def celsius_to_fahrenheit(c: float) -> float:", "assert celsius_to_fahrenheit(0) == 32.0\nassert celsius_to_fahrenheit(100) == 212.0"),
    PythonTask("py_32", "Write a function clamp(val, lo, hi) clamping val to [lo, hi].", "def clamp(val: float, lo: float, hi: float) -> float:", "assert clamp(5, 0, 10) == 5\nassert clamp(-2, 0, 10) == 0\nassert clamp(15, 0, 10) == 10"),
    PythonTask("py_33", "Write a function mean(nums) returning the arithmetic mean of a non-empty list.", "def mean(nums: list[float]) -> float:", "assert abs(mean([2, 4, 6]) - 4.0) < 1e-9"),
    PythonTask("py_34", "Write a function median(nums) returning the median of a non-empty numeric list.", "def median(nums: list[float]) -> float:", "assert median([3, 1, 2]) == 2\nassert median([4, 1, 2, 3]) == 2.5"),
    PythonTask("py_35", "Write a function remove_none(items) filtering out all None values from a list.", "def remove_none(items: list) -> list:", "assert remove_none([1, None, 0, False, None, 'a']) == [1, 0, False, 'a']"),
    PythonTask("py_36", "Write a function safe_get(d, keys, default=None) traversing nested dicts by key list.", "def safe_get(d: dict, keys: list, default=None):", "assert safe_get({'a': {'b': 3}}, ['a', 'b']) == 3\nassert safe_get({'a': {}}, ['a', 'c'], 99) == 99"),
    PythonTask("py_37", "Write a function fizzbuzz(n) returning list of strings for 1..n.", "def fizzbuzz(n: int) -> list[str]:", "assert fizzbuzz(5) == ['1', '2', 'Fizz', '4', 'Buzz']"),
    PythonTask("py_38", "Write a function is_sorted(nums) returning True if nums is non-decreasing.", "def is_sorted(nums: list) -> bool:", "assert is_sorted([1, 2, 2, 5])\nassert not is_sorted([1, 3, 2])"),
    PythonTask("py_39", "Write a function pairwise_sums(nums) returning sums of adjacent elements.", "def pairwise_sums(nums: list[int]) -> list[int]:", "assert pairwise_sums([1, 3, 6, 2]) == [4, 9, 8]"),
    PythonTask("py_40", "Write a function common_elements(a, b) returning sorted unique elements in both lists.", "def common_elements(a: list, b: list) -> list:", "assert common_elements([3, 1, 2, 2], [2, 3, 4]) == [2, 3]"),
    PythonTask("py_41", "Write a function count_lines(text) returning number of lines in text (0 if empty).", "def count_lines(text: str) -> int:", "assert count_lines('') == 0\nassert count_lines('a\\nb\\nc') == 3"),
    PythonTask("py_42", "Write a function strip_punctuation(s) keeping only alphanumeric chars and spaces.", "def strip_punctuation(s: str) -> str:", "assert strip_punctuation('Hello, world! 2026.') == 'Hello world 2026'"),
    PythonTask("py_43", "Write a function first_non_repeating(s) returning first char with count 1 or None.", "def first_non_repeating(s: str):", "assert first_non_repeating('aabbcde') == 'c'\nassert first_non_repeating('aabb') is None"),
    PythonTask("py_44", "Write a function deep_sum(nested) summing ints inside arbitrarily nested lists.", "def deep_sum(nested: list) -> int:", "assert deep_sum([1, [2, [3, 4]], 5]) == 15"),
    PythonTask("py_45", "Write a function matrix_trace(m) returning the sum of diagonal elements of square matrix m.", "def matrix_trace(m: list[list[int]]) -> int:", "assert matrix_trace([[1, 2], [3, 4]]) == 5"),
    PythonTask("py_46", "Write a function group_by_length(words) grouping words into dict[len, list[str]].", "def group_by_length(words: list[str]) -> dict[int, list[str]]:", "assert group_by_length(['a', 'to', 'be', 'cat']) == {1: ['a'], 2: ['to', 'be'], 3: ['cat']}"),
    PythonTask("py_47", "Write a function normalize_spaces(s) collapsing consecutive whitespace into single spaces and stripping.", "def normalize_spaces(s: str) -> str:", "assert normalize_spaces('  a   b\\t\\nc  ') == 'a b c'"),
    PythonTask("py_48", "Write a function binary_to_int(b) converting a binary string like '1011' to int.", "def binary_to_int(b: str) -> int:", "assert binary_to_int('1011') == 11\nassert binary_to_int('0') == 0"),
    PythonTask("py_49", "Write a function int_to_binary(n) converting non-negative int to binary string without '0b'.", "def int_to_binary(n: int) -> str:", "assert int_to_binary(11) == '1011'\nassert int_to_binary(0) == '0'"),
    PythonTask("py_50", "Write a function longest_word(sentence) returning the longest space-separated word.", "def longest_word(sentence: str) -> str:", "assert longest_word('the quick brown fox') == 'quick'"),
]


def _truncate_at_stop_tokens(
    token_ids: list[int],
    stop_ids: tuple[int, ...],
    id_to_special: dict[int, str],
) -> tuple[list[int], str]:
    stop_set = set(stop_ids)
    for idx, tid in enumerate(token_ids):
        if tid in stop_set:
            return token_ids[:idx], id_to_special.get(tid, f"token_{tid}")
    return token_ids, "max_new_tokens"


def _extract_candidate_code(completion: str, signature: str, mode: str) -> str:
    blocks = extract_python_blocks(completion)
    if blocks:
        return blocks[0]
    if mode == "base":
        raw = completion.strip() if completion.lstrip().startswith("def ") else f"{signature}\n{completion}"
        lines = raw.splitlines()
        kept: list[str] = []
        for idx, line in enumerate(lines):
            if idx > 0 and line and not line[0].isspace() and (
                line.startswith(("def ", "class ", "if __name__"))
            ):
                break
            kept.append(line)
        return "\n".join(kept).rstrip()
    return completion.strip()


def _check_ast_valid(code: str) -> tuple[bool, str | None, str | None]:
    if not code or not code.strip():
        return False, "EmptyOutput", "Empty completion"
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, type(exc).__name__, str(exc)[:200]
    if len(tree.body) == 0:
        return False, "EmptyAST", "No executable Python statements"
    return True, None, None


def _make_cpu_limit_preexec(timeout_s: float):
    if os.name != "posix":
        return None
    import resource

    cpu_limit = max(1, math.ceil(timeout_s) + 1)

    def _set_limits() -> None:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit, cpu_limit))

    return _set_limits


def _execute_in_sandbox(
    code: str,
    test_code: str,
    timeout_s: float = 2.5,
) -> tuple[bool, str, str | None, str | None]:
    script = f"{code}\n\n{test_code}\n"
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", script],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
            preexec_fn=_make_cpu_limit_preexec(timeout_s),
        )
    except subprocess.TimeoutExpired:
        return False, "timeout", "TimeoutExpired", f"Timed out after {timeout_s}s"

    if proc.returncode == 0:
        return True, "pass", None, None

    stderr_lines = [line.strip() for line in proc.stderr.splitlines() if line.strip()]
    last_line = stderr_lines[-1] if stderr_lines else f"ExitCode({proc.returncode})"
    if ":" in last_line:
        err_type, _, err_msg = last_line.partition(":")
        err_type = err_type.strip() or "RuntimeError"
        err_msg = err_msg.strip()[:200]
    else:
        err_type = last_line if last_line.isidentifier() else "RuntimeError"
        err_msg = last_line[:200]

    if "AssertionError" in proc.stderr or err_type == "AssertionError":
        return False, "wrong_logic", "AssertionError", err_msg or "Assertion failed"
    return False, "runtime_error", err_type, err_msg


def evaluate_checkpoint(
    checkpoint_path: str,
    tokenizer_dir: str,
    mode: str = "sft",
    n_samples_pass5: int = 5,
    max_tasks: int | None = None,
    seed: int = 42,
    timeout_s: float = 2.5,
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = (
        torch.bfloat16
        if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else torch.float32
    )
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    tokenizer = load_tokenizer(tokenizer_dir, prefer_fast=False)
    model = load_model_from_checkpoint(checkpoint_path, device=device, dtype=dtype)
    param_counts = model.count_parameters()
    model_config_dict = asdict(model.config)

    stop_ids = tuple(
        tokenizer.token_to_id(t)
        for t in (EOT_TOKEN, END_TURN_TOKEN)
        if t in tokenizer.special_tokens
    )
    id_to_special = getattr(
        tokenizer,
        "id_to_special",
        {tid: tok for tok, tid in tokenizer.special_tokens.items()},
    )
    tasks = BENCHMARK_TASKS[:max_tasks] if max_tasks else BENCHMARK_TASKS

    ast_valid_count = 0
    pass1_count = 0
    pass5_count = 0
    pass1_or_5_count = 0
    failure_modes: Counter[str] = Counter(
        {"pass": 0, "syntax_error": 0, "wrong_logic": 0, "runtime_error": 0, "timeout": 0}
    )
    runtime_error_types: Counter[str] = Counter()
    stop_reasons: Counter[str] = Counter()
    details: list[dict] = []

    t0 = time.perf_counter()
    try:
        for task in tasks:
            if mode == "sft":
                prompt = format_sft_prompt(f"{task.instruction}\nSignature: `{task.signature}`")
            else:
                prompt = f"# {task.instruction}\n{task.signature}\n"

            prompt_ids = tokenizer.encode(prompt, allowed_special="all")
            x = torch.tensor([prompt_ids], dtype=torch.long, device=device)

            out1, _ = generate_tokens(
                model,
                x,
                GenerationConfig(
                    max_new_tokens=160,
                    temperature=0.0,
                    do_sample=False,
                    use_cache=True,
                    stop_token_ids=stop_ids,
                ),
            )
            gen1_ids, stop_reason = _truncate_at_stop_tokens(
                out1[0, len(prompt_ids) :].tolist(),
                stop_ids,
                id_to_special,
            )
            stop_reasons[stop_reason] += 1
            comp1 = tokenizer.decode(gen1_ids, skip_special_tokens=True)
            code1 = _extract_candidate_code(comp1, task.signature, mode)
            valid1, ast_err_type, ast_err_msg = _check_ast_valid(code1)

            if not valid1:
                passed1 = False
                failure_mode = "syntax_error"
                err_type = ast_err_type
                err_msg = ast_err_msg
            else:
                passed1, failure_mode, err_type, err_msg = _execute_in_sandbox(
                    code1, task.test_code, timeout_s=timeout_s
                )

            ast_valid_count += int(valid1)
            pass1_count += int(passed1)
            failure_modes[failure_mode] += 1
            if failure_mode == "runtime_error" and err_type:
                runtime_error_types[err_type] += 1

            passed5 = False
            passing_sample_code: str | None = None
            if n_samples_pass5 > 0:
                x_batch = x.expand(n_samples_pass5, -1)
                out_k, _ = generate_tokens(
                    model,
                    x_batch,
                    GenerationConfig(
                        max_new_tokens=160,
                        temperature=0.8,
                        top_k=50,
                        top_p=0.95,
                        do_sample=True,
                        use_cache=True,
                        stop_token_ids=stop_ids,
                    ),
                )
                for row_idx in range(n_samples_pass5):
                    row_ids, _ = _truncate_at_stop_tokens(
                        out_k[row_idx, len(prompt_ids) :].tolist(),
                        stop_ids,
                        id_to_special,
                    )
                    comp_k = tokenizer.decode(row_ids, skip_special_tokens=True)
                    code_k = _extract_candidate_code(comp_k, task.signature, mode)
                    valid_k, _, _ = _check_ast_valid(code_k)
                    if valid_k:
                        ok_k, _, _, _ = _execute_in_sandbox(
                            code_k, task.test_code, timeout_s=timeout_s
                        )
                        if ok_k:
                            passed5 = True
                            passing_sample_code = code_k[:1000]
                            break

            pass5_count += int(passed5)
            pass1_or_5 = passed1 or passed5
            pass1_or_5_count += int(pass1_or_5)
            details.append(
                {
                    "task_id": task.task_id,
                    "instruction": task.instruction,
                    "signature": task.signature,
                    "ast_valid": valid1,
                    "pass1": passed1,
                    "pass5": passed5,
                    "pass1_or_5": pass1_or_5,
                    "failure_mode": failure_mode,
                    "error_type": err_type,
                    "error_msg": err_msg,
                    "stop_reason": stop_reason,
                    "tokens_generated": len(gen1_ids),
                    "greedy_code": code1[:1000],
                    "passing_sample_code": passing_sample_code,
                }
            )
    finally:
        elapsed_s = time.perf_counter() - t0
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    n = len(tasks)
    return {
        "checkpoint": checkpoint_path,
        "mode": mode,
        "dtype": str(dtype),
        "seed": seed,
        "timeout_s": timeout_s,
        "num_tasks": n,
        "n_samples_pass5": n_samples_pass5,
        "params": param_counts,
        "model_config": model_config_dict,
        "ast_valid_pct": round(100.0 * ast_valid_count / n, 2),
        "pass_at_1_pct": round(100.0 * pass1_count / n, 2),
        "pass_at_5_pct": round(100.0 * pass5_count / n, 2),
        "pass_at_1_or_5_pct": round(100.0 * pass1_or_5_count / n, 2),
        "ast_valid_count": ast_valid_count,
        "pass_at_1_count": pass1_count,
        "pass_at_5_count": pass5_count,
        "pass_at_1_or_5_count": pass1_or_5_count,
        "failure_modes": dict(failure_modes),
        "runtime_error_types": dict(runtime_error_types),
        "stop_reasons": dict(stop_reasons),
        "elapsed_s": round(elapsed_s, 2),
        "details": details,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run 50-task deterministic Python benchmark (Base vs SFT)"
    )
    parser.add_argument("--base-checkpoint", type=str, default=None)
    parser.add_argument("--sft-checkpoint", type=str, default=None)
    parser.add_argument("--tokenizer-dir", type=str, default="artifacts/tokenizer")
    parser.add_argument("--output-dir", type=str, default="benchmarks/reports")
    parser.add_argument("--max-tasks", type=int, default=50)
    parser.add_argument("--n-samples-pass5", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=2.5)
    args = parser.parse_args()

    if not args.base_checkpoint and not args.sft_checkpoint:
        parser.error("Provide at least one of --base-checkpoint or --sft-checkpoint")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict] = []
    if args.base_checkpoint:
        base_res = evaluate_checkpoint(
            args.base_checkpoint,
            args.tokenizer_dir,
            mode="base",
            n_samples_pass5=args.n_samples_pass5,
            max_tasks=args.max_tasks,
            seed=args.seed,
            timeout_s=args.timeout,
        )
        (out_dir / "eval_base.json").write_text(json.dumps(base_res, indent=2), encoding="utf-8")
        results.append(base_res)

    if args.sft_checkpoint:
        sft_res = evaluate_checkpoint(
            args.sft_checkpoint,
            args.tokenizer_dir,
            mode="sft",
            n_samples_pass5=args.n_samples_pass5,
            max_tasks=args.max_tasks,
            seed=args.seed,
            timeout_s=args.timeout,
        )
        (out_dir / "eval_sft.json").write_text(json.dumps(sft_res, indent=2), encoding="utf-8")
        results.append(sft_res)

    (out_dir / "python_eval.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    md_lines = [
        "# Base vs. SFT Python Execution Benchmark",
        "",
        "| Model | Mode | Tasks | AST Valid (%) | pass@1 (%) | pass@5 (%) | pass@1 or 5 (%) | Elapsed (s) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        md_lines.append(
            f"| `{Path(r['checkpoint']).name}` | {r['mode']} | {r['num_tasks']} | "
            f"{r['ast_valid_pct']:.2f}% | {r['pass_at_1_pct']:.2f}% | "
            f"{r['pass_at_5_pct']:.2f}% | {r['pass_at_1_or_5_pct']:.2f}% | {r['elapsed_s']:.1f} |"
        )

    md_lines.extend(
        [
            "",
            "## Greedy pass@1 Failure-Mode Breakdown",
            "",
            "| Model | Mode | Pass | Syntax Error | Wrong Logic (Assertion) | Runtime Error | Timeout |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in results:
        fm = r["failure_modes"]
        md_lines.append(
            f"| `{Path(r['checkpoint']).name}` | {r['mode']} | {fm.get('pass', 0)} | "
            f"{fm.get('syntax_error', 0)} | {fm.get('wrong_logic', 0)} | "
            f"{fm.get('runtime_error', 0)} | {fm.get('timeout', 0)} |"
        )

    md_path = out_dir / "base_vs_sft.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[eval] Saved report to {md_path}")
    print("\n".join(md_lines))


if __name__ == "__main__":
    main()
