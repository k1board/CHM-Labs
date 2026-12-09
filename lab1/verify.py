from fractions import Fraction

from model import (
    binary_mod_power, condition_details, count_fastpow, count_iter, count_naive,
    count_sp_fastpow, count_sp_iter, count_sp_naive, perturbations,
    relative_input_change, residue_counts, sensitivity, sparse_exponents,
)


def run_checks():
    full_cases = 0
    sparse_cases = 0
    sparse_results = []
    for b in range(2, 25):
        for a in range(b):
            counts = residue_counts(a, b)
            assert sum(counts) == b
            for c in range(b):
                expected = sum(pow(a, y, b) == c for y in range(b))
                assert count_naive(a, b, c) == count_fastpow(a, b, c) == count_iter(a, b, c) == counts[c] == expected
                full_cases += 1
                assert count_sp_naive(a, b, c) == count_sp_fastpow(a, b, c) == count_sp_iter(a, b, c) == expected
                sparse_cases += 1
    for b in (499, 500, 501, 1000, 10000, 100000):
        for a, c in ((0, 0), (1, 1), (2, 1), (b - 1, b - 1)):
            expected = sum(pow(a, y, b) == c for y in sparse_exponents(b))
            actual = (count_sp_naive(a, b, c), count_sp_fastpow(a, b, c), count_sp_iter(a, b, c))
            assert actual == (expected,) * 3, (a, b, c, actual, expected)
            sparse_cases += 1
            sparse_results.append({"a": a, "b": b, "c": c, "Y_size": len(sparse_exponents(b)), "naive": actual[0], "fastpow": actual[1], "iter": actual[2]})
    for b in range(2, 35):
        for a in range(b):
            for y in range(35):
                value, operations = binary_mod_power(a, y, b)
                expected_operations = 0 if y == 0 else y.bit_count() + y.bit_length() - 1
                assert value == pow(a, y, b)
                assert operations == expected_operations
    assert count_iter(0, 7, 0) == 6
    assert count_iter(3, 11, 1) == 3
    assert count_sp_fastpow(1, 10**12, 1) == 500
    assert sparse_exponents(7) == tuple(range(7))
    assert relative_input_change((0, 7, 0), (6, 7, 0)) == 6
    assert relative_input_change((6, 7, 6), (0, 6, 0)) == 1
    assert sensitivity((2, 7, 3), (2, 7, 4)) == 6
    for p in ((0, 2, 0), (2, 7, 3), (3, 11, 1), (49, 50, 49)):
        kappa, details = condition_details(p)
        assert len(details) == (5 if p[1] == 2 else 6)
        for _, q, _, score in details:
            assert score == sensitivity(p, q)
            assert kappa >= score
    for function in (count_naive, count_fastpow, count_iter, count_sp_naive, count_sp_fastpow, count_sp_iter):
        for p in ((-1, 7, 0), (7, 7, 0), (0, 1, 0), (0, 7, 7)):
            try:
                function(*p)
            except ValueError:
                pass
            else:
                raise AssertionError((function.__name__, p))
    return {"full_cases": full_cases, "sparse_cases": sparse_cases, "binary_cases": sum(range(2, 35)) * 35, "status": "passed", "sparse_results": sparse_results}


if __name__ == "__main__":
    print({key: value for key, value in run_checks().items() if key != "sparse_results"})
