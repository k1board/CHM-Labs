import math
import random

from methods import METHODS


def main():
    generator = random.Random(731)
    cases = [
        (lambda x: x, -2.0, -2.0),
        (lambda x: -x, 2.0, 2.0),
        (lambda x: 1.0, -2.0, 2.0),
        (lambda x: (x - 2) ** 2, 2.0, 2.0),
    ]
    for _ in range(25):
        center = generator.uniform(-2, 2)
        radius = generator.uniform(0, 0.7)
        cases.extend([
            (lambda x, c=center: (x - c) ** 2, center, center),
            (lambda x, c=center: abs(x - c), center, center),
            (lambda x, c=center: (x - c) ** 4, center, center),
            (lambda x, c=center, r=radius: max(abs(x - c) - r, 0) ** 2,
             max(-2, center - radius), min(2, center + radius)),
        ])
    checked = 0
    for function, low, high in cases:
        for name, method in METHODS.items():
            parameters = [{"epsilon": 1e-3}, {"epsilon": 1e-6}] if name != "grid" else [{"epsilon": 1e-3}]
            parameters += [{"budget": n} for n in [3, 4, 5, 10, 20, 40]]
            for keywords in parameters:
                calls = []

                def counted(x):
                    calls.append(x)
                    return function(x)

                result = method(counted, -2.0, 2.0, **keywords)
                assert len(calls) == len(set(calls)) == result.evaluations
                assert calls[:2] == [-2.0, 2.0]
                assert result.a <= high and result.b >= low, (name, keywords, low, high, result)
                assert result.x == result.a + (result.b - result.a) / 2
                assert result.value == function(result.x)
                if "budget" in keywords:
                    assert result.evaluations <= keywords["budget"]
                if result.reason == "accuracy":
                    assert result.b - result.a <= 2 * keywords["epsilon"]
                    assert max(low - result.x, 0, result.x - high) <= keywords["epsilon"] * 1.00001
                for previous, current in zip(result.history, result.history[1:]):
                    assert previous["a"] <= current["a"] < current["b"] <= previous["b"]
                    if current.get("fc") == current.get("fd") and "decision" in current:
                        assert current["decision"] == "left"
                checked += 1
    try:
        METHODS["grid"](lambda x: x * x, -2, 2, epsilon=1e-6)
        raise AssertionError("Сеточный лимит не соблюден")
    except OverflowError:
        pass
    for name, method in METHODS.items():
        try:
            method(lambda x: x, -2, 2, epsilon=-1)
            raise AssertionError(name)
        except ValueError:
            pass
    golden = METHODS["golden"](lambda x: (x - 0.37) ** 2, -2, 2, epsilon=1e-6)
    rho = (math.sqrt(5) - 1) / 2
    for p, q in zip(golden.history, golden.history[1:]):
        assert abs(q["length"] / p["length"] - rho) < 1e-9
    for epsilon in [1e-2, 1e-4, 1e-6]:
        result = METHODS["fibonacci"](lambda x: (x - 0.37) ** 2, -2, 2, epsilon=epsilon)
        assert result.reason == "accuracy"
    print(f"Проверено запусков: {checked}; дополнительных проверок: 10")


if __name__ == "__main__":
    main()
