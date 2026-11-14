import numpy as np

A = -1.0
B = 1.0
H1 = 0.5
H2 = 0.25


def f(x):
    return 1.0 / ((2.0 * x + 7.0) * (3.0 * x + 4.0))


def left_rectangles(func, a, b, n):
    h = (b - a) / n
    result = 0.0

    for i in range(n):
        result += func(a + i * h)

    return h * result


def right_rectangles(func, a, b, n):
    h = (b - a) / n
    result = 0.0

    for i in range(1, n + 1):
        result += func(a + i * h)

    return h * result


def middle_rectangles(func, a, b, n):
    h = (b - a) / n
    result = 0.0

    for i in range(n):
        result += func(a + (i + 0.5) * h)

    return h * result


def trapezoid(func, a, b, n):
    h = (b - a) / n
    result = 0.5 * (func(a) + func(b))

    for i in range(1, n):
        result += func(a + i * h)

    return h * result


def simpson(func, a, b, n):
    h = (b - a) / n
    result = 0.0

    for i in range(n):
        x_left = a + i * h
        x_right = a + (i + 1) * h
        x_middle = (x_left + x_right) / 2.0

        result += (
            func(x_left)
            + 4.0 * func(x_middle)
            + func(x_right)
        )

    return result * h / 6.0


def exact_integral(a, b):
    return (1.0 / 13.0) * np.log((3.0 * b + 4.0) / (2.0 * b + 7.0)) - (
        1.0 / 13.0
    ) * np.log((3.0 * a + 4.0) / (2.0 * a + 7.0))


def runge_romberg(i_h1, i_h2, p, h1, h2):
    if not h1 > h2 > 0:
        raise ValueError("Необходимо, чтобы h1 > h2 > 0")

    k = h1 / h2
    refined = i_h2 + (i_h2 - i_h1) / (k**p - 1)
    error_estimate = abs(i_h2 - i_h1) / (k**p - 1)
    return refined, error_estimate


def main():
    if not H1 > H2 > 0 or B <= A:
        raise ValueError("Необходимо, чтобы h1 > h2 > 0 и A < B")

    n1 = int(round((B - A) / H1))
    n2 = int(round((B - A) / H2))

    if n1 <= 0 or n2 <= 0 or not (
        np.isclose(n1 * H1, B - A, rtol=1e-10, atol=1e-12)
        and np.isclose(n2 * H2, B - A, rtol=1e-10, atol=1e-12)
    ):
        raise ValueError("Шаги должны делить отрезок интегрирования без остатка")

    methods = [
        ("Левые прямоугольники", left_rectangles, 1),
        ("Правые прямоугольники", right_rectangles, 1),
        ("Средние прямоугольники", middle_rectangles, 2),
        ("Трапеции", trapezoid, 2),
        ("Симпсон", simpson, 4),
    ]

    exact_value = exact_integral(A, B)
    results = []

    print(f"Отрезок интегрирования: [{A}; {B}]")
    print(f"h1 = {H1}, n1 = {n1}")
    print(f"h2 = {H2}, n2 = {n2}")

    print("\nРезультаты численного интегрирования:")
    print(
        f"{'Метод':<28}"
        f"{'I(h1)':>16}"
        f"{'I(h2)':>16}"
        f"{'p':>4}"
        f"{'I_RR':>16}"
        f"{'погр. h2':>20}"
    )

    for name, method, p in methods:
        value_h1 = method(f, A, B, n1)
        value_h2 = method(f, A, B, n2)
        refined, error_estimate = runge_romberg(value_h1, value_h2, p, H1, H2)

        results.append(
            {
                "name": name,
                "value_h1": value_h1,
                "value_h2": value_h2,
                "p": p,
                "refined": refined,
                "error_estimate": error_estimate,
            }
        )

        print(
            f"{name:<28}"
            f"{value_h1:>16.10f}"
            f"{value_h2:>16.10f}"
            f"{p:>4d}"
            f"{refined:>16.10f}"
            f"{error_estimate:>20.10e}"
        )

    print(f"\nТочное значение интеграла: {exact_value:.10f}")

    print("\nАбсолютные погрешности численных методов:")
    print(
        f"{'Метод':<28}{'|I(h1)-I|':>18}{'|I(h2)-I|':>18}{'|I_RR-I|':>18}"
    )

    for item in results:
        error_h1 = abs(item["value_h1"] - exact_value)
        error_h2 = abs(item["value_h2"] - exact_value)
        error_refined = abs(item["refined"] - exact_value)
        print(
            f"{item['name']:<28}"
            f"{error_h1:>18.10e}"
            f"{error_h2:>18.10e}"
            f"{error_refined:>18.10e}"
        )

    best_result = min(results, key=lambda item: abs(item["value_h2"] - exact_value))

    print("\nНаиболее точный метод по результату с шагом h2:")
    print(
        f"{best_result['name']} "
        f"(|I(h2) - I| = {abs(best_result['value_h2'] - exact_value):.10e})"
    )


    best_refined = min(results, key=lambda item: abs(item["refined"] - exact_value))

    print("\nНаиболее точный метод после уточнения Рунге–Ромберга:")
    print(
        f"{best_refined['name']} "
        f"(|I_RR - I| = {abs(best_refined['refined'] - exact_value):.10e})"
    )


if __name__ == "__main__":
    main()
