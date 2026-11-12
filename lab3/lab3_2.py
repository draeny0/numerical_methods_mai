import numpy as np
import matplotlib.pyplot as plt

NODES_X = np.array([0.1, 0.5, 0.9, 1.3, 1.7], dtype=float)
NODES_Y = np.array(
    [-2.3026, -0.69315, -0.10536, 0.26236, 0.53063], dtype=float
)
X_STAR = 0.8


def solve_tridiagonal(lower, diag, upper, rhs):
    n = len(rhs)
    if n == 0:
        return np.array([])

    cp = np.zeros(n)
    dp = np.zeros(n)

    cp[0] = upper[0] / diag[0]
    dp[0] = rhs[0] / diag[0]

    for i in range(1, n):
        denominator = diag[i] - lower[i] * cp[i - 1]
        cp[i] = upper[i] / denominator if i < n - 1 else 0.0
        dp[i] = (rhs[i] - lower[i] * dp[i - 1]) / denominator

    x = np.zeros(n)
    x[-1] = dp[-1]

    for i in range(n - 2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i + 1]

    return x


def natural_cubic_spline(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    n = len(x) - 1
    h = np.diff(x)

    c_full = np.zeros(n + 1)

    if n > 1:
        unknown_count = n - 1
        lower = np.zeros(unknown_count)
        diag = np.zeros(unknown_count)
        upper = np.zeros(unknown_count)
        rhs = np.zeros(unknown_count)

        for j in range(unknown_count):
            i = j + 1
            lower[j] = h[i - 1]
            diag[j] = 2.0 * (h[i - 1] + h[i])
            upper[j] = h[i]
            rhs[j] = 3.0 * (
                (y[i + 1] - y[i]) / h[i] - (y[i] - y[i - 1]) / h[i - 1]
            )

        lower[0] = 0.0
        upper[-1] = 0.0

        c_full[1:-1] = solve_tridiagonal(lower, diag, upper, rhs)

    a = y[:-1].copy()
    b = np.zeros(n)
    c = np.zeros(n)
    d = np.zeros(n)

    for i in range(n):
        b[i] = (y[i + 1] - y[i]) / h[i] - h[i] * (
            2.0 * c_full[i] + c_full[i + 1]
        ) / 3.0
        c[i] = c_full[i]
        d[i] = (c_full[i + 1] - c_full[i]) / (3.0 * h[i])

    return a, b, c, d, c_full


def spline_segment_value(x_value, x, a, b, c, d, index):
    t = x_value - x[index]
    return a[index] + b[index] * t + c[index] * t**2 + d[index] * t**3


def spline_value(x_star, x, a, b, c, d):
    n = len(a)

    for i in range(n):
        if x[i] - 1e-12 <= x_star <= x[i + 1] + 1e-12:
            return spline_segment_value(x_star, x, a, b, c, d, i), i

    raise ValueError("Точка x* находится вне интервала сплайна")


def format_node_value(value):
    return "---" if value is None else f"{value: .10f}"


def main():
    x = NODES_X
    y = NODES_Y

    a, b, c, d, c_full = natural_cubic_spline(x, y)

    print("Исходные узлы и значения функции:")
    print("i\tx_i\ty_i")
    for i, (xi, yi) in enumerate(zip(x, y)):
        print(f"{i}\t{xi:.10g}\t{yi:.10g}")

    print("\nКоэффициенты кубического сплайна:")
    print("S_i(x) = a_i + b_i*(x - x_i) + c_i*(x - x_i)^2 + d_i*(x - x_i)^3")
    print("i\tИнтервал\t\ta_i\t\tb_i\t\tc_i\t\td_i")
    for i in range(len(a)):
        print(
            f"{i}\t[{x[i]:.4g}; {x[i + 1]:.4g}]\t"
            f"{a[i]: .10f}\t{b[i]: .10f}\t{c[i]: .10f}\t{d[i]: .10f}"
        )

    spline_at_star, interval_index = spline_value(X_STAR, x, a, b, c, d)

    print(f"\nТочка x* = {X_STAR}")
    print(f"S(x*) = {spline_at_star:.10f}")
    print(
        f"Номер интервала, содержащего x*: {interval_index + 1} "
        f"([{x[interval_index]:.4g}; {x[interval_index + 1]:.4g}])"
    )

    print("\nПроверка прохождения сплайна через исходные узлы:")
    print("i\tx_i\ty_i\t\tS_left(x_i)\tS_right(x_i)")

    for i in range(len(x)):
        left_value = (
            spline_segment_value(x[i], x, a, b, c, d, i - 1) if i > 0 else None
        )
        right_value = (
            spline_segment_value(x[i], x, a, b, c, d, i)
            if i < len(a)
            else None
        )

        print(
            f"{i}\t{x[i]:.4g}\t{y[i]: .10f}\t"
            f"{format_node_value(left_value)}\t{format_node_value(right_value)}"
        )

    print("\nЗначения второй производной на концах интервала:")
    print(f"S''(x_0) = {2.0 * c_full[0]:.10e}")
    print(f"S''(x_n) = {2.0 * c_full[-1]:.10e}")

    plt.figure(figsize=(10, 6))

    for i in range(len(a)):
        x_segment = np.linspace(x[i], x[i + 1], 100)
        y_segment = (
            a[i]
            + b[i] * (x_segment - x[i])
            + c[i] * (x_segment - x[i]) ** 2
            + d[i] * (x_segment - x[i]) ** 3
        )
        plt.plot(x_segment, y_segment, label=f"Участок {i + 1}")

    plt.scatter(x, y, color="black", zorder=5, label="Исходные узлы")
    plt.scatter(
        [X_STAR],
        [spline_at_star],
        color="red",
        zorder=6,
        label=f"(x*, S(x*)) = ({X_STAR}, {spline_at_star:.6f})",
    )
    plt.xlabel("x")
    plt.ylabel("S(x)")
    plt.grid(True)
    plt.legend()
    plt.title("Кубический сплайн")
    plt.show()


if __name__ == "__main__":
    main()