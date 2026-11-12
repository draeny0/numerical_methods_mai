import numpy as np
import matplotlib.pyplot as plt

NODES_X = np.array([0.2, 0.6, 1.0, 1.4], dtype=float)
X_STAR = 0.8
F = np.log


def divided_differences(x, y):
    n = len(x)
    table = np.zeros((n, n), dtype=float)
    table[:, 0] = y

    for j in range(1, n):
        for i in range(n - j):
            table[i, j] = (table[i + 1, j - 1] - table[i, j - 1]) / (
                x[i + j] - x[i]
            )

    return table


def lagrange_value(x_nodes, y_nodes, x):
    result = 0.0

    for i in range(len(x_nodes)):
        term = y_nodes[i]
        for j in range(len(x_nodes)):
            if i != j:
                term *= (x - x_nodes[j]) / (x_nodes[i] - x_nodes[j])
        result += term

    return result


def newton_value(x_nodes, table, x):
    n = len(x_nodes)
    result = table[0, 0]
    product = 1.0

    for k in range(1, n):
        product *= x - x_nodes[k - 1]
        result += table[0, k] * product

    return result


def lagrange_polynomial(x_nodes, y_nodes):
    poly = np.poly1d([0.0])

    for i in range(len(x_nodes)):
        basis = np.poly1d([1.0])
        for j in range(len(x_nodes)):
            if i != j:
                basis *= np.poly1d([1.0, -x_nodes[j]])
        basis /= x_nodes[i] - x_nodes[j]
        poly += y_nodes[i] * basis

    return poly


def format_polynomial(coeffs_desc, var="x"):
    terms = []
    n = len(coeffs_desc) - 1

    for idx, coeff in enumerate(coeffs_desc):
        degree = n - idx
        if abs(coeff) < 1e-10:
            continue

        c_abs = abs(coeff)

        if degree == 0:
            body = f"{c_abs:.10g}"
        elif degree == 1:
            body = f"{c_abs:.10g}*{var}" if abs(c_abs - 1.0) > 1e-10 else var
        else:
            body = (
                f"{c_abs:.10g}*{var}^{degree}"
                if abs(c_abs - 1.0) > 1e-10
                else f"{var}^{degree}"
            )

        if not terms:
            terms.append(("-" if coeff < 0 else "") + body)
        else:
            terms.append((" - " if coeff < 0 else " + ") + body)

    return "".join(terms) if terms else "0"


def format_newton_polynomial(x_nodes, table, var="x"):
    terms = []
    n = len(x_nodes)

    for k in range(n):
        coeff = table[0, k]
        if abs(coeff) < 1e-10:
            continue

        c_abs = abs(coeff)
        factors = [f"({var} - {x_nodes[j]:.10g})" for j in range(k)]

        if k == 0:
            body = f"{c_abs:.10g}"
        else:
            factor_str = "*".join(factors)
            if abs(c_abs - 1.0) > 1e-10:
                body = f"{c_abs:.10g}*{factor_str}"
            else:
                body = factor_str

        if not terms:
            terms.append(("-" if coeff < 0 else "") + body)
        else:
            terms.append((" - " if coeff < 0 else " + ") + body)

    return "".join(terms) if terms else "0"


def main():
    x = NODES_X
    y = F(x)

    table = divided_differences(x, y)
    lagrange_poly = lagrange_polynomial(x, y)

    print("Исходные узлы интерполяции:")
    print("i\tx_i\ty_i")
    for i, (xi, yi) in enumerate(zip(x, y)):
        print(f"{i}\t{xi:.10g}\t{yi:.10g}")

    print("\nИнтерполяционный многочлен Лагранжа:")
    print(f"L(x) = {format_polynomial(lagrange_poly.c)}")

    print("\nТаблица разделённых разностей:")
    print("i\tx_i\t" + "\t".join(f"j={j}" for j in range(len(x))))
    for i in range(len(x)):
        row = [f"{table[i, j]: .10g}" for j in range(len(x) - i)]
        print(f"{i}\t{x[i]:.10g}\t" + "\t".join(row))

    print("\nИнтерполяционный многочлен Ньютона:")
    print(f"N(x) = {format_newton_polynomial(x, table)}")

    lagrange_at_star = lagrange_value(x, y, X_STAR)
    newton_at_star = newton_value(x, table, X_STAR)
    exact_at_star = F(X_STAR)

    print(f"\nЗначение многочлена Лагранжа в x* = {X_STAR}:")
    print(f"L(x*) = {lagrange_at_star:.10f}")

    print(f"\nЗначение многочлена Ньютона в x* = {X_STAR}:")
    print(f"N(x*) = {newton_at_star:.10f}")

    print(f"\nТочное значение f(x*) = ln({X_STAR}):")
    print(f"f(x*) = {exact_at_star:.10f}")

    print("\nАбсолютная погрешность интерполяции:")
    print(f"|L(x*) - f(x*)| = {abs(lagrange_at_star - exact_at_star):.10e}")
    print(f"|N(x*) - f(x*)| = {abs(newton_at_star - exact_at_star):.10e}")

    print("\nРазность между результатами методов Лагранжа и Ньютона:")
    print(f"|L(x*) - N(x*)| = {abs(lagrange_at_star - newton_at_star):.10e}")

    x_plot = np.linspace(x.min() - 0.05, x.max() + 0.05, 400)
    y_function = F(x_plot)
    y_lagrange = np.array([lagrange_value(x, y, value) for value in x_plot])
    y_newton = np.array([newton_value(x, table, value) for value in x_plot])

    plt.figure(figsize=(10, 6))
    plt.plot(x_plot, y_function, label="f(x) = ln(x)")
    plt.plot(x_plot, y_lagrange, label="Многочлен Лагранжа")
    plt.plot(x_plot, y_newton, "--", label="Многочлен Ньютона")
    plt.scatter(x, y, color="black", zorder=5, label="Узлы интерполяции")
    plt.scatter(
        [X_STAR],
        [exact_at_star],
        color="red",
        zorder=6,
        label=f"x* = {X_STAR}",
    )
    plt.xlabel("x")
    plt.ylabel("y")
    plt.grid(True)
    plt.legend()
    plt.title("Интерполяция Лагранжа и Ньютона")
    plt.show()


if __name__ == "__main__":
    main()