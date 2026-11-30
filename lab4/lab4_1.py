import matplotlib.pyplot as plt
import numpy as np

A = 0.0
B = 1.0
H = 0.1
INITIAL = (1.0, 2.0)


def system(x, values):
    y, z = values
    return np.array([z, (1 + 2 * np.tan(x)**2) * y])


def exact_solution(x):
    return (1 + x) / np.cos(x) + np.sin(x)


def euler(func, x, initial):
    h = (x[-1] - x[0]) / (len(x) - 1)
    values = np.zeros((len(x), len(initial)))
    values[0] = initial

    for i in range(len(x) - 1):
        values[i + 1] = values[i] + h * func(x[i], values[i])

    return values


def runge_kutta(func, x, initial):
    h = (x[-1] - x[0]) / (len(x) - 1)
    values = np.zeros((len(x), len(initial)))
    values[0] = initial

    for i in range(len(x) - 1):
        k1 = h * func(x[i], values[i])
        k2 = h * func(x[i] + h / 2, values[i] + k1 / 2)
        k3 = h * func(x[i] + h / 2, values[i] + k2 / 2)
        k4 = h * func(x[i] + h, values[i] + k3)
        values[i + 1] = values[i] + (k1 + 2 * k2 + 2 * k3 + k4) / 6

    return values


def adams(func, x, initial):
    h = (x[-1] - x[0]) / (len(x) - 1)
    values = np.zeros((len(x), len(initial)))
    slopes = np.zeros_like(values)
    values[:4] = runge_kutta(func, x[:4], initial)
    for i in range(4):
        slopes[i] = func(x[i], values[i])

    for i in range(3, len(x) - 1):
        values[i + 1] = values[i] + h / 24 * (
            55 * slopes[i] - 59 * slopes[i - 1] + 37 * slopes[i - 2] - 9 * slopes[i - 3]
        )
        slopes[i + 1] = func(x[i + 1], values[i + 1])

    return values


def runge_romberg_error(y, y_half, p):
    return np.abs(y_half[::2] - y) / (2**p - 1)


def print_results(x, x_half, exact_solution, results):
    exact = exact_solution(x)
    exact_half = exact_solution(x_half)
    h = (x[-1] - x[0]) / (len(x) - 1)
    print(f"Отрезок [{x[0]:.8f}; {x[-1]:.8f}], h = {h:.8g}, h/2 = {h / 2:.8g}")

    for name, p, y, y_half in results:
        error = np.abs(y - exact)
        error_half = np.abs(y_half - exact_half)
        error_rr = runge_romberg_error(y, y_half, p)

        print(f"\n{name}, порядок p = {p}")
        print(
            f"{'x':>12}{'y(h)':>15}{'y(h/2)':>15}{'y точное':>15}"
            f"{'|ошибка h|':>15}{'|ошибка h/2|':>15}{'Р–Р для h/2':>15}"
        )
        for i, xi in enumerate(x):
            print(
                f"{xi:12.8f}{y[i]:15.9f}{y_half[2 * i]:15.9f}{exact[i]:15.9f}"
                f"{error[i]:15.6e}{error_half[2 * i]:15.6e}{error_rr[i]:15.6e}"
            )

        print(f"Максимальная абсолютная погрешность на сетке h   = {max(error):.6e}")
        print(f"Максимальная абсолютная погрешность на сетке h/2 = {max(error_half):.6e}")
        print(f"Максимальная оценка Рунге–Ромберга для h/2 в общих узлах = {max(error_rr):.6e}")


def plot_solutions(x, x_half, exact_solution, results, title):
    fig, (solution_ax, error_ax) = plt.subplots(1, 2, figsize=(13, 5.4))
    fig.suptitle(title)

    x_plot = np.linspace(x[0], x[-1], 400)
    solution_ax.plot(x_plot, exact_solution(x_plot), color="black", label="Точное решение")

    h = (x[-1] - x[0]) / (len(x) - 1)
    exact = exact_solution(x)
    exact_half = exact_solution(x_half)
    markers = ("o", "s", "^")
    colors = ("tab:blue", "tab:orange", "tab:green")

    for marker, color, (name, _, y, y_half) in zip(markers, colors, results):
        solution_ax.plot(x_half, y_half, "--", color=color, label=f"{name}, h = {h / 2:.5g}")
        solution_ax.plot(
            x, y, marker, color=color, markerfacecolor="none", label=f"{name}, h = {h:.5g}"
        )
        error_ax.semilogy(x, np.abs(y - exact), marker + "-", color=color, nonpositive="mask")
        error_ax.semilogy(
            x_half, np.abs(y_half - exact_half), "--", color=color, nonpositive="mask"
        )

    solution_ax.set_title("Численное и точное решения")
    solution_ax.set_ylabel("y")
    solution_ax.legend(fontsize=8)
    error_ax.set_title("Абсолютная погрешность\nСплошная линия — h, штриховая — h/2")
    error_ax.set_ylabel("|y численное − y точное|")
    for ax in (solution_ax, error_ax):
        ax.set_xlabel("x")
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    plt.show()


def main():
    n = round((B - A) / H)
    x = np.linspace(A, B, n + 1)
    x_half = np.linspace(A, B, 2 * n + 1)
    methods = [
        ("Эйлер", euler, 1),
        ("Рунге–Кутта", runge_kutta, 4),
        ("Адамс", adams, 4),
    ]

    results = []
    for name, method, p in methods:
        y = method(system, x, INITIAL)[:, 0]
        y_half = method(system, x_half, INITIAL)[:, 0]
        results.append((name, p, y, y_half))

    print_results(x, x_half, exact_solution, results)
    plot_solutions(x, x_half, exact_solution, results, "4.1. Задача Коши, вариант 5")


if __name__ == "__main__":
    main()
