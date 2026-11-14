import numpy as np
import matplotlib.pyplot as plt

from lab1.lab1_1 import solve_sle_using_lu
from lab3.lab3_1 import format_polynomial

NODES_X = np.array([0.1, 0.5, 0.9, 1.3, 1.7, 2.1], dtype=float)
NODES_Y = np.array(
    [-2.3026, -0.69315, -0.10536, 0.26236, 0.53063, 0.74194], dtype=float
)


def fit_polynomial(x, y, degree):
    size = degree + 1
    matrix = np.zeros((size, size))
    rhs = np.zeros(size)

    for i in range(size):
        for j in range(size):
            matrix[i, j] = np.sum(x ** (i + j))
        rhs[i] = np.sum(y * x ** i)

    coeffs = solve_sle_using_lu(matrix, rhs)

    return coeffs, matrix, rhs


def print_normal_equations(matrix, rhs, degree):
    print(f"\nСистема нормальных уравнений для P{degree}(x):")
    for i in range(len(rhs)):
        row = " ".join(f"{value:>15.10g}" for value in matrix[i])
        print(f"{row} | {rhs[i]:>15.10g}")


def polynomial_value(coeffs, x):
    return np.polynomial.polynomial.polyval(x, coeffs)


def main():
    x = NODES_X
    y = NODES_Y

    coeffs_1, matrix_1, rhs_1 = fit_polynomial(x, y, 1)
    coeffs_2, matrix_2, rhs_2 = fit_polynomial(x, y, 2)
    coeffs_3, matrix_3, rhs_3 = fit_polynomial(x, y, 3)

    print_normal_equations(matrix_1, rhs_1, 1)
    print_normal_equations(matrix_2, rhs_2, 2)
    print_normal_equations(matrix_3, rhs_3, 3)

    values_1 = polynomial_value(coeffs_1, x)
    values_2 = polynomial_value(coeffs_2, x)
    values_3 = polynomial_value(coeffs_3, x)

    mse_1 = np.mean((y - values_1) ** 2)
    mse_2 = np.mean((y - values_2) ** 2)
    mse_3 = np.mean((y - values_3) ** 2)

    print("\nКоэффициенты многочлена первой степени:")
    print("P1(x) = a0 + a1*x")
    for i, coeff in enumerate(coeffs_1):
        print(f"a{i} = {coeff:.10f}")

    print("\nКоэффициенты многочлена второй степени:")
    print("P2(x) = a0 + a1*x + a2*x^2")
    for i, coeff in enumerate(coeffs_2):
        print(f"a{i} = {coeff:.10f}")

    print("\nКоэффициенты многочлена третьей степени:")
    print("P3(x) = a0 + a1*x + a2*x^2 + a3*x^3")
    for i, coeff in enumerate(coeffs_3):
        print(f"a{i} = {coeff:.10f}")

    print("\nПолученные многочлены:")
    print(f"P1(x) = {format_polynomial(coeffs_1, ascending=True)}")
    print(f"P2(x) = {format_polynomial(coeffs_2, ascending=True)}")
    print(f"P3(x) = {format_polynomial(coeffs_3, ascending=True)}")

    print("\nЗначения MSE:")
    print(f"MSE1 = {mse_1:.10e}")
    print(f"MSE2 = {mse_2:.10e}")
    print(f"MSE3 = {mse_3:.10e}")

    print("\nСуммы квадратов ошибок:")
    print(f"SSE1 = {mse_1 * len(y):.10e}")
    print(f"SSE2 = {mse_2 * len(y):.10e}")
    print(f"SSE3 = {mse_3 * len(y):.10e}")

    mse_values = [mse_1, mse_2, mse_3]
    best_degree = int(np.argmin(mse_values)) + 1
    print("\nСравнение ошибок:")
    print(f"Лучший результат даёт многочлен степени {best_degree}.")

    x_plot = np.linspace(x.min() - 0.2, x.max() + 0.2, 400)

    plt.figure(figsize=(10, 6))
    plt.scatter(x, y, color="black", zorder=5, label="Исходные данные")
    plt.plot(x_plot, polynomial_value(coeffs_1, x_plot), label="P1(x)")
    plt.plot(x_plot, polynomial_value(coeffs_2, x_plot), label="P2(x)")
    plt.plot(x_plot, polynomial_value(coeffs_3, x_plot), label="P3(x)")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.grid(True)
    plt.legend()
    plt.title("Метод наименьших квадратов")
    plt.show()


if __name__ == "__main__":
    main()
