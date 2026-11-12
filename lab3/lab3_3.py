import numpy as np
import matplotlib.pyplot as plt

NODES_X = np.array([0.1, 0.5, 0.9, 1.3, 1.7, 2.1], dtype=float)
NODES_Y = np.array(
    [-2.3026, -0.69315, -0.10536, 0.26236, 0.53063, 0.74194], dtype=float
)


def fit_polynomial(x, y, degree):
    matrix = np.vander(x, degree + 1, increasing=True)
    coeffs, residuals, rank, singular_values = np.linalg.lstsq(
        matrix, y, rcond=None
    )
    return coeffs


def polynomial_value(coeffs, x):
    return np.polynomial.polynomial.polyval(x, coeffs)


def format_polynomial_asc(coeffs, var="x"):
    terms = []

    for degree, coeff in enumerate(coeffs):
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


def main():
    x = NODES_X
    y = NODES_Y

    coeffs_1 = fit_polynomial(x, y, 1)
    coeffs_2 = fit_polynomial(x, y, 2)
    coeffs_3 = fit_polynomial(x, y, 3)

    values_1 = polynomial_value(coeffs_1, x)
    values_2 = polynomial_value(coeffs_2, x)
    values_3 = polynomial_value(coeffs_3, x)

    mse_1 = np.mean((y - values_1) ** 2)
    mse_2 = np.mean((y - values_2) ** 2)
    mse_3 = np.mean((y - values_3) ** 2)

    print("Коэффициенты многочлена первой степени:")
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
    print(f"P1(x) = {format_polynomial_asc(coeffs_1)}")
    print(f"P2(x) = {format_polynomial_asc(coeffs_2)}")
    print(f"P3(x) = {format_polynomial_asc(coeffs_3)}")

    print("\nЗначения MSE:")
    print(f"MSE1 = {mse_1:.10e}")
    print(f"MSE2 = {mse_2:.10e}")
    print(f"MSE3 = {mse_3:.10e}")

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