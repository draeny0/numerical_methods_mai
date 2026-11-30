import numpy as np

from lab1.lab1_2 import tridiagonal_matrix_algorithm
from lab4.lab4_1 import plot_solutions, print_results, runge_kutta

A = np.pi / 4
B = np.pi / 3
LEFT_DERIVATIVE = 3 + np.pi / 2
RIGHT_CONDITION = 3 + np.pi * (4 - np.sqrt(3)) / 3
N = 10


def coefficient(x):
    return 2 * (1 + np.tan(x)**2)


def system(x, values):
    y, z = values
    return np.array([z, coefficient(x) * y])


def exact_solution(x):
    return 1 + (x + 1) * np.tan(x)


def shooting(x):
    def solve(initial_y):
        values = runge_kutta(system, x, (initial_y, LEFT_DERIVATIVE))
        y_right, z_right = values[-1]
        return values, z_right - y_right - RIGHT_CONDITION

    y0, y1 = 0.0, 1.0
    _, residual0 = solve(y0)
    _, residual1 = solve(y1)
    initial_y = y1 - residual1 * (y1 - y0) / (residual1 - residual0)
    values, _ = solve(initial_y)

    return values[:, 0]


def finite_difference(x):
    h = (x[-1] - x[0]) / (len(x) - 1)
    c = 2 + h**2 * coefficient(x[1:-1])
    matrix = np.zeros((len(x), 4))

    matrix[1:-1, 0] = 1
    matrix[1:-1, 1] = -c
    matrix[1:-1, 2] = 1

    matrix[0] = [0, -2, 4 - c[0], 2 * h * LEFT_DERIVATIVE]
    matrix[-1] = [c[-1] - 4, 2 - 2 * h, 0, 2 * h * RIGHT_CONDITION]
    y, _, _ = tridiagonal_matrix_algorithm(matrix)

    return y


def main():
    x = np.linspace(A, B, N + 1)
    x_half = np.linspace(A, B, 2 * N + 1)
    methods = [
        ("Стрельба", shooting, 4),
        ("Конечные разности", finite_difference, 2),
    ]

    results = []
    for name, method, p in methods:
        results.append((name, p, method(x), method(x_half)))

    print_results(x, x_half, exact_solution, results)
    plot_solutions(x, x_half, exact_solution, results, "4.2. Краевая задача, вариант 5")


if __name__ == "__main__":
    main()
