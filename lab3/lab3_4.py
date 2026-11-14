import numpy as np

NODES_X = np.array([0.0, 1.0, 2.0, 3.0, 4.0], dtype=float)
NODES_Y = np.array([0.0, 1.0, 1.4142, 1.7321, 2.0], dtype=float)
X_STAR = 2.0


def find_node_index(x, x_star):
    index = int(np.argmin(np.abs(x - x_star)))

    if abs(x[index] - x_star) > 1e-12:
        raise ValueError("Точка x* не совпадает с узлом таблицы")

    return index


def first_derivative_central(x, y, index):
    h = x[index + 1] - x[index]
    return (y[index + 1] - y[index - 1]) / (2.0 * h)


def second_derivative_central(x, y, index):
    h = x[index + 1] - x[index]
    return (y[index + 1] - 2.0 * y[index] + y[index - 1]) / (h**2)


def main():
    x = NODES_X
    y = NODES_Y

    print("Исходная таблица значений функции:")
    print("i\tx_i\ty_i")
    for i, (xi, yi) in enumerate(zip(x, y)):
        print(f"{i}\t{xi:.10g}\t{yi:.10g}")

    index = find_node_index(x, X_STAR)

    if index == 0 or index == len(x) - 1:
        raise ValueError("Для центральной разности нужен внутренний узел")

    if not np.allclose(np.diff(x), x[1] - x[0], rtol=1e-10, atol=1e-12):
        raise ValueError("Для центральной разности нужен равномерный шаг")

    used_x = x[index - 1 : index + 2]
    used_y = y[index - 1 : index + 2]

    first_derivative = first_derivative_central(x, y, index)
    second_derivative = second_derivative_central(x, y, index)

    print(f"\nТочка, в которой выполняется вычисление: x* = {X_STAR}")

    print("\nУзлы таблицы, использованные при вычислении производных:")
    print("x_i\t\ty_i")
    for xi, yi in zip(used_x, used_y):
        print(f"{xi:.10g}\t{yi:.10g}")

    print("\nЗначение первой производной:")
    print(f"f'(x*) ≈ {first_derivative:.10f}")

    print("\nЗначение второй производной:")
    print(f"f''(x*) ≈ {second_derivative:.10f}")


if __name__ == "__main__":
    main()
