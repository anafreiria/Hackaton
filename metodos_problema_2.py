import numpy as np


def sistema_oscilador(t, y):
    """Sistema do P2: u' = v e v' = -u."""
    u, v = y
    return np.array([v, -u], dtype=float)


def solucao_exata(t):
    """Solucao exata para u(0)=1 e v(0)=0."""
    return np.column_stack((np.cos(t), -np.sin(t)))


def energia(y):
    """Energia E = 1/2 * (u^2 + v^2)."""
    u = y[:, 0]
    v = y[:, 1]
    return 0.5 * (u**2 + v**2)


def erro_maximo(y_num, y_exata):
    return np.max(np.linalg.norm(y_num - y_exata, axis=1))


def euler_explicito(y0, t0, tf, h):
    """Euler explicito, metodo de ordem 1."""
    n = int(round((tf - t0) / h))
    t = np.linspace(t0, tf, n + 1)
    y = np.zeros((n + 1, 2), dtype=float)
    y[0] = y0

    for k in range(n):
        y[k + 1] = y[k] + h * sistema_oscilador(t[k], y[k])

    return t, y


def rk4(y0, t0, tf, h):
    """Runge-Kutta classico de quarta ordem."""
    n = int(round((tf - t0) / h))
    t = np.linspace(t0, tf, n + 1)
    y = np.zeros((n + 1, 2), dtype=float)
    y[0] = y0

    for k in range(n):
        k1 = sistema_oscilador(t[k], y[k])
        k2 = sistema_oscilador(t[k] + h / 2, y[k] + h * k1 / 2)
        k3 = sistema_oscilador(t[k] + h / 2, y[k] + h * k2 / 2)
        k4 = sistema_oscilador(t[k] + h, y[k] + h * k3)
        y[k + 1] = y[k] + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6

    return t, y


def euler_simpletico(y0, t0, tf, h):
    """Euler simpletico: atualiza v primeiro e depois u usando v novo."""
    n = int(round((tf - t0) / h))
    t = np.linspace(t0, tf, n + 1)
    y = np.zeros((n + 1, 2), dtype=float)
    y[0] = y0

    for k in range(n):
        u, v = y[k]
        v_novo = v - h * u
        u_novo = u + h * v_novo
        y[k + 1] = [u_novo, v_novo]

    return t, y


def verlet(y0, t0, tf, h):
    """Metodo de Störmer-Verlet, simpletico de ordem 2."""
    n = int(round((tf - t0) / h))
    t = np.linspace(t0, tf, n + 1)
    y = np.zeros((n + 1, 2), dtype=float)
    y[0] = y0

    for k in range(n):
        u, v = y[k]
        v_meio = v - (h / 2) * u
        u_novo = u + h * v_meio
        v_novo = v_meio - (h / 2) * u_novo
        y[k + 1] = [u_novo, v_novo]

    return t, y
