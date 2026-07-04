import numpy as np
from scipy.linalg import expm
from scipy.linalg import solve as lin_solve


# ---------------------------------------------------------------------------
# Definicao do sistema rigido do P1
# ---------------------------------------------------------------------------
A = np.array([
    [-80.6,  119.4],
    [ 79.6, -120.4],
])

Y0 = np.array([2.0, 1.0])


def sistema_rigido(t, y):
    """Sistema linear rigido do P1: y' = A y."""
    return A @ y


def autovalores_sistema():
    """Autovalores de A (usados para a analise de rigidez/estabilidade)."""
    return np.linalg.eigvals(A)


def razao_rigidez():
    """Razao de rigidez |lambda_max| / |lambda_min| (em modulo)."""
    autov = np.abs(autovalores_sistema())
    return autov.max() / autov.min()


def solucao_exata(t, y0=Y0):
    """Solucao exata via exponencial de matriz: y(t) = expm(A t) y0."""
    t = np.atleast_1d(t).astype(float)
    y = np.zeros((len(t), 2))
    for i, ti in enumerate(t):
        y[i] = expm(A * ti) @ y0
    return y if len(t) > 1 else y[0]


def erro_maximo(t, y_num, y0=Y0):
    """Erro maximo (norma euclidiana) entre solucao numerica e exata."""
    y_ex = solucao_exata(t, y0)
    return np.max(np.linalg.norm(y_num - y_ex, axis=1))


def _grade(t0, tf, h):
    n = int(round((tf - t0) / h))
    return np.linspace(t0, tf, n + 1)


# ---------------------------------------------------------------------------
# Metodos explicitos
# ---------------------------------------------------------------------------
def euler_explicito(y0, t0, tf, h):
    """Euler explicito, ordem 1."""
    t = _grade(t0, tf, h)
    y = np.zeros((len(t), 2))
    y[0] = y0
    for k in range(len(t) - 1):
        y[k + 1] = y[k] + h * sistema_rigido(t[k], y[k])
    return t, y


def rk4(y0, t0, tf, h):
    """Runge-Kutta classico de quarta ordem, explicito."""
    t = _grade(t0, tf, h)
    y = np.zeros((len(t), 2))
    y[0] = y0
    for k in range(len(t) - 1):
        tk, yk = t[k], y[k]
        k1 = sistema_rigido(tk, yk)
        k2 = sistema_rigido(tk + h / 2, yk + h / 2 * k1)
        k3 = sistema_rigido(tk + h / 2, yk + h / 2 * k2)
        k4 = sistema_rigido(tk + h, yk + h * k3)
        y[k + 1] = yk + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return t, y


# ---------------------------------------------------------------------------
# Metodos implicitos (sistema linear -> resolucao direta, sem iteracao)
# ---------------------------------------------------------------------------
def euler_implicito(y0, t0, tf, h):
    """Euler implicito (BDF-1), ordem 1. (I - hA) y_{k+1} = y_k."""
    t = _grade(t0, tf, h)
    y = np.zeros((len(t), 2))
    y[0] = y0
    M = np.eye(2) - h * A
    for k in range(len(t) - 1):
        y[k + 1] = lin_solve(M, y[k])
    return t, y


def crank_nicolson(y0, t0, tf, h):
    """Trapezio / Crank-Nicolson, ordem 2, A-estavel.
    (I - h/2 A) y_{k+1} = (I + h/2 A) y_k."""
    t = _grade(t0, tf, h)
    y = np.zeros((len(t), 2))
    y[0] = y0
    I = np.eye(2)
    M_esq = I - (h / 2) * A
    M_dir = I + (h / 2) * A
    for k in range(len(t) - 1):
        y[k + 1] = lin_solve(M_esq, M_dir @ y[k])
    return t, y


def theta_metodo(y0, t0, tf, h, theta=0.6):
    """Theta-metodo (bonus): generaliza Euler explicito (theta=0),
    trapezio (theta=0.5) e Euler implicito (theta=1).
    (I - theta h A) y_{k+1} = (I + (1-theta) h A) y_k.
    Para theta > 0.5, o metodo e A-estavel."""
    t = _grade(t0, tf, h)
    y = np.zeros((len(t), 2))
    y[0] = y0
    I = np.eye(2)
    M_esq = I - theta * h * A
    M_dir = I + (1 - theta) * h * A
    for k in range(len(t) - 1):
        y[k + 1] = lin_solve(M_esq, M_dir @ y[k])
    return t, y


def diverge(y, limite=1e6):
    """Indica se a trajetoria numerica explodiu (instabilidade)."""
    return bool(np.any(np.abs(y) > limite))
