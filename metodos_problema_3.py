import numpy as np


SIGMA = 10.0
RHO = 28.0
BETA = 8.0 / 3.0


def sistema_lorenz(t, y, sigma=SIGMA, rho=RHO, beta=BETA):
    x, yy, z = y
    return np.array(
        [
            sigma * (yy - x),
            x * (rho - z) - yy,
            x * yy - beta * z,
        ],
        dtype=float,
    )


def _preparar_integracao(y0, t0, tf, h):
    y0 = np.asarray(y0, dtype=float)
    if y0.shape != (3,):
        raise ValueError("A condicao inicial do P3 deve ter tres componentes.")
    if h <= 0:
        raise ValueError("O passo h deve ser positivo.")
    if tf <= t0:
        raise ValueError("O instante final deve ser maior que o inicial.")

    n = int(round((tf - t0) / h))
    if n <= 0 or not np.isclose(t0 + n * h, tf, rtol=1e-10, atol=1e-12):
        raise ValueError("O intervalo deve ser divisivel pelo passo h.")

    t = np.linspace(t0, tf, n + 1)
    y = np.zeros((n + 1, 3), dtype=float)
    y[0] = y0
    return t, y, n


def integrar_euler(y0, t0, tf, h):
    """Euler explicito vetorial, metodo de ordem 1."""
    t, y, n = _preparar_integracao(y0, t0, tf, h)

    for k in range(n):
        y[k + 1] = y[k] + h * sistema_lorenz(t[k], y[k])

    return t, y, {"passos": n, "avaliacoes": n, "ordem": 1}


def integrar_rk4(y0, t0, tf, h):
    """Runge-Kutta classico vetorial, metodo de ordem 4."""
    t, y, n = _preparar_integracao(y0, t0, tf, h)

    for k in range(n):
        k1 = sistema_lorenz(t[k], y[k])
        k2 = sistema_lorenz(t[k] + h / 2, y[k] + h * k1 / 2)
        k3 = sistema_lorenz(t[k] + h / 2, y[k] + h * k2 / 2)
        k4 = sistema_lorenz(t[k] + h, y[k] + h * k3)
        y[k + 1] = y[k] + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6

    return t, y, {"passos": n, "avaliacoes": 4 * n, "ordem": 4}


def distancia_trajetorias(y1, y2):
    y1 = np.asarray(y1, dtype=float)
    y2 = np.asarray(y2, dtype=float)
    if y1.shape != y2.shape:
        raise ValueError("As trajetorias devem ter o mesmo formato.")
    return np.linalg.norm(y1 - y2, axis=1)


def interpolar_trajetoria(t_origem, y_origem, t_alvo):
    t_origem = np.asarray(t_origem, dtype=float)
    y_origem = np.asarray(y_origem, dtype=float)
    t_alvo = np.asarray(t_alvo, dtype=float)

    if y_origem.ndim != 2 or y_origem.shape[0] != len(t_origem):
        raise ValueError("A trajetoria de origem deve ter uma linha por instante.")

    y_interp = np.zeros((len(t_alvo), y_origem.shape[1]), dtype=float)
    for coluna in range(y_origem.shape[1]):
        y_interp[:, coluna] = np.interp(t_alvo, t_origem, y_origem[:, coluna])
    return y_interp


def encontrar_instante_separacao(t, distancias, limite):
    if limite <= 0:
        raise ValueError("O limite de separacao deve ser positivo.")

    t = np.asarray(t, dtype=float)
    distancias = np.asarray(distancias, dtype=float)
    indices = np.flatnonzero(distancias >= limite)
    if len(indices) == 0:
        return None
    return float(t[indices[0]])
