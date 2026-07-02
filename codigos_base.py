
def euler(f, x0, y0, b, h):
    """Euler --- O(h). f: callable(x, y) -> float."""
    n = int(round((b - x0) / h))
    x = np.linspace(x0, b, n + 1)
    y = np.zeros(n + 1); y[0] = y0
    for j in range(n):
        y[j+1] = y[j] + h * f(x[j], y[j])
    return x, y

def heun(f, x0, y0, b, h):
    """Heun (Euler Melhorado) --- O(h^2)."""
    n = int(round((b - x0) / h))
    x = np.linspace(x0, b, n + 1)
    y = np.zeros(n + 1); y[0] = y0
    for j in range(n):
        k1 = f(x[j],     y[j])
        k2 = f(x[j] + h, y[j] + h * k1)
        y[j+1] = y[j] + h / 2 * (k1 + k2)
    return x, y

def rk4(f, x0, y0, b, h):
    """RK4 --- O(h^4). Padr\~ao para a maioria dos problemas."""
    n = int(round((b - x0) / h))
    x = np.linspace(x0, b, n + 1)
    y = np.zeros(n + 1); y[0] = y0
    for j in range(n):
        k1 = f(x[j],       y[j])
        k2 = f(x[j] + h/2, y[j] + h/2 * k1)
        k3 = f(x[j] + h/2, y[j] + h/2 * k2)
        k4 = f(x[j] + h,   y[j] + h   * k3)
        y[j+1] = y[j] + h / 6 * (k1 + 2*k2 + 2*k3 + k4)
    return x, y

def rk4_sistema(F, x0, Y0, b, h):
    """RK4 vetorial: Y' = F(x, Y), Y em R^n.
    F: callable(x, array) -> array."""
    Y0 = np.asarray(Y0, dtype=float)
    n  = int(round((b - x0) / h))
    X  = np.linspace(x0, b, n + 1)
    Y  = np.zeros((n + 1, len(Y0))); Y[0] = Y0
    for j in range(n):
        K1 = np.asarray(F(X[j],       Y[j]))
        K2 = np.asarray(F(X[j] + h/2, Y[j] + h/2 * K1))
        K3 = np.asarray(F(X[j] + h/2, Y[j] + h/2 * K2))
        K4 = np.asarray(F(X[j] + h,   Y[j] + h   * K3))
        Y[j+1] = Y[j] + h / 6 * (K1 + 2*K2 + 2*K3 + K4)
    return X, Y

def erro_maximo(y_num, y_exata_vals):
    """Calcula o erro m\'aximo entre solu\c{c}\~ao num\'erica e exata."""
    return np.max(np.abs(np.asarray(y_num) - np.asarray(y_exata_vals)))