import numpy as np

# ---------------------------------------------------------------------------
# Definicao do problema P5 - "o sinal com salto"
#
#   y' = -y + s(t),   y(0) = 0,   t in [0, 2]
#
# Caso descontinuo: s(t) = sign(sin(2 pi t))  (onda quadrada, +-1)
# Caso suave (controle):  s(t) = sin(2 pi t)  (tem solucao analitica fechada)
# ---------------------------------------------------------------------------

Y0 = 0.0
T0, TF = 0.0, 2.0
FREQ = 2 * np.pi

# Instantes de chaveamento da onda quadrada dentro de [0, 2]
PONTOS_TROCA = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
SINAIS_TROCA = np.array([1.0, -1.0, 1.0, -1.0])  # valor de s(t) em cada trecho


def sinal_quadrado(t):
    """s(t) = sign(sin(2 pi t)) in {-1, +1} (onda quadrada / PWM).

    Nos instantes exatos de troca (t = k/2, onde sin(2*pi*t)=0), o valor de
    sign(...) e formalmente 0, o que e inconsistente com a definicao de uma
    onda quadrada (que so assume +-1). Como a malha de integracao usada nos
    experimentos de convergencia (h = 0.1, 0.05, ..., 0.0005) cai sempre
    exatamente sobre esses instantes (0.5, 1.0, 1.5 sao todos multiplos
    inteiros de cada h testado), e necessario fixar uma convencao explicita
    para nao introduzir um vies silencioso nessas avaliacoes. Adota-se a
    convencao "continua pela direita": em t = k/2 usa-se o valor do trecho
    que comeca em t (mesma convencao usada em solucao_exata_descontinua,
    que usa searchsorted(..., side='right')).
    """
    t = np.asarray(t, dtype=float)
    escalar = (t.ndim == 0)
    t = np.atleast_1d(t)
    s = np.sign(np.sin(FREQ * t))
    zero = (s == 0)
    if np.any(zero):
        eps = 1e-9
        s = np.where(zero, np.sign(np.sin(FREQ * (t + eps))), s)
    return float(s[0]) if escalar else s


def sinal_suave(t):
    """s(t) = sin(2 pi t) (forcamento suave, caso de controle)."""
    return np.sin(FREQ * t)


def f_descontinuo(t, y):
    """Lado direito da EDO com forcamento descontinuo (onda quadrada)."""
    return -y + sinal_quadrado(t)


def f_suave(t, y):
    """Lado direito da EDO com forcamento suave sin(2 pi t)."""
    return -y + sinal_suave(t)


def solucao_exata_suave(t):
    """Solucao analitica fechada para y' = -y + sin(2 pi t), y(0)=0.

    Obtida via fator integrante:
        y(t) = [sin(2 pi t) - 2 pi cos(2 pi t) + 2 pi e^{-t}] / (1 + 4 pi^2)
    """
    b = FREQ
    return (np.sin(b * t) - b * np.cos(b * t) + b * np.exp(-t)) / (1 + b**2)


def _y_nos_pontos_de_troca():
    """Resolve exatamente y' = -y + c (c constante) em cada subintervalo
    onde s(t) e constante, casando a continuidade de y nos instantes de
    troca. Serve como solucao de referencia (essencialmente exata) para o
    caso descontinuo, pois em cada trecho a EDO e linear com c constante:
        y(t) = c + (y(t_i) - c) * exp(-(t - t_i)).
    """
    y_bp = np.zeros(len(PONTOS_TROCA))
    y_bp[0] = Y0
    for i in range(len(SINAIS_TROCA)):
        c = SINAIS_TROCA[i]
        dt = PONTOS_TROCA[i + 1] - PONTOS_TROCA[i]
        y_bp[i + 1] = c + (y_bp[i] - c) * np.exp(-dt)
    return y_bp


_Y_BP = _y_nos_pontos_de_troca()


def solucao_exata_descontinua(t):
    """Solucao de referencia (semi-analitica, essencialmente exata) do
    caso descontinuo, obtida resolvendo cada trecho linear por partes e
    casando as condicoes de continuidade nos instantes de troca (t=0.5,
    1.0, 1.5). Aceita escalar ou array."""
    escalar = np.isscalar(t)
    t_arr = np.atleast_1d(np.asarray(t, dtype=float))
    y = np.zeros_like(t_arr)
    for j, tj in enumerate(t_arr):
        tj_clip = min(max(tj, PONTOS_TROCA[0]), PONTOS_TROCA[-1])
        i = np.searchsorted(PONTOS_TROCA, tj_clip, side="right") - 1
        i = min(max(i, 0), len(SINAIS_TROCA) - 1)
        c = SINAIS_TROCA[i]
        y[j] = c + (_Y_BP[i] - c) * np.exp(-(tj_clip - PONTOS_TROCA[i]))
    return float(y[0]) if escalar else y


def _grade(t0, tf, h):
    n = int(round((tf - t0) / h))
    return np.linspace(t0, tf, n + 1)


# ---------------------------------------------------------------------------
# Metodos numericos (aplicados com passo h fixo, ignorando os instantes
# de troca -- e exatamente essa "ignorancia" que expoe a perda de ordem)
# ---------------------------------------------------------------------------
def rk2_heun(f, y0, t0, tf, h):
    """Runge-Kutta de 2a ordem (Heun / Euler melhorado)."""
    t = _grade(t0, tf, h)
    y = np.zeros(len(t))
    y[0] = y0
    for k in range(len(t) - 1):
        k1 = f(t[k], y[k])
        k2 = f(t[k] + h, y[k] + h * k1)
        y[k + 1] = y[k] + h / 2 * (k1 + k2)
    return t, y


def rk4(f, y0, t0, tf, h):
    """Runge-Kutta classico de 4a ordem."""
    t = _grade(t0, tf, h)
    y = np.zeros(len(t))
    y[0] = y0
    for k in range(len(t) - 1):
        tk, yk = t[k], y[k]
        k1 = f(tk, yk)
        k2 = f(tk + h / 2, yk + h / 2 * k1)
        k3 = f(tk + h / 2, yk + h / 2 * k2)
        k4 = f(tk + h, yk + h * k3)
        y[k + 1] = yk + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return t, y


def rk4_com_reinicio(y0, t0, tf, h):
    """RK4 com deteccao de evento e reinicio nos instantes de troca
    (mitigacao sugerida no enunciado). Cada trecho suave [t_i, t_{i+1}]
    e integrado separadamente com RK4 e passo <= h, terminando exatamente
    no instante de troca; a integracao e reiniciada a partir dai. Como
    cada trecho passa a ser suave (s(t) constante), o RK4 recupera a
    ordem 4 dentro de cada trecho."""
    t_total, y_total = [], []
    y_atual = y0
    for i in range(len(SINAIS_TROCA)):
        ti, tf_i = PONTOS_TROCA[i], PONTOS_TROCA[i + 1]
        c = SINAIS_TROCA[i]
        n_sub = max(1, int(np.ceil((tf_i - ti) / h)))
        h_sub = (tf_i - ti) / n_sub
        f_trecho = lambda t, y, c=c: -y + c
        t_sub, y_sub = rk4(f_trecho, y_atual, ti, tf_i, h_sub)
        if i == 0:
            t_total.append(t_sub)
            y_total.append(y_sub)
        else:
            t_total.append(t_sub[1:])
            y_total.append(y_sub[1:])
        y_atual = y_sub[-1]
    return np.concatenate(t_total), np.concatenate(y_total)


def erro_maximo(y_num, y_exata):
    return np.max(np.abs(y_num - y_exata))