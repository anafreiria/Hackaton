"""
UNIFAL-MG - Calculo Numerico
Hackathon de EDOs - Relatorio posterior

Integrantes:
  Ana Flavia Freiria
  Raissa Nunes Peret
  Flavia Marcella Goncalves Moreira

"""

import os
import sys
import time
import matplotlib.pyplot as plt
import numpy as np

PASTA_PROJETO = os.path.dirname(os.path.abspath(__file__))

from metodos_problema_2 import (
    energia,
    erro_maximo,
    euler_explicito,
    euler_simpletico,
    rk4,
    solucao_exata,
    verlet,
)


def imprimir_cabecalho():
    print("=" * 72)
    print("UNIFAL-MG - Calculo Numerico")
    print("Hackathon de EDOs - Relatorio posterior")
    print()


def executar_metodos(h, t0=0.0, tf=50.0, y0=np.array([1.0, 0.0])):
    metodos = {
        "Euler explicito": euler_explicito,
        "RK4": rk4,
        "Euler simpletico": euler_simpletico,
        "Verlet": verlet,
    }

    resultados = {}
    for nome, metodo in metodos.items():
        t, y = metodo(y0, t0, tf, h)
        resultados[nome] = (t, y)

    return resultados


def resumir_resultados(resultados):
    linhas = []

    for nome, (t, y) in resultados.items():
        e = energia(y)
        y_exata = solucao_exata(t)
        erro = erro_maximo(y, y_exata)
        energia_inicial = e[0]
        energia_final = e[-1]
        variacao_energia = energia_final - energia_inicial
        maior_desvio_energia = np.max(np.abs(e - energia_inicial))

        linhas.append({
            "metodo": nome,
            "erro": erro,
            "energia_inicial": energia_inicial,
            "energia_final": energia_final,
            "variacao_energia": variacao_energia,
            "maior_desvio_energia": maior_desvio_energia,
            "avaliacoes": len(t) - 1,
        })

    return linhas


def imprimir_tabela(linhas, h):
    print(f"Resultados para h = {h}")
    print("-" * 112)
    print(f"{'Metodo':<20} {'Erro maximo':>14} {'E(0)':>12} {'E(tf)':>12} {'Delta E':>14} {'Maior desvio E':>18}")
    print("-" * 112)

    for linha in linhas:
        print(
            f"{linha['metodo']:<20} "
            f"{linha['erro']:>14.6e} "
            f"{linha['energia_inicial']:>12.6f} "
            f"{linha['energia_final']:>12.6f} "
            f"{linha['variacao_energia']:>14.6e} "
            f"{linha['maior_desvio_energia']:>18.6e}"
        )

    print("-" * 112)
    print()


def salvar_grafico_energia(resultados, h, pasta):
    plt.figure(figsize=(10, 6))

    for nome, (t, y) in resultados.items():
        plt.plot(t, energia(y), label=nome)

    plt.axhline(0.5, color="black", linestyle="--", linewidth=1, label="Energia exata")
    plt.title(f"Evolucao da energia - h = {h}")
    plt.xlabel("t")
    plt.ylabel("E(t)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(pasta, f"p2_energia_h_{h}.png"), dpi=150)
    plt.close()


def salvar_grafico_orbita(resultados, h, pasta):
    plt.figure(figsize=(7, 7))

    theta = np.linspace(0, 2 * np.pi, 500)
    plt.plot(np.cos(theta), -np.sin(theta), "k--", linewidth=1, label="Orbita exata")

    for nome, (_, y) in resultados.items():
        plt.plot(y[:, 0], y[:, 1], label=nome)

    plt.title(f"Retrato de fase: u x v - h = {h}")
    plt.xlabel("u")
    plt.ylabel("v")
    plt.axis("equal")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(pasta, f"p2_orbita_h_{h}.png"), dpi=150)
    plt.close()


def salvar_estudo_convergencia(hs, pasta):
    metodos = {
        "Euler explicito": euler_explicito,
        "RK4": rk4,
        "Euler simpletico": euler_simpletico,
        "Verlet": verlet,
    }

    plt.figure(figsize=(9, 6))

    for nome, metodo in metodos.items():
        erros = []
        for h in hs:
            t, y = metodo(np.array([1.0, 0.0]), 0.0, 50.0, h)
            erros.append(erro_maximo(y, solucao_exata(t)))

        plt.loglog(hs, erros, marker="o", label=nome)

    plt.title("Estudo de convergencia: erro maximo x h")
    plt.xlabel("h")
    plt.ylabel("erro maximo")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(pasta, "p2_convergencia_loglog.png"), dpi=150)
    plt.close()


def main():
    imprimir_cabecalho()

    print("SECAO 2 - Ana Flávia Freiria")
    print("Problema 2: Conservação - A orbita que encolhe")
    print("Comparacao entre Euler explicito, RK4, Euler simpletico e Verlet")
    print("=" * 72)
    print()

    pasta_resultados = os.path.join(PASTA_PROJETO, "resultados")
    os.makedirs(pasta_resultados, exist_ok=True)

    h_principal = 0.1
    resultados = executar_metodos(h_principal)
    linhas = resumir_resultados(resultados)
    imprimir_tabela(linhas, h_principal)

    salvar_grafico_energia(resultados, h_principal, pasta_resultados)
    salvar_grafico_orbita(resultados, h_principal, pasta_resultados)

    hs = [0.4, 0.2, 0.1, 0.05, 0.025]
    salvar_estudo_convergencia(hs, pasta_resultados)

    print("Graficos gerados em:")
    print(f"  {os.path.abspath(pasta_resultados)}")
    print()
    print("Arquivos principais:")
    print("  p2_energia_h_0.1.png")
    print("  p2_orbita_h_0.1.png")
    print("  p2_convergencia_loglog.png")

    print()
    print("Fim seção da Ana")
    print()

## PROBLEMA 3 - RAISSA 

def _formatar_instante(instante, tf):
    if instante is None:
        return f"> {tf:g}"
    return f"{instante:.4f}"


def executar_problema_3(mostrar_cabecalho=True):
    from metodos_problema_3 import (
        distancia_trajetorias,
        encontrar_instante_separacao,
        integrar_euler,
        integrar_rk4,
        interpolar_trajetoria,
    )

    if mostrar_cabecalho:
        imprimir_cabecalho()

    print("=" * 72)
    print("SECAO 3")
    print("Problema 3: Caos - o efeito borboleta")
    print("Sistema de Lorenz com sigma = 10, rho = 28 e beta = 8/3")
    print("=" * 72)
    print()

    pasta_resultados = os.path.join(PASTA_PROJETO, "resultados")
    os.makedirs(pasta_resultados, exist_ok=True)

    t0 = 0.0
    tf = 40.0
    h = 0.01
    limite_separacao = 1.0
    ci1 = np.array([1.0, 1.0, 1.0])
    ci2 = np.array([1.0, 1.0, 1.0001])

    print("Configuracao do experimento")
    print(f"  intervalo: [{t0:g}, {tf:g}]")
    print(f"  h principal: {h:g}")
    print(f"  limite de separacao adotado: {limite_separacao:g}")
    print()

    inicio = time.perf_counter()
    t_ci1, y_ci1, stats_ci1 = integrar_rk4(ci1, t0, tf, h)
    tempo_ci1 = time.perf_counter() - inicio

    inicio = time.perf_counter()
    t_ci2, y_ci2, stats_ci2 = integrar_rk4(ci2, t0, tf, h)
    tempo_ci2 = time.perf_counter() - inicio

    dist_ci = distancia_trajetorias(y_ci1, y_ci2)
    separacao_ci = encontrar_instante_separacao(t_ci1, dist_ci, limite_separacao)

    print("Sensibilidade as condicoes iniciais")
    print(f"  CI1 = {tuple(ci1)}")
    print(f"  CI2 = {tuple(ci2)}")
    print(f"  metodo: RK4 classico, ordem 4, h = {h:g}")
    print(f"  passos por trajetoria: {stats_ci1['passos']}")
    print(f"  avaliacoes por trajetoria: {stats_ci1['avaliacoes']}")
    print(f"  tempo CI1: {tempo_ci1:.4f} s")
    print(f"  tempo CI2: {tempo_ci2:.4f} s")
    print(f"  primeiro instante com distancia >= {limite_separacao:g}: {_formatar_instante(separacao_ci, tf)}")
    print()

    execucoes = []
    configuracoes = [
        ("RK4 h", integrar_rk4, h, "RK4 classico", 4),
        ("RK4 h/2", integrar_rk4, h / 2, "RK4 classico", 4),
        ("Euler h", integrar_euler, h, "Euler explicito", 1),
        ("Referencia RK4 h/4", integrar_rk4, h / 4, "RK4 classico", 4),
    ]

    for rotulo, metodo, passo, nome_metodo, ordem in configuracoes:
        inicio = time.perf_counter()
        t, y, stats = metodo(ci1, t0, tf, passo)
        tempo = time.perf_counter() - inicio
        stats = dict(stats)
        stats["tempo"] = tempo
        execucoes.append({
            "rotulo": rotulo,
            "metodo": nome_metodo,
            "ordem": ordem,
            "h": passo,
            "t": t,
            "y": y,
            "stats": stats,
        })

    referencia = execucoes[-1]
    comparacoes = []
    for item in execucoes[:-1]:
        y_ref_alinhado = interpolar_trajetoria(referencia["t"], referencia["y"], item["t"])
        dist = distancia_trajetorias(item["y"], y_ref_alinhado)
        horizonte = encontrar_instante_separacao(item["t"], dist, limite_separacao)
        comparacoes.append({
            "rotulo": item["rotulo"],
            "distancias": dist,
            "horizonte": horizonte,
        })

    print("Comparacao de metodos e passos")
    print("  RK4 classico: ordem 4, pois usa quatro estagios para cancelar termos ate O(h^4).")
    print("  Euler explicito: ordem 1, pois usa apenas a derivada no inicio do passo.")
    print("  Nenhum metodo usado tem ordem superior a 5.")
    print()
    print("-" * 116)
    print(f"{'Solucao':<22} {'Metodo':<16} {'Ordem':>6} {'h':>10} {'Passos':>10} {'Avaliacoes':>12} {'Tempo (s)':>12}")
    print("-" * 116)
    for item in execucoes:
        stats = item["stats"]
        print(
            f"{item['rotulo']:<22} "
            f"{item['metodo']:<16} "
            f"{item['ordem']:>6} "
            f"{item['h']:>10.5f} "
            f"{stats['passos']:>10} "
            f"{stats['avaliacoes']:>12} "
            f"{stats['tempo']:>12.4f}"
        )
    print("-" * 116)
    print()

    print("Horizontes de previsibilidade em relacao a referencia RK4 h/4")
    print("-" * 86)
    print(f"{'Comparacao':<24} {'Limite':>12} {'Horizonte':>16} {'Distancia final':>18}")
    print("-" * 86)
    for comparacao in comparacoes:
        print(
            f"{comparacao['rotulo'] + ' x RK4 h/4':<24} "
            f"{limite_separacao:>12.4f} "
            f"{_formatar_instante(comparacao['horizonte'], tf):>16} "
            f"{comparacao['distancias'][-1]:>18.6e}"
        )
    print("-" * 86)
    print()

    _salvar_graficos_problema_3(
        pasta_resultados,
        t_ci1,
        y_ci1,
        y_ci2,
        dist_ci,
        limite_separacao,
        execucoes,
        comparacoes,
    )
    
    print("Graficos gerados em:")
    print(f"  {os.path.abspath(pasta_resultados)}")
    print()
    print("Arquivos principais:")
    print("  p3_atrator_lorenz_3d.png")
    print("  p3_condicoes_iniciais_proximas.png")
    print("  p3_distancia_condicoes_iniciais.png")
    print("  p3_comparacao_metodos.png")
    print("  p3_horizontes_previsibilidade.png")


def _salvar_graficos_problema_3(
    pasta,
    t_ci,
    y_ci1,
    y_ci2,
    dist_ci,
    limite_separacao,
    execucoes,
    comparacoes,
):
    referencia = execucoes[-1]

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(referencia["y"][:, 0], referencia["y"][:, 1], referencia["y"][:, 2], linewidth=0.7)
    ax.set_title("Atrator de Lorenz - RK4 h/4")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    plt.tight_layout()
    plt.savefig(os.path.join(pasta, "p3_atrator_lorenz_3d.png"), dpi=150)
    plt.close()

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(y_ci1[:, 0], y_ci1[:, 1], y_ci1[:, 2], linewidth=0.8, label="CI1")
    ax.plot(y_ci2[:, 0], y_ci2[:, 1], y_ci2[:, 2], linewidth=0.8, label="CI2")
    ax.set_title("Condicoes iniciais proximas no sistema de Lorenz")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(pasta, "p3_condicoes_iniciais_proximas.png"), dpi=150)
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.semilogy(t_ci, np.maximum(dist_ci, 1e-16), label="distancia CI1 x CI2")
    plt.axhline(limite_separacao, color="black", linestyle="--", linewidth=1, label="limite")
    plt.title("Distancia entre trajetorias com condicoes iniciais proximas")
    plt.xlabel("t")
    plt.ylabel("distancia euclidiana")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(pasta, "p3_distancia_condicoes_iniciais.png"), dpi=150)
    plt.close()

    plt.figure(figsize=(10, 6))
    for item in execucoes:
        plt.plot(item["t"], item["y"][:, 0], linewidth=0.9, label=item["rotulo"])
    plt.title("Comparacao de metodos e passos - componente x(t)")
    plt.xlabel("t")
    plt.ylabel("x(t)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(pasta, "p3_comparacao_metodos.png"), dpi=150)
    plt.close()

    plt.figure(figsize=(10, 6))
    for item, comparacao in zip(execucoes[:-1], comparacoes):
        plt.semilogy(
            item["t"],
            np.maximum(comparacao["distancias"], 1e-16),
            linewidth=0.9,
            label=comparacao["rotulo"] + " x RK4 h/4",
        )
    plt.axhline(limite_separacao, color="black", linestyle="--", linewidth=1, label="limite")
    plt.title("Horizontes de previsibilidade por metodo")
    plt.xlabel("t")
    plt.ylabel("distancia ate a referencia")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(pasta, "p3_horizontes_previsibilidade.png"), dpi=150)
    plt.close()

## PROBLEMA 1 - RIGIDEZ

def executar_problema_1(mostrar_cabecalho=True):
    import metodos_problema_1 as p1

    if mostrar_cabecalho:
        imprimir_cabecalho()

    print("=" * 72)
    print("SECAO 1")
    print("Problema 1: Rigidez - dois processos em escalas de tempo distintas")
    print("Comparacao entre metodos explicitos (Euler, RK4) e implicitos")
    print("(Euler implicito, Crank-Nicolson, theta-metodo)")
    print("=" * 72)
    print()

    pasta_resultados = os.path.join(PASTA_PROJETO, "resultados")
    os.makedirs(pasta_resultados, exist_ok=True)

    t0, tf = 0.0, 2.0
    y0 = p1.Y0

    autovalores = p1.autovalores_sistema()
    print(f"Autovalores de A: {autovalores}")
    print(f"Razao de rigidez |lambda_max|/|lambda_min|: {p1.razao_rigidez():.2f}")
    print()

    hs = [0.05, 0.02, 0.01, 0.005]
    metodos = {
        "Euler explicito": p1.euler_explicito,
        "RK4": p1.rk4,
        "Euler implicito": p1.euler_implicito,
        "Crank-Nicolson": p1.crank_nicolson,
        "Theta=0.6": lambda y0, t0, tf, h: p1.theta_metodo(y0, t0, tf, h, 0.6),
    }

    print("Erro maximo por metodo e h:")
    print("-" * 90)
    print(f"{'Metodo':<20}" + "".join(f"{h:>16}" for h in hs))
    print("-" * 90)
    for nome, metodo in metodos.items():
        linha = f"{nome:<20}"
        for h in hs:
            t, y = metodo(y0, t0, tf, h)
            if p1.diverge(y):
                linha += f"{'diverge':>16}"
            else:
                linha += f"{p1.erro_maximo(t, y):>16.4e}"
        print(linha)
    print("-" * 90)
    print()

    # --- Figura 1: y1(t) para diferentes h ---
    fig, axes = plt.subplots(len(hs), 1, figsize=(10, 3.2 * len(hs)))
    for idx, h in enumerate(hs):
        ax = axes[idx]
        t_ref = np.linspace(t0, tf, 400)
        y_ref = p1.solucao_exata(t_ref, y0)
        ax.plot(t_ref, y_ref[:, 0], "k-", lw=2, label="Exata", zorder=10)
        cores_estilos = [
            ("Euler expl.", p1.euler_explicito, "tab:red", "--"),
            ("RK4", p1.rk4, "tab:orange", ":"),
            ("Euler impl.", p1.euler_implicito, "tab:blue", "-."),
            ("Crank-Nicolson", p1.crank_nicolson, "tab:green", "--"),
            ("Theta=0.6", lambda y0, t0, tf, h: p1.theta_metodo(y0, t0, tf, h, 0.6), "tab:purple", ":"),
        ]
        for nome, metodo, cor, ls in cores_estilos:
            t, y = metodo(y0, t0, tf, h)
            y1 = y[:, 0]
            if p1.diverge(y):
                ax.plot(t, np.clip(y1, -50, 50), ls, color=cor, lw=1.2, label=f"{nome} (diverge)")
            else:
                ax.plot(t, y1, ls, color=cor, lw=1.2, label=nome)
        ax.set_ylim(-5, 5)
        ax.set_title(f"h = {h}")
        ax.set_ylabel("y1(t)")
        ax.legend(fontsize=8, ncol=2)
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("t")
    plt.tight_layout()
    plt.savefig(os.path.join(pasta_resultados, "p1_estabilidade_h.png"), dpi=150)
    plt.close()

    # --- Figura 2: convergencia log-log (metodos implicitos) ---
    hs_conv = [0.05, 0.02, 0.01, 0.005, 0.002, 0.001, 0.0005, 0.0002, 0.0001]
    fig, ax = plt.subplots(figsize=(8, 6))
    metodos_conv = [
        ("Euler implicito (ord.1)", p1.euler_implicito, "tab:blue"),
        ("Crank-Nicolson (ord.2)", p1.crank_nicolson, "tab:green"),
        ("Theta=0.6 (ord.1)", lambda y0, t0, tf, h: p1.theta_metodo(y0, t0, tf, h, 0.6), "tab:purple"),
    ]
    for nome, metodo, cor in metodos_conv:
        erros = []
        for h in hs_conv:
            t, y = metodo(y0, t0, tf, h)
            erros.append(p1.erro_maximo(t, y))
        ax.loglog(hs_conv, erros, "o-", color=cor, label=nome)
        p_emp = np.polyfit(np.log(hs_conv[-3:]), np.log(np.array(erros[-3:])), 1)[0]
        ax.text(hs_conv[-1] * 1.3, erros[-1], f"p~{p_emp:.2f}", color=cor, fontsize=9)
    h_ref = np.array([hs_conv[-1], hs_conv[0]])
    ax.loglog(h_ref, 0.5 * h_ref**1, "k:", lw=1, label="O(h)")
    ax.loglog(h_ref, 5 * h_ref**2, "k--", lw=1, label="O(h^2)")
    ax.set_xlabel("h")
    ax.set_ylabel("erro maximo")
    ax.set_title("P1 - Convergencia dos metodos implicitos (log-log)")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(pasta_resultados, "p1_convergencia_loglog.png"), dpi=150)
    plt.close()

    # --- Figura 3: regiao de estabilidade do Euler explicito ---
    fig, ax = plt.subplots(figsize=(7, 5))
    theta_c = np.linspace(0, 2 * np.pi, 400)
    ax.fill(-1 + np.cos(theta_c), np.sin(theta_c), alpha=0.15, color="tab:blue",
            label="Regiao estavel Euler exp.")
    ax.plot(-1 + np.cos(theta_c), np.sin(theta_c), "tab:blue", lw=1.5)
    cores_h = {0.05: "tab:red", 0.02: "tab:orange", 0.01: "gold", 0.005: "tab:green"}
    for h in hs:
        for lam in autovalores:
            z = h * lam
            ax.plot(z.real, z.imag, "o", color=cores_h[h], ms=9,
                    label=f"h={h}, h*lambda={z.real:.2f}")
    ax.axhline(0, color="k", lw=0.7)
    ax.axvline(0, color="k", lw=0.7)
    ax.set_xlim(-4.5, 1)
    ax.set_ylim(-2, 2)
    ax.set_xlabel("Re(h*lambda)")
    ax.set_ylabel("Im(h*lambda)")
    ax.set_title("P1 - Autovalores x h vs. regiao de estabilidade (Euler expl.)")
    ax.legend(fontsize=7, ncol=2, loc="upper left")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(pasta_resultados, "p1_estabilidade_regiao.png"), dpi=150)
    plt.close()

    print("Graficos gerados em:")
    print(f"  {os.path.abspath(pasta_resultados)}")
    print()
    print("Arquivos principais:")
    print("  p1_estabilidade_h.png")
    print("  p1_convergencia_loglog.png")
    print("  p1_estabilidade_regiao.png")
    print()


## PROBLEMA 5 - FALTA DE SUAVIDADE

def executar_problema_5(mostrar_cabecalho=True):
    import metodos_problema_5 as p5

    if mostrar_cabecalho:
        imprimir_cabecalho()

    print("=" * 72)
    print("SECAO 5")
    print("Problema 5: Falta de suavidade - o sinal com salto")
    print("Comparacao entre RK2 (Heun) e RK4, casos suave e descontinuo")
    print("=" * 72)
    print()

    pasta_resultados = os.path.join(PASTA_PROJETO, "resultados")
    os.makedirs(pasta_resultados, exist_ok=True)

    hs_conv = [0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001, 0.0005]

    def calc_erros(metodo, f, sol_exata):
        erros = []
        for h in hs_conv:
            t, y = metodo(f, p5.Y0, p5.T0, p5.TF, h)
            erros.append(p5.erro_maximo(y, sol_exata(t)))
        return np.array(erros)

    series = [
        ("RK2 suave", p5.rk2_heun, p5.f_suave, p5.solucao_exata_suave),
        ("RK4 suave", p5.rk4, p5.f_suave, p5.solucao_exata_suave),
        ("RK2 descontinuo", p5.rk2_heun, p5.f_descontinuo, p5.solucao_exata_descontinua),
        ("RK4 descontinuo", p5.rk4, p5.f_descontinuo, p5.solucao_exata_descontinua),
    ]

    print("Ordem empirica de convergencia (ultimos 3 valores de h):")
    print("-" * 60)
    resultados_conv = {}
    for nome, metodo, f, sol in series:
        erros = calc_erros(metodo, f, sol)
        p_emp = np.polyfit(np.log(hs_conv[-3:]), np.log(erros[-3:]), 1)[0]
        resultados_conv[nome] = erros
        print(f"{nome:<20} ordem empirica ~ {p_emp:.2f}")

    erros_reinicio = []
    for h in hs_conv:
        t, y = p5.rk4_com_reinicio(p5.Y0, p5.T0, p5.TF, h)
        erros_reinicio.append(p5.erro_maximo(y, p5.solucao_exata_descontinua(t)))
    erros_reinicio = np.array(erros_reinicio)
    p_emp_r = np.polyfit(np.log(hs_conv[1:4]), np.log(erros_reinicio[1:4]), 1)[0]
    print(f"{'RK4 c/ reinicio':<20} ordem empirica ~ {p_emp_r:.2f}")
    print("-" * 60)
    print()

    # --- Figura 1: solucoes suave x descontinua ---
    h_plot = 0.02
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    t_fino = np.linspace(p5.T0, p5.TF, 2000)

    axes[0].plot(t_fino, p5.sinal_suave(t_fino), "gray", lw=1, ls=":", label="s(t) suave")
    axes[0].plot(t_fino, p5.solucao_exata_suave(t_fino), "k-", lw=2, label="y exata")
    for nome, metodo, cor, ls in [("RK4", p5.rk4, "tab:orange", "--"), ("RK2/Heun", p5.rk2_heun, "tab:blue", "-.")]:
        t, y = metodo(p5.f_suave, p5.Y0, p5.T0, p5.TF, h_plot)
        axes[0].plot(t, y, ls, color=cor, lw=1.3, label=f"{nome} (h={h_plot})")
    axes[0].set_title("Caso suave: s(t) = sin(2*pi*t)")
    axes[0].set_xlabel("t"); axes[0].set_ylabel("y(t)")
    axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)

    axes[1].plot(t_fino, p5.sinal_quadrado(t_fino), "gray", lw=1, ls=":", label="s(t) onda quadrada")
    axes[1].plot(t_fino, p5.solucao_exata_descontinua(t_fino), "k-", lw=2, label="y referencia")
    for nome, metodo, cor, ls in [("RK4", p5.rk4, "tab:orange", "--"), ("RK2/Heun", p5.rk2_heun, "tab:blue", "-.")]:
        t, y = metodo(p5.f_descontinuo, p5.Y0, p5.T0, p5.TF, h_plot)
        axes[1].plot(t, y, ls, color=cor, lw=1.3, label=f"{nome} (h={h_plot})")
    axes[1].set_title("Caso descontinuo: s(t) = sign(sin(2*pi*t))")
    axes[1].set_xlabel("t"); axes[1].set_ylabel("y(t)")
    axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(pasta_resultados, "p5_solucoes.png"), dpi=150)
    plt.close()

    # --- Figura 2: convergencia log-log ---
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    cores_series = {"RK2 suave": "tab:blue", "RK4 suave": "tab:orange",
                    "RK2 descontinuo": "tab:blue", "RK4 descontinuo": "tab:orange"}
    estilos_series = {"RK2 suave": "o-", "RK4 suave": "o-",
                       "RK2 descontinuo": "s--", "RK4 descontinuo": "s--"}
    for nome, erros in resultados_conv.items():
        ax.loglog(hs_conv, erros, estilos_series[nome], color=cores_series[nome], label=nome)
    ax.loglog(hs_conv, erros_reinicio, "^-", color="tab:green", label="RK4 c/ reinicio (descont.)")
    h_ref = np.array([hs_conv[-1], hs_conv[0]])
    ax.loglog(h_ref, 0.05 * h_ref**1, "k:", lw=1, label="O(h)")
    ax.loglog(h_ref, 1 * h_ref**2, "k--", lw=1, label="O(h^2)")
    ax.loglog(h_ref, 1e-2 * h_ref**4, "k-.", lw=1, label="O(h^4)")
    ax.set_xlabel("h")
    ax.set_ylabel("erro maximo")
    ax.set_title("P5 - Convergencia: forcamento suave x descontinuo")
    ax.legend(fontsize=7.5, ncol=2)
    ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(pasta_resultados, "p5_convergencia_loglog.png"), dpi=150)
    plt.close()

    print("Graficos gerados em:")
    print(f"  {os.path.abspath(pasta_resultados)}")
    print()
    print("Arquivos principais:")
    print("  p5_solucoes.png")
    print("  p5_convergencia_loglog.png")
    print()


if __name__ == "__main__":
    args = {a.lower() for a in sys.argv[1:]}

    if args & {"p1", "problema1", "problema-1"}:
        executar_problema_1()
    elif args & {"p2", "problema2", "problema-2"}:
        main()
    elif args & {"p3", "problema3", "problema-3"}:
        executar_problema_3()
    elif args & {"p5", "problema5", "problema-5"}:
        executar_problema_5()
    else:
        executar_problema_1()
        main()
        executar_problema_3(mostrar_cabecalho=False)
        executar_problema_5(mostrar_cabecalho=False)