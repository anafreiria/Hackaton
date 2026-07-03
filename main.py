"""
UNIFAL-MG - Calculo Numerico
Hackathon de EDOs - Relatorio posterior

Integrantes:
  Ana Flavia Freiria
  Raissa Nunes Peret
  Flavia Marcella Goncalves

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

    print("SECAO 1 - Ana Flávia Freiria")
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

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1].lower() in {"p2", "problema2", "problema-2"}:
        main()
    elif len(sys.argv) > 1 and sys.argv[1].lower() in {"p3", "problema3", "problema-3"}:
        executar_problema_3()
    else:
        main()
        executar_problema_3(mostrar_cabecalho=False)
