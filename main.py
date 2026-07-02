"""
UNIFAL-MG - Calculo Numerico
Hackathon de EDOs - Relatorio posterior

Integrantes:
  Ana Flavia Freiria
  Raissa Nunes Peret
  Flavia Marcella Goncalves

"""

import os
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

if __name__ == "__main__":
    main()
