# Hackathon de EDOs - Calculo Numerico

Relatorio posterior do Hackathon de Resolucao Numerica de Equacoes Diferenciais Ordinarias.

Tema geral:

> Quando uma ordem maior atrapalha: limites dos metodos classicos.

Este repositorio contém os codigos, resultados numéricos e os gráficos gerados.

## Integrantes

- Ana Flavia Freiria
- Raissa Nunes Peret
- Flavia Marcella Goncalves

## Estrutura Do Projeto

```text
.
├── Hackaton.pdf
├── codigos_base.py
├── main.py
├── main.tex
├── metodos_problema_1.py
├── metodos_problema_2.py
├── metodos_problema_3.py
├── metodos_problema_5.py
└── resultados/
    ├── p1_estabilidade_h.png
    ├── p1_convergencia_loglog.png
    ├── p1_estabilidade_regiao.png
    ├── p2_energia_h_0.1.png
    ├── p2_orbita_h_0.1.png
    ├── p2_convergencia_loglog.png
    ├── p3_atrator_lorenz_3d.png
    ├── p3_condicoes_iniciais_proximas.png
    ├── p3_distancia_condicoes_iniciais.png
    ├── p3_comparacao_metodos.png
    ├── p3_horizontes_previsibilidade.png
    ├── p5_solucoes.png
    └── p5_convergencia_loglog.png
```

Descricao dos arquivos principais:

- `Hackaton.pdf`: enunciado original do trabalho.
- `codigos_base.py`: codigos base usados como referencia inicial.
- `main.py`: arquivo principal, executa os problemas escolhidos.
- `main.tex`: relatorio posterior completo (Problemas 1, 2, 3 e 5).
- `metodos_problema_1.py`: sistema rigido, metodos explicitos/implicitos e theta-metodo do Problema 1.
- `metodos_problema_2.py`: implementacao dos metodos numericos usados no Problema 2.
- `metodos_problema_3.py`: implementacao do sistema de Lorenz e dos metodos usados no Problema 3.
- `metodos_problema_5.py`: sinal com salto (onda quadrada), solucoes de referencia e metodos do Problema 5.
- `resultados/`: pasta gerada automaticamente com os graficos.

## Como Baixar E Executar

### 1. Abrir o terminal em Downloads

```bash
cd ~/Downloads
```

### 2. Clonar o repositorio

```bash
git clone https://github.com/anafreiria/Hackaton.git
```

### 3. Entrar na pasta do projeto

```bash
cd Hackaton
```

### 4. Instalar dependencias, se necessario

O codigo usa:

- `numpy`
- `scipy`
- `matplotlib`

Para instalar:

```bash
pip install numpy scipy matplotlib
```

ou:

```bash
pip3 install numpy scipy matplotlib
```

### 5. Executar a main

```bash
python3 main.py
```

Para executar apenas um problema:

```bash
python3 main.py p1
python3 main.py p2
python3 main.py p3
python3 main.py p5
```

Ao executar, o programa:

1. imprime o cabecalho do trabalho;
2. executa os metodos numericos dos problemas selecionados;
3. mostra uma tabela comparativa no terminal;
4. cria automaticamente a pasta `resultados/`, caso ela ainda nao exista;
5. salva os graficos usados no relatorio.