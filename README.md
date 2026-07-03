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
├── metodos_problema_2.py
├── RESPOSTAS_PROBLEMA2.txt
└── resultados/
    ├── p2_energia_h_0.1.png
    ├── p2_orbita_h_0.1.png
    └── p2_convergencia_loglog.png
```

Descricao dos arquivos principais:

- `Hackaton.pdf`: enunciado original do trabalho.
- `codigos_base.py`: codigos base usados como referencia inicial.
- `main.py`: arquivo principal para executar a secao da Ana.
- `metodos_problema_2.py`: implementacao dos metodos numericos usados no Problema 2.
- `metodos_problema_3.py`: implementacao do sistema de Lorenz e dos metodos usados no Problema 3.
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
- `matplotlib`

Para instalar:

```bash
pip install numpy matplotlib
```

ou:

```bash
pip3 install numpy matplotlib
```

### 5. Executar a main

```bash
python3 main.py
```

Para executar apenas um problema:

```bash
python3 main.py p2
python3 main.py p3
```

Ao executar, o programa:

1. imprime o cabecalho do trabalho;
2. executa os metodos numericos dos problemas selecionados;
3. mostra uma tabela comparativa no terminal;
4. cria automaticamente a pasta `resultados/`, caso ela ainda nao exista;
5. salva os graficos usados no relatorio.
