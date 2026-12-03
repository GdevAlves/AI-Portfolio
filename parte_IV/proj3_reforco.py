#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PROJETO 3 - APRENDIZADO POR REFORCO
===================================
Otimizacao inteligente de semaforos em um cruzamento de quatro vias com
Q-Learning tabular, comparado com semaforo de tempo fixo e com uma
heuristica simples. Todo o ambiente e simulado em Python (numpy), sem
dados reais de transito.

MOTIVACAO
  Semaforos convencionais alternam as fases em intervalos fixos,
  ignorando o estado atual das filas. Um agente que APRENDE a trocar o
  sinal verde de acordo com o transito pode reduzir o tempo de espera e
  o tamanho das filas. O problema e modelado como um Processo de
  Decisao de Markov (MDP) e resolvido com Q-Learning tabular.

MODELAGEM DO AMBIENTE
  - Cruzamento de 4 vias com 2 fases: fase NS (Norte-Sul verdes) e fase
    EW (Leste-Oeste verdes). As vias de uma mesma fase operam juntas.
  - Passos de 1 segundo. Em cada passo: chegam veiculos (Poisson), o
    agente observa o estado, decide manter/trocar a fase, os veiculos
    da fase verde avancam (1 veiculo por via por segundo) e a recompensa
    e calculada.
  - Restricao de seguranca: a troca so e permitida apos um tempo minimo
    de verde (min_verde segundos).

MDP
  - Estados (discretizados, para viabilizar a tabela Q):
      (fila_NS, fila_EW, fase_atual, duracao_da_fase)
    Filas em 4 faixas (0-2, 3-5, 6-10, >10) e duracao em 4 faixas
    (0-5, 6-10, 11-20, >20)  ->  4 x 4 x 2 x 4 = 128 estados.
  - Acoes: 0 = manter a fase, 1 = trocar a fase.
  - Recompensa por passo:
      R_t = -(fila_NS + fila_EW) - lambda_troca * 1(trocou)
    A penalidade lambda_troca desestimula alternancias excessivas.

ALGORITMO
  Q-Learning tabular com estrategia epsilon-greedy:
      Q(s,a) <- Q(s,a) + alfa [r + gama * max_a' Q(s',a') - Q(s,a)]
  Parametros: alfa=0.1, gama=0.95, epsilon de 1.0 a 0.01 com decaimento
  multiplicativo por episodio (0.995), 5000 episodios.

CENARIOS
  A - fluxo equilibrado (Norte-Sul = Leste-Oeste);
  B - fluxo assimetrico (Norte-Sul mais carregado);
  C - horario de pico (fluxo dobra na segunda metade da simulacao).

AVALIACAO (cuidados experimentais)
  O agente NAO e julgado pela recompensa de treinamento: as tres
  estrategias (fixo, heuristico, Q-Learning) sao avaliadas em episodios
  INDEPENDENTES, com sementes controladas e sem exploracao aleatoria,
  sob os MESMOS fluxos de veiculos. Sao medidas a espera media por
  veiculo (Lei de Little), a fila media, os veiculos atendidos, a
  espera acumulada e o numero de trocas - incluindo o desequilibrio
  entre as duas direcoes, para detectar favorecimento de uma via.

EXECUCAO
  python proj3_reforco.py
  Opcoes: --episodios, --passos, --alfa, --gama, --lambda-troca,
          --min-verde, --seed (veja parse_args).

DEPENDENCIAS
  numpy (ambiente e algoritmo), matplotlib (graficos).
"""

from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ===========================================================================
# 1. CONFIGURACAO DO EXPERIMENTO
# ===========================================================================

BASE = os.path.dirname(os.path.abspath(__file__))
DIR_FIGURAS = os.path.join(BASE, "figures")
DIR_RESULTADOS = os.path.join(BASE, "results")

os.makedirs(DIR_FIGURAS, exist_ok=True)
os.makedirs(DIR_RESULTADOS, exist_ok=True)

# Faixas de discretizacao das filas (0-2, 3-5, 6-10, >10) e da duracao
# da fase (0-5, 6-10, 11-20, >20).
FAIXAS_FILA = [0, 3, 6, 11]
FAIXAS_DURACAO = [0, 6, 11, 21]

N_FILAS = len(FAIXAS_FILA)
N_DURACOES = len(FAIXAS_DURACAO)
N_FASES = 2
N_ACOES = 2
N_ESTADOS = N_FILAS * N_FILAS * N_FASES * N_DURACOES   # 128 estados

# Configuracao dos cenarios: taxas Poisson de chegada (veiculos/segundo)
# por via. No cenario C a taxa sobe na segunda metade do episodio.
CENARIOS = {
    "A_equilibrado": {
        "lambdas": {"NS": 0.25, "EW": 0.25},
        "lambda_pico": None,
        "descricao": "fluxo equilibrado",
    },
    "B_assimetrico": {
        "lambdas": {"NS": 0.40, "EW": 0.10},
        "lambda_pico": None,
        "descricao": "Norte-Sul mais carregado",
    },
    "C_horario_pico": {
        "lambdas": {"NS": 0.20, "EW": 0.20},
        "lambda_pico": {"NS": 0.45, "EW": 0.45},
        "descricao": "pico na segunda metade",
    },
}

# ---------------------------------------------------------------------------
# 2. AMBIENTE DO CRUZAMENTO
# ---------------------------------------------------------------------------


def bucket(valor: int, limites: list[int]) -> int:
    """Converte um valor inteiro para a faixa (bucket) correspondente."""
    for i, limite in enumerate(limites):
        if valor < limite:
            return i
    return len(limites) - 1


def indice_estado(estado: tuple[int, int, int, int]) -> int:
    """Achata a tupla de estado (fila_NS, fila_EW, fase, duracao) em um
    unico indice inteiro para indexar a tabela Q."""
    fila_ns, fila_ew, fase, duracao = estado
    return (((fila_ns * N_FILAS + fila_ew) * N_FASES + fase)
            * N_DURACOES + duracao)


class AmbienteCruzamento:
    """Cruzamento de 4 vias com 2 fases, em passos de 1 segundo.

    Fase 0 = Norte-Sul verde; Fase 1 = Leste-Oeste verde. Cada fase
    atende duas vias simultaneamente, com taxa de servico de 1 veiculo
    por via por passo. As chegadas sao Poisson, independentes por via.
    """

    def __init__(self, lambdas: dict[str, float], lambda_pico=None,
                 min_verde: int = 5, lambda_troca: float = 2.0,
                 rng: np.random.Generator | None = None) -> None:
        self.lambdas = lambdas          # {"NS": taxa, "EW": taxa}
        self.lambda_pico = lambda_pico  # opcional, usado na 2a metade
        self.min_verde = min_verde      # troca so apos este tempo de verde
        self.lambda_troca = lambda_troca  # penalidade por trocar de fase
        self.rng = rng or np.random.default_rng()

        self.fila_NS = 0
        self.fila_EW = 0
        self.fase = 0            # 0 = NS verde, 1 = EW verde
        self.duracao_fase = 0    # segundos desde a ultima troca
        self.t = 0               # passo atual
        self.passos_totais = 0
        self.trocas = 0
        self.atendidos = 0
        self.espera_acumulada = 0.0

    def _taxas_atuais(self) -> dict[str, float]:
        """Taxas de chegada no instante atual (pico, se houver)."""
        if self.lambda_pico is not None and self.t >= self.passos_totais // 2:
            return self.lambda_pico
        return self.lambdas

    def _chegadas(self) -> None:
        """Sorteia e acumula as chegadas Poisson do passo (2 vias por fase)."""
        taxas = self._taxas_atuais()
        self.fila_NS += int(self.rng.poisson(taxas["NS"]))  # via Norte
        self.fila_NS += int(self.rng.poisson(taxas["NS"]))  # via Sul
        self.fila_EW += int(self.rng.poisson(taxas["EW"]))  # via Leste
        self.fila_EW += int(self.rng.poisson(taxas["EW"]))  # via Oeste

    def _atender(self) -> None:
        """Os veiculos da fase verde avancam: 1 por via por passo."""
        if self.fase == 0:
            servidos = min(self.fila_NS, 2)   # 2 vias x 1 veiculo
        else:
            servidos = min(self.fila_EW, 2)
        self.atendidos += servidos
        if self.fase == 0:
            self.fila_NS -= servidos
        else:
            self.fila_EW -= servidos

    def _estado(self) -> tuple[int, int, int, int]:
        """Estado discretizado (fila_NS, fila_EW, fase, duracao)."""
        return (bucket(self.fila_NS, FAIXAS_FILA),
                bucket(self.fila_EW, FAIXAS_FILA),
                self.fase,
                bucket(self.duracao_fase, FAIXAS_DURACAO))

    def passo(self, acao: int) -> tuple[tuple, float]:
        """Executa um passo de 1 segundo e devolve (estado, recompensa).

        Acao 0 = manter a fase; acao 1 = trocar (se o tempo minimo de
        verde ja foi cumprido; caso contrario, a acao e ignorada e o
        ambiente trata como "manter", de forma consistente).
        """
        self.t += 1
        self._chegadas()

        trocou = False
        if acao == 1 and self.duracao_fase >= self.min_verde:
            self.fase = 1 - self.fase
            self.duracao_fase = 0
            self.trocas += 1
            trocou = True

        self._atender()

        # Recompensa: minimizar filas, com custo por troca de fase.
        recompensa = -(self.fila_NS + self.fila_EW)
        if trocou:
            recompensa -= self.lambda_troca

        self.espera_acumulada += float(self.fila_NS + self.fila_EW)
        self.duracao_fase += 1
        return self._estado(), float(recompensa)

    def reiniciar(self, passos_totais: int) -> None:
        """Prepara o ambiente para um novo episodio."""
        self.fila_NS = self.fila_EW = 0
        self.fase = 0
        self.duracao_fase = 0
        self.t = 0
        self.passos_totais = passos_totais
        self.trocas = 0
        self.atendidos = 0
        self.espera_acumulada = 0.0


# ---------------------------------------------------------------------------
# 3. ESTRATEGIAS DE CONTROLE
# ---------------------------------------------------------------------------


# Todas as estrategias compartilham a assinatura
# (ambiente, estado, tabela_q) para poderem ser chamadas de forma
# uniforme na avaliacao comparativa.

VERDE_FIXO = 30   # segundos de verde do semaforo de tempo fixo


def estrategia_fixa(ambiente: AmbienteCruzamento, estado,
                    tabela_q=None) -> int:
    """Semaforo de tempo fixo: alterna a fase a cada VERDE_FIXO segundos,
    ignorando o estado do transito."""
    del estado, tabela_q
    return 1 if ambiente.duracao_fase >= VERDE_FIXO else 0


def estrategia_heuristica(ambiente: AmbienteCruzamento, estado,
                          tabela_q=None) -> int:
    """Heuristica: troca de fase quando a fila da fase verde esvazia e
    a outra fase tem veiculos aguardando (respeitando o verde minimo)."""
    del estado, tabela_q
    if ambiente.duracao_fase < ambiente.min_verde:
        return 0
    if ambiente.fase == 0:
        return 1 if (ambiente.fila_NS == 0 and ambiente.fila_EW > 0) else 0
    return 1 if (ambiente.fila_EW == 0 and ambiente.fila_NS > 0) else 0


def estrategia_qlearning(ambiente: AmbienteCruzamento, estado,
                         tabela_q) -> int:
    """Politica gulosa sobre a tabela Q aprendida (sem exploracao)."""
    del ambiente
    return int(np.argmax(tabela_q[indice_estado(estado)]))


def treinar_qlearning(cenario: dict, episodios: int, passos_episodio: int,
                      alfa: float, gama: float, eps_inicial: float,
                      eps_min: float, eps_decay: float,
                      min_verde: int, lambda_troca: float,
                      seed: int) -> tuple[np.ndarray, list[float]]:
    """Treina a tabela Q de um cenario e devolve (Q, recompensas_por_episodio)."""
    rng = np.random.default_rng(seed)
    tabela_q = np.zeros((N_ESTADOS, N_ACOES))
    ambiente = AmbienteCruzamento(cenario["lambdas"], cenario["lambda_pico"],
                                  min_verde, lambda_troca, rng)
    epsilon = eps_inicial
    recompensas = []

    for episodio in range(episodios):
        ambiente.reiniciar(passos_episodio)
        estado = ambiente._estado()
        recompensa_total = 0.0

        for _ in range(passos_episodio):
            # Epsilon-greedy: explora com probabilidade epsilon.
            s = indice_estado(estado)
            if rng.random() < epsilon:
                acao = int(rng.integers(N_ACOES))
            else:
                acao = int(np.argmax(tabela_q[s]))

            proximo, recompensa = ambiente.passo(acao)
            melhor_proximo = np.max(tabela_q[indice_estado(proximo)])

            # Atualizacao do Q-Learning.
            tabela_q[s, acao] += alfa * (
                recompensa + gama * melhor_proximo - tabela_q[s, acao])

            estado = proximo
            recompensa_total += recompensa

        recompensas.append(recompensa_total / passos_episodio)
        epsilon = max(eps_min, epsilon * eps_decay)

    return tabela_q, recompensas


# ---------------------------------------------------------------------------
# 4. AVALIACAO COMPARATIVA (episodios independentes, mesma semente)
# ---------------------------------------------------------------------------


def avaliar_estrategia(cenario: dict, estrategia, tabela_q,
                       passos_episodio: int, min_verde: int,
                       lambda_troca: float, n_episodios: int,
                       seed_base: int) -> dict:
    """Avalia uma estrategia em n_episodios independentes do cenario.

    Todos os episodios usam sementes derivadas de seed_base, de modo que
    as tres estrategias enfrentem EXATAMENTE os mesmos fluxos de
    veiculos: qualquer diferenca de resultado vem da politica, nao do
    acaso das chegadas.
    """
    metricas = {"espera_media": 0.0, "fila_media": 0.0,
                "atendidos": 0, "espera_acumulada": 0.0,
                "trocas": 0, "fila_media_NS": 0.0, "fila_media_EW": 0.0}

    for k in range(n_episodios):
        rng = np.random.default_rng(seed_base + k)
        ambiente = AmbienteCruzamento(cenario["lambdas"],
                                      cenario["lambda_pico"], min_verde,
                                      lambda_troca, rng)
        ambiente.reiniciar(passos_episodio)
        estado = ambiente._estado()
        filas_NS, filas_EW = [], []

        for _ in range(passos_episodio):
            acao = estrategia(ambiente, estado, tabela_q)
            estado, _ = ambiente.passo(acao)
            filas_NS.append(ambiente.fila_NS)
            filas_EW.append(ambiente.fila_EW)

        total = passos_episodio
        metricas["espera_acumulada"] += ambiente.espera_acumulada / n_episodios
        metricas["fila_media"] += (ambiente.espera_acumulada / total) / n_episodios
        # Espera media por veiculo (Lei de Little: fila media / taxa de
        # servico efetiva = espera acumulada / atendidos).
        metricas["espera_media"] += (
            ambiente.espera_acumulada / max(ambiente.atendidos, 1)
        ) / n_episodios
        metricas["atendidos"] += ambiente.atendidos / n_episodios
        metricas["trocas"] += ambiente.trocas / n_episodios
        metricas["fila_media_NS"] += (np.mean(filas_NS)) / n_episodios
        metricas["fila_media_EW"] += (np.mean(filas_EW)) / n_episodios

    return metricas


# ---------------------------------------------------------------------------
# 5. GRAFICOS
# ---------------------------------------------------------------------------


def grafico_recompensa_treinamento(recompensas: dict, caminho: str) -> None:
    """Recompensa media por episodio durante o treinamento (por cenario)."""
    fig, eixo = plt.subplots(figsize=(9, 4.5))
    for nome, serie in recompensas.items():
        janela = max(len(serie) // 100, 1)
        suavizada = np.convolve(serie, np.ones(janela) / janela,
                                mode="valid")
        eixo.plot(suavizada, label=f"Cenario {nome.split('_')[0]}")
    eixo.set_xlabel("Episodio")
    eixo.set_ylabel("Recompensa media (janela deslizante)")
    eixo.set_title("Evolucao do aprendizado (Q-Learning)")
    eixo.legend()
    eixo.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


def grafico_barras_comparativo(tabela: dict, chave: str, rotulo: str,
                               caminho: str) -> None:
    """Barras agrupadas: uma metrica x estrategia x cenario."""
    estrategias = list(tabela.keys())
    cenarios = list(next(iter(tabela.values())).keys())
    x = np.arange(len(cenarios))
    largura = 0.8 / len(estrategias)
    cores = {"Semáforo fixo": "#4C72B0", "Heurístico": "#DD8452",
             "Q-Learning": "#55A868"}

    fig, eixo = plt.subplots(figsize=(9, 4.5))
    for i, nome in enumerate(estrategias):
        valores = [tabela[nome][c][chave] for c in cenarios]
        eixo.bar(x + (i - (len(estrategias) - 1) / 2) * largura, valores,
                 width=largura, color=cores.get(nome, None),
                 label=nome)
    eixo.set_xticks(x, [c.split("_")[0] for c in cenarios])
    eixo.set_ylabel(rotulo)
    eixo.legend()
    eixo.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


def grafico_evolucao_filas(series: dict, caminho: str) -> None:
    """Evolucao da fila total (NS + EW) em um episodio de avaliacao."""
    fig, eixo = plt.subplots(figsize=(10, 4.5))
    for nome, fila in series.items():
        eixo.plot(fila, lw=1.2, label=nome)
    eixo.set_xlabel("Passo (segundo simulado)")
    eixo.set_ylabel("Veiculos nas filas (NS + EW)")
    eixo.set_title("Evolucao das filas durante um episodio (cenario C)")
    eixo.legend()
    eixo.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


def grafico_cruzamento(ambiente: AmbienteCruzamento, caminho: str) -> None:
    """Desenho simplificado do cruzamento em um instante da simulacao."""
    fig, eixo = plt.subplots(figsize=(5, 5))
    eixo.set_xlim(-2.2, 2.2)
    eixo.set_ylim(-2.2, 2.2)
    eixo.axis("off")

    # Pistas Norte, Sul, Leste e Oeste.
    eixo.add_patch(plt.Rectangle((-0.4, 0.4), 0.8, 1.8, fc="gray",
                                 ec="k", lw=1))
    eixo.add_patch(plt.Rectangle((-0.4, -2.2), 0.8, 1.8, fc="gray",
                                 ec="k", lw=1))
    eixo.add_patch(plt.Rectangle((0.4, -0.4), 1.8, 0.8, fc="gray",
                                 ec="k", lw=1))
    eixo.add_patch(plt.Rectangle((-2.2, -0.4), 1.8, 0.8, fc="gray",
                                 ec="k", lw=1))
    eixo.text(0, 0.25, "CRUZAMENTO", ha="center", fontsize=8)

    # Fila Norte-Sul (barra vertical a esquerda) e Leste-Oeste (horizontal
    # no topo), com altura proporcional ao numero de veiculos.
    max_fila = max(ambiente.fila_NS, ambiente.fila_EW, 1)
    proporcao_ns = ambiente.fila_NS / max_fila * 1.4
    proporcao_ew = ambiente.fila_EW / max_fila * 1.4
    eixo.add_patch(plt.Rectangle((-2.1, -2.0), 0.35, proporcao_ns,
                                 fc="#C44E52"))
    eixo.add_patch(plt.Rectangle((-1.6, 0.6), proporcao_ew, 0.35,
                                 fc="#C44E52"))
    eixo.text(-1.95, -2.15, f"NS: {ambiente.fila_NS}", ha="center",
              fontsize=9)
    eixo.text(-1.6, 1.1, f"EW: {ambiente.fila_EW}", ha="center", fontsize=9)

    # Semaforos: verde na fase ativa, vermelho na outra.
    cores_semaforo = ["green", "red"] if ambiente.fase == 0 else \
        ["red", "green"]
    for cor, (dx, dy) in zip(cores_semaforo, [(-0.3, -0.3), (0.3, 0.3)]):
        eixo.add_patch(plt.Circle((dx, dy), 0.18, fc=cor, ec="k"))
    eixo.set_title(f"t = {ambiente.t}s - fase "
                   f"{'Norte-Sul' if ambiente.fase == 0 else 'Leste-Oeste'}")
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 6. EXPERIMENTO PRINCIPAL
# ---------------------------------------------------------------------------


def executar_experimento(args) -> dict:
    """Treina o Q-Learning nos 3 cenarios e compara com as outras
    estrategias em episodios independentes."""
    treinos = {}       # cenario -> lista de recompensas medias
    tabelas_q = {}     # cenario -> tabela Q treinada

    print("Treinando Q-Learning (pode demorar alguns minutos)...")
    for nome, cenario in CENARIOS.items():
        print(f"  cenario {nome} ({cenario['descricao']})...")
        tabela_q, recompensas = treinar_qlearning(
            cenario, args.episodios, args.passos, args.alfa, args.gama,
            1.0, 0.01, 0.995, args.min_verde, args.lambda_troca, args.seed)
        tabelas_q[nome] = tabela_q
        treinos[nome] = recompensas
        print(f"    recompensa media: inicio {recompensas[0]:.2f}, "
              f"final {recompensas[-1]:.2f}")

    # Estrategias a comparar: (nome, funcao).
    estrategias = [
        ("Semáforo fixo", estrategia_fixa),
        ("Heurístico", estrategia_heuristica),
        ("Q-Learning", estrategia_qlearning),
    ]

    # Avaliacao com episodios independentes e sementes controladas.
    print("\nAvaliando estrategias em episodios independentes...")
    tabela_metricas = {}   # estrategia -> cenario -> metricas
    n_episodios_aval = 30
    for nome_estrategia, funcao in estrategias:
        tabela_metricas[nome_estrategia] = {}
        for nome_cenario, cenario in CENARIOS.items():
            tabela_q = tabelas_q[nome_cenario] \
                if nome_estrategia == "Q-Learning" else None
            tabela_metricas[nome_estrategia][nome_cenario] = \
                avaliar_estrategia(cenario, funcao, tabela_q, args.passos,
                                   args.min_verde, args.lambda_troca,
                                   n_episodios_aval, seed_base=1000 + args.seed)
            m = tabela_metricas[nome_estrategia][nome_cenario]
            print(f"  {nome_estrategia:14s} | {nome_cenario:15s} | "
                  f"espera {m['espera_media']:6.2f}s | fila {m['fila_media']:5.2f}")

    # Graficos.
    grafico_recompensa_treinamento(
        treinos,
        os.path.join(DIR_FIGURAS, "proj3_fig1_recompensa.png"))
    grafico_barras_comparativo(
        tabela_metricas, "espera_media", "Espera media por veiculo (s)",
        os.path.join(DIR_FIGURAS, "proj3_fig2_espera.png"))
    grafico_barras_comparativo(
        tabela_metricas, "fila_media", "Fila media (veiculos)",
        os.path.join(DIR_FIGURAS, "proj3_fig3_filas.png"))

    # Evolucao das filas em um episodio do cenario de pico (C).
    series_filas = {}
    for nome_estrategia, funcao in estrategias:
        rng = np.random.default_rng(5000)
        ambiente = AmbienteCruzamento(CENARIOS["C_horario_pico"]["lambdas"],
                                      CENARIOS["C_horario_pico"]["lambda_pico"],
                                      args.min_verde, args.lambda_troca, rng)
        ambiente.reiniciar(args.passos)
        estado = ambiente._estado()
        tabela_q = tabelas_q["C_horario_pico"] \
            if nome_estrategia == "Q-Learning" else None
        fila_total = []
        for _ in range(args.passos):
            acao = funcao(ambiente, estado, tabela_q)
            estado, _ = ambiente.passo(acao)
            fila_total.append(ambiente.fila_NS + ambiente.fila_EW)
        series_filas[nome_estrategia] = fila_total
    grafico_evolucao_filas(
        series_filas,
        os.path.join(DIR_FIGURAS, "proj3_fig4_evolucao_filas.png"))

    # Retrato do cruzamento sob a politica aprendida (cenario C, fim do
    # episodio, quando as filas sao maiores).
    rng = np.random.default_rng(5000)
    ambiente = AmbienteCruzamento(CENARIOS["C_horario_pico"]["lambdas"],
                                  CENARIOS["C_horario_pico"]["lambda_pico"],
                                  args.min_verde, args.lambda_troca, rng)
    ambiente.reiniciar(args.passos)
    estado = ambiente._estado()
    for _ in range(args.passos):
        acao = estrategia_qlearning(ambiente, estado,
                                    tabelas_q["C_horario_pico"])
        estado, _ = ambiente.passo(acao)
    grafico_cruzamento(
        ambiente, os.path.join(DIR_FIGURAS, "proj3_fig5_cruzamento.png"))

    # Monta o dicionario de resultados para o JSON e o CSV.
    resultados = {
        "parametros": {"alfa": args.alfa, "gama": args.gama,
                       "epsilon_inicial": 1.0, "epsilon_min": 0.01,
                       "epsilon_decay": 0.995,
                       "episodios": args.episodios,
                       "passos_episodio": args.passos,
                       "min_verde": args.min_verde,
                       "lambda_troca": args.lambda_troca,
                       "n_episodios_avaliacao": n_episodios_aval},
        "cenarios": {nome: c["descricao"] for nome, c in CENARIOS.items()},
        "treinamento_recompensas": {
            nome: {"inicio": float(s[0]), "final": float(s[-1])}
            for nome, s in treinos.items()},
        "avaliacao": {
            nome_est: {
                nome_cen: {chave: float(valor)
                           for chave, valor in m.items()}
                for nome_cen, m in por_cenario.items()}
            for nome_est, por_cenario in tabela_metricas.items()},
    }

    linhas = []
    for nome_est, por_cenario in tabela_metricas.items():
        for nome_cen, m in por_cenario.items():
            linhas.append({
                "estrategia": nome_est, "cenario": nome_cen,
                "espera_media_s": round(m["espera_media"], 2),
                "fila_media": round(m["fila_media"], 2),
                "fila_NS": round(m["fila_media_NS"], 2),
                "fila_EW": round(m["fila_media_EW"], 2),
                "atendidos": round(m["atendidos"], 1),
                "espera_acumulada": round(m["espera_acumulada"], 0),
                "trocas": round(m["trocas"], 1),
            })
    import pandas as pd
    pd.DataFrame(linhas).to_csv(
        os.path.join(DIR_RESULTADOS, "proj3_tabela.csv"), index=False)

    return resultados


# ---------------------------------------------------------------------------
# 7. ENTRADA
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Projeto 3 - Aprendizado por reforco "
                    "(semaforo inteligente com Q-Learning).")
    parser.add_argument("--episodios", type=int, default=5000,
                        help="Episodios de treinamento (padrao: 5000).")
    parser.add_argument("--passos", type=int, default=600,
                        help="Passos (segundos) por episodio (padrao: 600).")
    parser.add_argument("--alfa", type=float, default=0.1,
                        help="Taxa de aprendizado (padrao: 0.1).")
    parser.add_argument("--gama", type=float, default=0.95,
                        help="Fator de desconto (padrao: 0.95).")
    parser.add_argument("--lambda-troca", type=float, default=1.0,
                        help="Penalidade por troca de fase (padrao: 1.0).")
    parser.add_argument("--min-verde", type=int, default=5,
                        help="Tempo minimo de verde (padrao: 5 s).")
    parser.add_argument("--seed", type=int, default=42,
                        help="Semente aleatoria (padrao: 42).")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    resultados = executar_experimento(args)
    caminho_json = os.path.join(DIR_RESULTADOS, "proj3_resultados.json")
    with open(caminho_json, "w", encoding="utf-8") as fh:
        json.dump(resultados, fh, ensure_ascii=False, indent=2)
    print(f"\nResultados salvos em {caminho_json}")
    print(f"Figuras salvas em {DIR_FIGURAS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
