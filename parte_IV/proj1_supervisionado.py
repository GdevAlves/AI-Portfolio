#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PROJETO 1 - APRENDIZADO SUPERVISIONADO (SEM REDES NEURAIS)
==========================================================
Previsao de satisfacao profissional ("satisfied") de funcionarios a partir
de caracteristicas pessoais, profissionais e da vaga ocupada, usando o
dataset ficticio "Employee Satisfaction Index" (Kaggle, 500 registros).

MOTIVACAO
  Em processos seletivos, o RH gostaria de estimar se um candidato ficaria
  satisfeito ao ocupar uma vaga. O dataset contem funcionarios (e nao
  candidatos), portanto o uso para candidatos e uma APLICACAO CONCEITUAL:
  treinamos um classificador sobre perfis historicos e o utilizamos como
  apoio a decisao, deixando claro que os dados sao ficticios e que o modelo
  nao substitui julgamento humano.

ALGORITMOS COMPARADOS
  1. Classificador majoritario (Dummy) - baseline trivial de referencia;
  2. Regressao Logistica  - baseline linear, interpretavel;
  3. Random Forest        - ensemble de arvores de decisao (modelo principal).
  A comparacao mostra se o modelo mais complexo traz ganho real de
  desempenho frente aos baselines.

OBSERVACAO EXPERIMENTAL (achado do projeto)
  O dataset e FICTICIO e as correlacoes entre as features e o alvo sao
  todas proximas de zero (max. ~0.09). Como consequencia, nenhum modelo
  consegue superar o baseline majoritario (~52%): as previsoes ficam no
  nivel do acaso. Este e um resultado legitimo e sera discutido no
  relatorio como limitacao intrinseca dos dados, e NAO como falha de
  implementacao.

PIPELINE DE PRE-PROCESSAMENTO (dentro de Pipeline do scikit-learn, para
evitar vazamento de dados):
  - Remocao de emp_id (identificador) e da coluna de indice extra do CSV;
  - OneHotEncoder para Dept, location, education e recruitment_type;
  - StandardScaler para age, job_level, rating, onsite, awards,
    certifications e salary.

AVALIACAO
  Hold-out estratificado 80/20 (semente fixa): acuracia, precisao, recall,
  F1-score, matriz de confusao, curva ROC/AUC e importancia das features
  (Random Forest). Todos os graficos sao salvos em figures/ e os valores
  em results/ (JSON e CSV).

EXECUCAO
  python proj1_supervisionado.py
  Opcoes: --seed, --test-size, --n-estimators (veja parse_args).

DEPENDENCIAS
  pandas, numpy, matplotlib, scikit-learn.
"""

from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ===========================================================================
# 1. CONFIGURACAO DO EXPERIMENTO
# ===========================================================================

BASE = os.path.dirname(os.path.abspath(__file__))
DIR_DADOS = os.path.join(BASE, "data")
DIR_FIGURAS = os.path.join(BASE, "figures")
DIR_RESULTADOS = os.path.join(BASE, "results")

ARQUIVO_DADOS = os.path.join(DIR_DADOS, "Employee Satisfaction Index.csv")

os.makedirs(DIR_FIGURAS, exist_ok=True)
os.makedirs(DIR_RESULTADOS, exist_ok=True)

# Colunas do dataset e seus papeis no modelo.
COL_ID = ["emp_id", "Unnamed: 0"]           # identificadores (removidos)
COL_ALVO = "satisfied"                      # 0 = insatisfeito, 1 = satisfeito
COL_CATEGORICAS = ["Dept", "location", "education", "recruitment_type"]
COL_NUMERICAS = ["age", "job_level", "rating", "onsite", "awards",
                 "certifications", "salary"]

# Rotulos legiveis para a classe alvo (usados nos graficos).
ROTULOS_CLASSE = ["Insatisfeito", "Satisfeito"]

# ---------------------------------------------------------------------------
# 2. FUNCOES AUXILIARES
# ---------------------------------------------------------------------------


def carregar_dados(caminho: str) -> tuple[pd.DataFrame, pd.Series]:
    """Carrega o CSV e separa as features (X) do alvo (y).

    As colunas identificadoras sao descartadas porque nao carregam
    informacao preditiva (emp_id e apenas um rotulo unico por funcionario).
    """
    df = pd.read_csv(caminho)
    df = df.drop(columns=[c for c in COL_ID if c in df.columns])
    X = df.drop(columns=[COL_ALVO])
    y = df[COL_ALVO]
    return X, y


def construir_pipeline(classificador) -> Pipeline:
    """Monta a pipeline de pre-processamento + classificador.

    O ColumnTransformer aplica OneHotEncoder apenas as colunas categoricas
    e StandardScaler apenas as numericas. Tudo roda dentro de um Pipeline
    unico, entao o pre-processamento e ajustado somente no treino e apenas
    transforma o teste - eliminando vazamento de informacao entre as
    particoes.
    """
    pre_processador = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), COL_CATEGORICAS),
            ("num", StandardScaler(), COL_NUMERICAS),
        ]
    )
    return Pipeline(steps=[("pre", pre_processador), ("modelo", classificador)])


def metricas_classificacao(y_verdadeiro, y_previsto) -> dict:
    """Calcula as metricas de classificacao do problema binario."""
    return {
        "acuracia": float(accuracy_score(y_verdadeiro, y_previsto)),
        "precisao": float(precision_score(y_verdadeiro, y_previsto,
                                          zero_division=0)),
        "recall": float(recall_score(y_verdadeiro, y_previsto,
                                     zero_division=0)),
        "f1_score": float(f1_score(y_verdadeiro, y_previsto,
                                   zero_division=0)),
    }


def prever_candidato(pipeline: Pipeline, candidato: dict,
                     rotulos: list[str] | None = None) -> dict:
    """Preve a satisfacao de um candidato (ou funcionario) novo.

    Recebe um dicionario com as mesmas chaves das colunas de treinamento
    (exceto identificadores) e devolve a classe prevista e as
    probabilidades reais produzidas pelo modelo.

    Exemplo:
        candidato = {"age": 24, "Dept": "Technology", "location": "Suburb",
                     "education": "UG", "recruitment_type": "Referral",
                     "job_level": 2, "rating": 4, "onsite": 1, "awards": 2,
                     "certifications": 1, "salary": 6500}
    """
    rotulos = rotulos or ["Insatisfeito", "Satisfeito"]
    entrada = pd.DataFrame([candidato])
    proba = pipeline.predict_proba(entrada)[0]      # [P(classe 0), P(classe 1)]
    classe = int(pipeline.predict(entrada)[0])
    return {
        "candidato": candidato,
        "classe_prevista": classe,
        "rotulo_previsto": rotulos[classe],
        "probabilidades": {rotulos[i]: float(p) for i, p in enumerate(proba)},
    }


def imprimir_previsao(resultado: dict) -> None:
    """Exibe a previsao de um candidato no formato do relatorio."""
    print("\n--- Previsao para novo candidato ---")
    for chave, valor in resultado["candidato"].items():
        print(f"  {chave}: {valor}")
    print(f"Previsao: {resultado['rotulo_previsto']}")
    print("Probabilidade estimada:")
    for rotulo, proba in resultado["probabilidades"].items():
        print(f"  {rotulo}: {proba * 100:.1f}%")


# ---------------------------------------------------------------------------
# 3. GRAFICOS
# ---------------------------------------------------------------------------


def grafico_matrizes_confusao(matrizes: dict, rotulos: list[str],
                              caminho: str) -> None:
    """Desenha as matrizes de confusao dos modelos lado a lado."""
    n = len(matrizes)
    fig, eixos = plt.subplots(1, n, figsize=(5.2 * n, 4.5))
    if n == 1:
        eixos = [eixos]
    for eixo, (nome, matriz) in zip(eixos, matrizes.items()):
        im = eixo.imshow(matriz, cmap="Blues")
        eixo.set_title(nome)
        eixo.set_xticks([0, 1], rotulos)
        eixo.set_yticks([0, 1], rotulos)
        eixo.set_xlabel("Previsto")
        eixo.set_ylabel("Real")
        for i in range(2):
            for j in range(2):
                eixo.text(j, i, f"{matriz[i, j]}", ha="center", va="center",
                          color="white" if matriz[i, j] > matriz.max() / 2
                          else "black")
        fig.colorbar(im, ax=eixo, fraction=0.046)
    fig.suptitle("Matrizes de confusao (conjunto de teste)")
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


def grafico_curvas_roc(curvas: dict, caminho: str) -> None:
    """Desenha as curvas ROC dos dois modelos no mesmo grafico."""
    fig, eixo = plt.subplots(figsize=(6.5, 5.5))
    for nome, (fpr, tpr, auc) in curvas.items():
        eixo.plot(fpr, tpr, lw=2, label=f"{nome} (AUC = {auc:.3f})")
    eixo.plot([0, 1], [0, 1], "k--", lw=1, label="Adivinhacao (AUC = 0.500)")
    eixo.set_xlabel("Taxa de falsos positivos")
    eixo.set_ylabel("Taxa de verdadeiros positivos")
    eixo.set_title("Curvas ROC")
    eixo.legend(loc="lower right")
    eixo.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


def grafico_correlacoes(correlacoes: dict, caminho: str) -> None:
    """Barras com a correlacao de cada feature numerica com o alvo.

    Serve para evidenciar que o dataset ficticio quase nao possui
    associacao linear entre as features e a satisfacao.
    """
    nomes = list(correlacoes.keys())
    valores = np.array(list(correlacoes.values()))
    cores = ["#C44E52" if v < 0 else "#4C72B0" for v in valores]
    fig, eixo = plt.subplots(figsize=(8, 4))
    eixo.barh(nomes, valores, color=cores)
    eixo.axvline(0, color="k", lw=0.8)
    eixo.set_xlabel("Correlacao de Pearson com o alvo (satisfied)")
    eixo.set_title("Associacao das features numericas com a satisfacao")
    eixo.set_xlim(-0.15, 0.15)
    eixo.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


def grafico_importancia(nomes: list[str], importancias: np.ndarray,
                        caminho: str) -> None:
    """Grafico de barras com a importancia das features (Random Forest)."""
    ordem = np.argsort(importancias)
    fig, eixo = plt.subplots(figsize=(9, 5))
    eixo.barh([nomes[i] for i in ordem], importancias[ordem], color="#4C72B0")
    eixo.set_xlabel("Importancia (reducao media de impureza)")
    eixo.set_title("Importancia das caracteristicas - Random Forest")
    eixo.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. EXPERIMENTO PRINCIPAL
# ---------------------------------------------------------------------------


def executar_experimento(seed: int, test_size: float,
                         n_estimators: int) -> dict:
    """Treina, avalia e compara os dois modelos; gera graficos e salva tudo."""
    X, y = carregar_dados(ARQUIVO_DADOS)
    print(f"Dataset: {X.shape[0]} registros, {X.shape[1]} features.")
    print(f"Classes: {dict(sorted(y.value_counts().items()))}")

    # Associacao linear de cada feature numerica com o alvo: com um dataset
    # ficticio, espera-se valores proximos de zero (ausencia de sinal).
    correlacoes = {
        col: float(X[col].corr(y))
        for col in COL_NUMERICAS
    }
    print("\nCorrelacao das features numericas com o alvo:")
    for col, valor in sorted(correlacoes.items(), key=lambda kv: -abs(kv[1])):
        print(f"  {col:15s} {valor:+.3f}")

    # Divisao estratificada 80/20 com semente fixa: preserva a proporcao
    # de cada classe no treino e no teste e garante reproducibilidade.
    X_treino, X_teste, y_treino, y_teste = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )

    # Modelo 0: baseline majoritario (sempre preve a classe mais frequente).
    dummy = DummyClassifier(strategy="most_frequent")
    # Modelo 1: baseline linear.
    reg_log = LogisticRegression(max_iter=1000, random_state=seed)
    # Modelo 2: ensemble principal. Parametros simples e reproduziveis.
    floresta = RandomForestClassifier(n_estimators=n_estimators,
                                      random_state=seed)

    resultados: dict = {
        "dataset": {"registros": int(len(X)),
                    "features": list(X.columns),
                    "classes": {str(k): int(v)
                                for k, v in y.value_counts().items()},
                    "divisao": {"treino": int(len(X_treino)),
                                "teste": int(len(X_teste))}},
        "correlacoes_alvo": correlacoes,
        "modelos": {},
        "candidato_exemplo": None,
    }

    matrizes = {}
    curvas = {}
    for nome, classificador in [("Baseline majoritario", dummy),
                                ("Regressao Logistica", reg_log),
                                ("Random Forest", floresta)]:
        pipeline = construir_pipeline(classificador)
        pipeline.fit(X_treino, y_treino)
        y_previsto = pipeline.predict(X_teste)

        metricas = metricas_classificacao(y_teste, y_previsto)
        matriz = confusion_matrix(y_teste, y_previsto)

        # O baseline majoritario produz uma probabilidade constante por
        # classe, o que resulta em AUC = 0.5 (mesma utilidade que uma
        # adivinhacao): incluimos mesmo assim para deixar a comparacao
        # explicita no relatorio.
        auc = None
        if hasattr(classificador, "predict_proba"):
            y_proba = pipeline.predict_proba(X_teste)[:, 1]
            fpr, tpr, _ = roc_curve(y_teste, y_proba)
            auc = float(roc_auc_score(y_teste, y_proba))
            curvas[nome] = (fpr, tpr, auc)

        resultados["modelos"][nome] = {
            "metricas": metricas,
            "matriz_confusao": matriz.tolist(),
            "auc": auc,
        }
        matrizes[nome] = matriz
        print(f"\n=== {nome} ===")
        print(f"  Acuracia: {metricas['acuracia']:.3f}")
        print(f"  Precisao: {metricas['precisao']:.3f}")
        print(f"  Recall:   {metricas['recall']:.3f}")
        print(f"  F1-score: {metricas['f1_score']:.3f}")
        print(f"  AUC:      {auc if auc is not None else '--'}")

        # Guarda a pipeline da floresta para a previsao de exemplo e a
        # importancia das caracteristicas.
        if nome == "Random Forest":
            nomes_features = (pipeline.named_steps["pre"]
                              .get_feature_names_out().tolist())
            importancia = pipeline.named_steps["modelo"].feature_importances_
            resultados["importancia_features"] = {
                nome: float(v) for nome, v in
                zip(nomes_features, importancia)
            }
            pipeline_floresta = pipeline

    # Graficos.
    grafico_matrizes_confusao(
        matrizes, ROTULOS_CLASSE,
        os.path.join(DIR_FIGURAS, "proj1_fig1_confusao.png"))
    grafico_curvas_roc(curvas,
                       os.path.join(DIR_FIGURAS, "proj1_fig2_roc.png"))
    grafico_importancia(
        nomes_features, importancia,
        os.path.join(DIR_FIGURAS, "proj1_fig3_importancia.png"))
    grafico_correlacoes(
        correlacoes,
        os.path.join(DIR_FIGURAS, "proj1_fig4_correlacoes.png"))

    # Funcionalidade adicional: previsao para um candidato novo.
    candidato = {"age": 24, "Dept": "Technology", "location": "Suburb",
                 "education": "UG", "recruitment_type": "Referral",
                 "job_level": 2, "rating": 4, "onsite": 1, "awards": 2,
                 "certifications": 1, "salary": 6500}
    resultado_candidato = prever_candidato(pipeline_floresta, candidato,
                                           ROTULOS_CLASSE)
    resultados["candidato_exemplo"] = {
        chave: (valor if not isinstance(valor, dict) else
                {k: round(v, 4) for k, v in valor.items()})
        for chave, valor in resultado_candidato.items()
        if chave != "candidato"
    }
    resultados["candidato_exemplo"]["candidato"] = candidato
    imprimir_previsao(resultado_candidato)

    # Tabela comparativa em CSV (para o relatorio).
    tabela = pd.DataFrame([
        {"modelo": nome, **info["metricas"], "auc": info["auc"]}
        for nome, info in resultados["modelos"].items()
    ])
    tabela.to_csv(os.path.join(DIR_RESULTADOS, "proj1_tabela.csv"),
                  index=False)

    return resultados


# ---------------------------------------------------------------------------
# 5. ENTRADA
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Projeto 1 - Aprendizado supervisionado "
                    "(Employee Satisfaction).")
    parser.add_argument("--seed", type=int, default=42,
                        help="Semente aleatoria (padrao: 42).")
    parser.add_argument("--test-size", type=float, default=0.2,
                        help="Fracao dos dados para teste (padrao: 0.2).")
    parser.add_argument("--n-estimators", type=int, default=200,
                        help="Arvores da Random Forest (padrao: 200).")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    np.random.seed(args.seed)
    resultados = executar_experimento(args.seed, args.test_size,
                                      args.n_estimators)
    caminho_json = os.path.join(DIR_RESULTADOS, "proj1_resultados.json")
    with open(caminho_json, "w", encoding="utf-8") as fh:
        json.dump(resultados, fh, ensure_ascii=False, indent=2)
    print(f"\nResultados salvos em {caminho_json}")
    print(f"Figuras salvas em {DIR_FIGURAS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
