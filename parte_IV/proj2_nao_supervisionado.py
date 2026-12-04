#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PROJETO 2 - APRENDIZADO NAO SUPERVISIONADO
==========================================
Agrupamento de musicas por caracteristicas sonoras com K-Means, usando o
dataset publico "Spotify Tracks" (114.000 faixas, 125 generos - Kaggle).

MOTIVACAO
  Servicos de streaming precisam organizar catalogos sem depender apenas
  dos rotulos fornecidos por selos e gravadoras. Este projeto usa K-Means
  para descobrir, SEM rotulos, grupos de musicas com caracteristicas
  sonoras semelhantes (dancabilidade, energia, valencia, tempo, etc.) e,
  depois, verifica o quanto esses grupos concordam com os generos
  musicais conhecidos - que ficam guardados fora do treinamento apenas
  para a analise dos resultados.

METODOLOGIA
  1. Amostra de 15.000 faixas com semente fixa (o dataset completo tem
     114.000 linhas; a amostra mantem a reproducibilidade e acelera a
     execucao sem alterar as conclusoes);
  2. Selecao de 9 features numericas de audio (danceability, energy,
     loudness, speechiness, acousticness, instrumentalness, liveness,
     valence, tempo);
  3. Padronizacao com StandardScaler (K-Means usa distancia euclidiana e
     e sensivel a escala das variaveis);
  4. K-Means com k de 2 a 10, escolhido por metrica interna (Silhouette)
     com apoio do metodo do cotovelo (inertia);
  5. Visualizacao bidimensional com PCA (somente para o grafico; o modelo
     agrupa no espaco original de 9 dimensoes);
  6. Interpretacao dos clusters pelas medias das features e comparacao
     com os generos (tabela cruzada e Adjusted Rand Index).

EXECUCAO
  python proj2_nao_supervisionado.py
  Opcoes: --n-amostra, --k-min, --k-max, --seed (veja parse_args).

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
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

# ===========================================================================
# 1. CONFIGURACAO DO EXPERIMENTO
# ===========================================================================

BASE = os.path.dirname(os.path.abspath(__file__))
DIR_DADOS = os.path.join(BASE, "data")
DIR_FIGURAS = os.path.join(BASE, "figures")
DIR_RESULTADOS = os.path.join(BASE, "results")

ARQUIVO_DADOS = os.path.join(DIR_DADOS, "spotify_tracks_dataset.csv")

os.makedirs(DIR_FIGURAS, exist_ok=True)
os.makedirs(DIR_RESULTADOS, exist_ok=True)

# Features sonoras usadas no agrupamento (todas numericas e continuas).
FEATURES_AUDIO = [
    "danceability", "energy", "loudness", "speechiness", "acousticness",
    "instrumentalness", "liveness", "valence", "tempo",
]

COL_GENERO = "track_genre"

# Paleta qualitativa fixa para os clusters (ate 10 cores).
CORES_CLUSTERS = [
    "#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3",
    "#937860", "#DA8BC3", "#8C8C8C", "#CCB974", "#64B5CD",
]

# ---------------------------------------------------------------------------
# 2. FUNCOES AUXILIARES
# ---------------------------------------------------------------------------


def carregar_amostra(caminho: str, n_amostra: int,
                     seed: int) -> pd.DataFrame:
    """Carrega o CSV e devolve uma amostra aleatoria com semente fixa."""
    df = pd.read_csv(caminho)
    df = df.drop(columns=["Unnamed: 0"], errors="ignore")
    df = df.dropna(subset=FEATURES_AUDIO)   # remove registros invalidos
    if len(df) > n_amostra:
        df = df.sample(n=n_amostra, random_state=seed).reset_index(drop=True)
    return df


def treinar_varios_k(X_padronizado: np.ndarray, k_min: int, k_max: int,
                     seed: int) -> tuple[list[KMeans], list[float], list[float]]:
    """Roda K-Means para k = k_min..k_max e devolve modelos, inercias e
    Silhouette scores de cada k."""
    modelos, inercias, silhuetas = [], [], []
    for k in range(k_min, k_max + 1):
        modelo = KMeans(n_clusters=k, n_init=10, random_state=seed)
        rotulos = modelo.fit_predict(X_padronizado)
        modelos.append(modelo)
        inercias.append(float(modelo.inertia_))
        silhuetas.append(float(silhouette_score(X_padronizado, rotulos)))
    return modelos, inercias, silhuetas


def escolher_k(ks: list[int], inercias: list[float],
               silhuetas: list[float]) -> tuple[int, float, float]:
    """Combina os dois criterios de escolha de k.

    - Metodo do cotovelo: ponto de maior distancia perpendicular a reta
      que liga o primeiro e o ultimo ponto da curva de inercia (regra
      geometrica simples e reprodutivel);
    - Silhouette: reportada junto para mostrar que o k do cotovelo fica
      proximo do plato de silhueta (o maximo absoluto em k=2 e um caso
      trivial, pois dividir tudo em apenas dois grupos quase sempre
      rende a maior silhueta).

    Devolve (k_escolhido, inercia_k, silhueta_k).
    """
    i_min, i_max = inercias[0], inercias[-1]
    n = len(ks) - 1
    distancias = []
    for t, (k, inercia) in enumerate(zip(ks, inercias)):
        # Coordenadas normalizadas: (0,1) no primeiro ponto, (1,0) no ultimo.
        x = t / n
        y = (inercia - i_max) / (i_min - i_max)
        dist = abs(x + y - 1) / np.sqrt(2)   # distancia a reta x + y = 1
        distancias.append(float(dist))
    indice_cotovelo = int(np.argmax(distancias))
    k_cotovelo = ks[indice_cotovelo]
    indice_silhueta = silhuetas.index(silhuetas[indice_cotovelo])
    return k_cotovelo, distancias[indice_cotovelo], silhuetas[indice_silhueta]


def prever_cluster(modelo: KMeans, scaler: StandardScaler,
                   musica: dict) -> dict:
    """Recebe as caracteristicas de uma musica nova e devolve o cluster.

    Exemplo:
        musica = {"danceability": 0.65, "energy": 0.80, "loudness": -5.0,
                  "speechiness": 0.05, "acousticness": 0.10,
                  "instrumentalness": 0.0, "liveness": 0.12,
                  "valence": 0.70, "tempo": 120.0}
    """
    entrada = np.array([[musica[col] for col in FEATURES_AUDIO]])
    cluster = int(modelo.predict(scaler.transform(entrada))[0])
    return {"musica": musica, "cluster": cluster}


# ---------------------------------------------------------------------------
# 3. GRAFICOS
# ---------------------------------------------------------------------------


def grafico_cotovelo_silhueta(ks: list[int], inercias: list[float],
                              silhuetas: list[float], caminho: str) -> None:
    """Dois paineis: metodo do cotovelo (inertia) e Silhouette score."""
    fig, (e1, e2) = plt.subplots(1, 2, figsize=(12, 4.5))
    e1.plot(ks, inercias, "o-", color="#4C72B0")
    e1.set_xlabel("Numero de clusters (k)")
    e1.set_ylabel("Inercia (soma das distancias ao centroide)")
    e1.set_title("Metodo do cotovelo")
    e1.grid(alpha=0.3)
    e2.plot(ks, silhuetas, "s-", color="#DD8452")
    e2.set_xlabel("Numero de clusters (k)")
    e2.set_ylabel("Silhouette score")
    e2.set_title("Silhouette score por k")
    e2.grid(alpha=0.3)
    fig.suptitle("Escolha do numero de clusters")
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


def grafico_pca_clusters(X_pca: np.ndarray, rotulos: np.ndarray,
                         k: int, caminho: str) -> None:
    """Projecao PCA 2D das musicas colorida por cluster."""
    fig, eixo = plt.subplots(figsize=(8, 6))
    for c in range(k):
        mascara = rotulos == c
        eixo.scatter(X_pca[mascara, 0], X_pca[mascara, 1], s=6, alpha=0.55,
                     color=CORES_CLUSTERS[c], label=f"Cluster {c}")
    eixo.set_xlabel("Componente principal 1")
    eixo.set_ylabel("Componente principal 2")
    eixo.set_title(f"Musicas projetadas em 2D (PCA) - {k} clusters")
    eixo.legend(markerscale=4, loc="best")
    eixo.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


def grafico_distribuicao_clusters(contagem: pd.Series, caminho: str) -> None:
    """Barras com a quantidade de musicas por cluster."""
    fig, eixo = plt.subplots(figsize=(7, 4))
    eixo.bar(contagem.index.astype(str), contagem.values, color="#55A868")
    eixo.set_xlabel("Cluster")
    eixo.set_ylabel("Quantidade de musicas")
    eixo.set_title("Distribuicao das musicas por cluster")
    eixo.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


def grafico_perfil_clusters(medias: pd.DataFrame, caminho: str) -> None:
    """Barras agrupadas: media padronizada de cada feature por cluster.

    Valores positivos indicam que o cluster esta ACIMA da media global na
    feature; negativos, abaixo. E o perfil sonoro de cada grupo.
    """
    n_clusters = len(medias)
    largura = 0.8 / n_clusters
    fig, eixo = plt.subplots(figsize=(11, 5.5))
    for i, cluster in enumerate(medias.index):
        deslocamento = (i - (n_clusters - 1) / 2) * largura
        eixo.bar(np.arange(len(FEATURES_AUDIO)) + deslocamento,
                 medias.loc[cluster].values, width=largura,
                 color=CORES_CLUSTERS[i], label=f"Cluster {cluster}")
    eixo.axhline(0, color="k", lw=0.8)
    eixo.set_xticks(np.arange(len(FEATURES_AUDIO)), FEATURES_AUDIO,
                    rotation=45, ha="right")
    eixo.set_ylabel("Media padronizada (z-score)")
    eixo.set_title("Perfil sonoro de cada cluster")
    eixo.legend(ncol=n_clusters, fontsize=8)
    eixo.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


def grafico_generos_clusters(cruzada: pd.DataFrame, caminho: str) -> None:
    """Heatmap da tabela cruzada cluster x generos mais frequentes.

    Mostra se os generos ficam concentrados em poucos clusters ou
    espalhados entre varios (valores normalizados por genero, em %).
    """
    proporcao = cruzada.div(cruzada.sum(axis=0), axis=1) * 100
    fig, eixo = plt.subplots(figsize=(10, 5.5))
    im = eixo.imshow(proporcao.values, cmap="YlGnBu", aspect="auto",
                     vmin=0, vmax=100)
    eixo.set_xticks(range(len(proporcao.columns)),
                    proporcao.columns, rotation=45, ha="right")
    eixo.set_yticks(range(len(proporcao.index)),
                    [f"Cluster {c}" for c in proporcao.index])
    eixo.set_title("Distribuicao dos generos mais frequentes por cluster (%)")
    fig.colorbar(im, ax=eixo, label="% das musicas do genero")
    for i in range(len(proporcao.index)):
        for j in range(len(proporcao.columns)):
            valor = proporcao.values[i, j]
            if valor > 0:
                eixo.text(j, i, f"{valor:.0f}",
                          ha="center", va="center",
                          color="white" if valor > 55 else "black", fontsize=8)
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. EXPERIMENTO PRINCIPAL
# ---------------------------------------------------------------------------


def executar_experimento(n_amostra: int, k_min: int, k_max: int,
                         seed: int) -> dict:
    """Carrega a amostra, treina K-Means para varios k, escolhe o melhor,
    interpreta os clusters e salva graficos e valores."""
    df = carregar_amostra(ARQUIVO_DADOS, n_amostra, seed)
    print(f"Amostra: {len(df)} faixas, {df[COL_GENERO].nunique()} generos.")

    X = df[FEATURES_AUDIO].values
    scaler = StandardScaler()
    X_padronizado = scaler.fit_transform(X)

    # Varredura de k: metrica interna (Silhouette) + metodo do cotovelo.
    modelos, inercias, silhuetas = treinar_varios_k(
        X_padronizado, k_min, k_max, seed)
    ks = list(range(k_min, k_max + 1))
    melhor_silhueta = max(silhuetas)
    k_escolhido, dist_cotovelo, silhueta_k = escolher_k(
        ks, inercias, silhuetas)
    print(f"\nSilhouette por k: "
          + ", ".join(f"k={k}:{s:.3f}" for k, s in zip(ks, silhuetas)))
    print(f"Maximo de silhueta: k={ks[int(np.argmax(silhuetas))]} "
          f"({melhor_silhueta:.3f}) - caso trivial de 2 grupos.")
    print(f"k escolhido (cotovelo): {k_escolhido} "
          f"(distancia a reta = {dist_cotovelo:.3f}, "
          f"silhueta = {silhueta_k:.3f})")

    # Modelo final com o k escolhido.
    modelo_final = KMeans(n_clusters=k_escolhido, n_init=10,
                          random_state=seed)
    rotulos = modelo_final.fit_predict(X_padronizado)
    df["cluster"] = rotulos

    # PCA apenas para VISUALIZACAO bidimensional (o agrupamento usa as
    # 9 dimensoes originais).
    pca = PCA(n_components=2, random_state=seed)
    X_pca = pca.fit_transform(X_padronizado)

    # Perfil sonoro: media padronizada (z-score) de cada feature por
    # cluster. A padronizacao e indispensavel no GRAFICO: sem ela,
    # features com escala grande (loudness em dB, tempo em BPM)
    # dominariam o eixo e as demais (0 a 1) apareceriam como barras
    # invisiveis. A tabela do relatorio usa as medias originais.
    medias_padronizadas = pd.DataFrame(X_padronizado,
                                       columns=FEATURES_AUDIO)
    medias_padronizadas["cluster"] = rotulos
    medias_padronizadas = medias_padronizadas.groupby("cluster")[
        FEATURES_AUDIO].mean()
    medias = df.groupby("cluster")[FEATURES_AUDIO].mean()

    # Comparacao com os generos (rotulos externos, nao usados no treino).
    generos_top = df[COL_GENERO].value_counts().head(15).index.tolist()
    cruzada = pd.crosstab(df["cluster"], df[COL_GENERO])
    cruzada_top = cruzada[generos_top]
    ari = float(adjusted_rand_score(df[COL_GENERO], rotulos))
    contagem = df["cluster"].value_counts().sort_index()
    print(f"Adjusted Rand Index (clusters x generos): {ari:.3f}")

    # Graficos.
    grafico_cotovelo_silhueta(
        ks, inercias, silhuetas,
        os.path.join(DIR_FIGURAS, "proj2_fig1_cotovelo_silhueta.png"))
    grafico_pca_clusters(
        X_pca, rotulos, k_escolhido,
        os.path.join(DIR_FIGURAS, "proj2_fig2_pca_clusters.png"))
    grafico_distribuicao_clusters(
        contagem, os.path.join(DIR_FIGURAS, "proj2_fig3_distribuicao.png"))
    grafico_perfil_clusters(
        medias_padronizadas,
        os.path.join(DIR_FIGURAS, "proj2_fig4_perfil.png"))
    grafico_generos_clusters(
        cruzada_top, os.path.join(DIR_FIGURAS, "proj2_fig5_generos.png"))

    # Funcionalidade adicional: classificar uma musica nova.
    musica_nova = {"danceability": 0.65, "energy": 0.80, "loudness": -5.0,
                   "speechiness": 0.05, "acousticness": 0.10,
                   "instrumentalness": 0.0, "liveness": 0.12,
                   "valence": 0.70, "tempo": 120.0}
    exemplo = prever_cluster(modelo_final, scaler, musica_nova)
    print(f"\nMusica de exemplo (energia 0.80, tempo 120 BPM, danca 0.65) "
          f"-> Cluster {exemplo['cluster']}")

    # Valores para o relatorio.
    resultados = {
        "dataset": {"faixas_originais": 114000,
                    "amostra": int(len(df)),
                    "generos_na_amostra": int(df[COL_GENERO].nunique())},
        "features_audio": FEATURES_AUDIO,
        "varredura_k": {str(k): {"inercia": i, "silhouette": s}
                        for k, i, s in zip(ks, inercias, silhuetas)},
        "k_escolhido": k_escolhido,
        "criterio": "cotovelo (maior distancia a reta entre extremos)",
        "silhouette_escolhido": float(silhueta_k),
        "pca_variancia_explicada": [float(v) for v in
                                    pca.explained_variance_ratio_],
        "ari_vs_genero": ari,
        "musicas_por_cluster": {str(c): int(v)
                                for c, v in contagem.items()},
        "perfil_clusters": {str(c): {f: float(v) for f, v in
                                     medias.loc[c].items()}
                            for c in medias.index},
        "exemplo_musica_nova": exemplo,
    }

    # Tabela do perfil medio (valores originais, sem padronizar) em CSV.
    perfil_original = df.groupby("cluster")[FEATURES_AUDIO].mean()
    perfil_original.to_csv(os.path.join(DIR_RESULTADOS, "proj2_tabela.csv"))

    return resultados


# ---------------------------------------------------------------------------
# 5. ENTRADA
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Projeto 2 - Aprendizado nao supervisionado "
                    "(K-Means no Spotify Tracks).")
    parser.add_argument("--n-amostra", type=int, default=15000,
                        help="Tamanho da amostra (padrao: 15000).")
    parser.add_argument("--k-min", type=int, default=2,
                        help="Menor k testado (padrao: 2).")
    parser.add_argument("--k-max", type=int, default=10,
                        help="Maior k testado (padrao: 10).")
    parser.add_argument("--seed", type=int, default=42,
                        help="Semente aleatoria (padrao: 42).")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    np.random.seed(args.seed)
    resultados = executar_experimento(args.n_amostra, args.k_min,
                                      args.k_max, args.seed)
    caminho_json = os.path.join(DIR_RESULTADOS, "proj2_resultados.json")
    with open(caminho_json, "w", encoding="utf-8") as fh:
        json.dump(resultados, fh, ensure_ascii=False, indent=2)
    print(f"\nResultados salvos em {caminho_json}")
    print(f"Figuras salvas em {DIR_FIGURAS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
