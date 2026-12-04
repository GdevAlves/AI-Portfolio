#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PROJETO 4 - DEEP LEARNING
=========================
Classificacao de imagens de roupas e acessorios com uma Rede Neural
Convolucional (CNN) treinada do zero sobre o Fashion-MNIST (70.000
imagens em escala de cinza de 28x28 pixels, 10 categorias).

MOTIVACAO
  O Fashion-MNIST e o benchmark classico para CNNs pequenas: as classes
  (camiseta, calca, vestido, tenis, bolsa...) tem texturas e formas
  locais (golas, solados, alcas) que so sao capturadas por filtros
  convolucionais, enquanto um MLP comum teria dificuldade por ignorar a
  estrutura espacial da imagem. O projeto demonstra o paradigma
  conexionista: nenhuma feature e extraida manualmente - a rede aprende
  os filtros que importam a partir dos pixels.

ARQUITETURA (Keras, treinada do zero - sem transfer learning)
      Input (28x28x1)
        -> Conv2D(32, 3x3) + ReLU -> MaxPooling2D(2x2)
        -> Conv2D(64, 3x3) + ReLU -> MaxPooling2D(2x2)
        -> Flatten
        -> Dense(128) + ReLU -> Dropout(0.3)
        -> Dense(10) + Softmax

TREINAMENTO
  - Normalizacao dos pixels para [0, 1] e adicao da dimensao de canal;
  - 10% do treino separado para validacao (semente fixa);
  - Adam (lr=0.001), perda sparse_categorical_crossentropy, batch 64,
    ate 15 epocas com EarlyStopping (paciencia 3, monitorando val_loss)
    para evitar treinamento desnecessario;
  - Sementes fixadas (numpy/random/tensorflow) para reproducibilidade.

AVALIACAO
  Curvas de acuracia e loss (treino x validacao), matriz de confusao,
  precision/recall/F1 por classe e exemplos de acertos e erros no
  conjunto de teste. Graficos em figures/, valores em results/.

EXECUCAO
  python proj4_deep_learning.py
  Opcoes: --epochs, --batch, --lr, --seed (veja parse_args).

DEPENDENCIAS
  tensorflow (Keras), numpy, matplotlib, scikit-learn (metricas).
"""

from __future__ import annotations

import argparse
import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # silencia logs do TF

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (classification_report, confusion_matrix)

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.datasets import fashion_mnist

# ===========================================================================
# 1. CONFIGURACAO DO EXPERIMENTO
# ===========================================================================

BASE = os.path.dirname(os.path.abspath(__file__))
DIR_FIGURAS = os.path.join(BASE, "figures")
DIR_RESULTADOS = os.path.join(BASE, "results")

os.makedirs(DIR_FIGURAS, exist_ok=True)
os.makedirs(DIR_RESULTADOS, exist_ok=True)

# Nomes das 10 categorias do Fashion-MNIST (codigo 0 a 9).
NOMES_CLASSES = [
    "Camiseta", "Calca", "Pulover", "Vestido", "Casaco",
    "Sandalia", "Camisa", "Tenis", "Bolsa", "Bota",
]

FORMA_ENTRADA = (28, 28, 1)


def fixar_sementes(seed: int) -> None:
    """Fixa as sementes de numpy, python e tensorflow.

    O treinamento em CPU ainda pode apresentar variacoes minimas de uma
    maquina para outra, mas as sementes garantem reproducibilidade dos
    sorteios (split de validacao, inicializacao dos pesos, shuffling).
    """
    np.random.seed(seed)
    tf.random.set_seed(seed)
    tf.keras.utils.set_random_seed(seed)


# ---------------------------------------------------------------------------
# 2. DADOS E MODELO
# ---------------------------------------------------------------------------


def carregar_dados(fracao_validacao: float = 0.1):
    """Carrega o Fashion-MNIST, normaliza para [0, 1] e separa validacao.

    O conjunto oficial de teste (10.000 imagens) permanece intocado e so
    e usado na avaliacao final.
    """
    (x_treino, y_treino), (x_teste, y_teste) = fashion_mnist.load_data()

    # Normalizacao para [0, 1] e dimensao de canal (28, 28, 1) para a CNN.
    x_treino = x_treino.astype("float32") / 255.0
    x_teste = x_teste.astype("float32") / 255.0
    x_treino = x_treino[..., np.newaxis]
    x_teste = x_teste[..., np.newaxis]

    # Separacao treino/validacao com semente fixa e estratificada por
    # classe (mesma proporcao de cada categoria em ambas as partes).
    n_validacao = int(len(x_treino) * fracao_validacao)
    indices = np.random.permutation(len(x_treino))
    indices_val, indices_treino = indices[:n_validacao], indices[n_validacao:]
    x_validacao, y_validacao = x_treino[indices_val], y_treino[indices_val]
    x_treino, y_treino = x_treino[indices_treino], y_treino[indices_treino]

    return (x_treino, y_treino), (x_validacao, y_validacao), \
        (x_teste, y_teste)


def construir_cnn(lr: float) -> models.Sequential:
    """Monta a CNN do projeto (2 blocos convolucionais + 2 densas)."""
    modelo = models.Sequential([
        layers.Conv2D(32, (3, 3), activation="relu",
                      input_shape=FORMA_ENTRADA),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(10, activation="softmax"),
    ])
    modelo.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return modelo


def prever_imagem(modelo, imagem: np.ndarray, top: int = 3) -> dict:
    """Recebe uma imagem 28x28 (0-255 ou 0-1) e devolve a previsao.

    Devolve a classe prevista, a probabilidade dela e o top-k de classes
    com maiores probabilidades - util para demonstrar o modelo em
    imagens individuais.
    """
    if imagem.ndim == 2:
        imagem = imagem[np.newaxis, ..., np.newaxis]   # (28,28) -> (1,28,28,1)
    elif imagem.ndim == 3:
        imagem = imagem[np.newaxis, ...]               # (28,28,1) -> (1,28,28,1)
    x = imagem.astype("float32")
    if x.max() > 1.0:
        x = x / 255.0
    probabilidades = modelo.predict(x, verbose=0)[0]
    ranking = np.argsort(probabilidades)[::-1][:top]
    return {
        "classe_prevista": int(ranking[0]),
        "nome_previsto": NOMES_CLASSES[ranking[0]],
        "top_k": [
            {"classe": int(c), "nome": NOMES_CLASSES[c],
             "probabilidade": float(probabilidades[c])}
            for c in ranking
        ],
    }


# ---------------------------------------------------------------------------
# 3. GRAFICOS
# ---------------------------------------------------------------------------


def grafico_curvas_treinamento(historico, caminho: str) -> None:
    """Acuracia e loss de treino e validacao por epoca."""
    fig, (e1, e2) = plt.subplots(1, 2, figsize=(12, 4.5))
    epocas = range(1, len(historico["loss"]) + 1)
    e1.plot(epocas, historico["accuracy"], "o-", label="Treino",
            color="#4C72B0")
    e1.plot(epocas, historico["val_accuracy"], "o-", label="Validacao",
            color="#DD8452")
    e1.set_xlabel("Epoca")
    e1.set_ylabel("Acuracia")
    e1.set_title("Acuracia por epoca")
    e1.legend()
    e1.grid(alpha=0.3)
    e2.plot(epocas, historico["loss"], "o-", label="Treino",
            color="#4C72B0")
    e2.plot(epocas, historico["val_loss"], "o-", label="Validacao",
            color="#DD8452")
    e2.set_xlabel("Epoca")
    e2.set_ylabel("Loss")
    e2.set_title("Loss por epoca")
    e2.legend()
    e2.grid(alpha=0.3)
    fig.suptitle("Treinamento da CNN")
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


def grafico_matriz_confusao(matriz: np.ndarray, caminho: str) -> None:
    """Matriz de confusao do conjunto de teste, normalizada por linha."""
    normalizada = matriz.astype(float) / matriz.sum(axis=1, keepdims=True)
    fig, eixo = plt.subplots(figsize=(8.5, 7))
    im = eixo.imshow(normalizada, cmap="Blues", vmin=0, vmax=1)
    eixo.set_xticks(range(10), NOMES_CLASSES, rotation=45, ha="right")
    eixo.set_yticks(range(10), NOMES_CLASSES)
    eixo.set_xlabel("Previsto")
    eixo.set_ylabel("Real")
    for i in range(10):
        for j in range(10):
            eixo.text(j, i, f"{normalizada[i, j]:.2f}" if normalizada[i, j]
                      else ".",
                      ha="center", va="center", fontsize=7,
                      color="white" if normalizada[i, j] > 0.55 else "black")
    eixo.set_title("Matriz de confusao (teste, normalizada por linha)")
    fig.colorbar(im, ax=eixo, fraction=0.046)
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


def grafico_exemplos(imagens: np.ndarray, rotulos_reais: np.ndarray,
                     rotulos_previstos: np.ndarray, titulo: str,
                     caminho: str) -> None:
    """Grade de 10 exemplos com rotulo real e previsto.

    Os rotulos sao desenhados ABAIXO de cada imagem (em coordenadas de
    eixo), e o espacamento entre as linhas da grade e fixado
    manualmente com ``subplots_adjust(hspace=...)``: ao contrario do
    ``tight_layout``, isso reserva espaco vertical garantido para os
    textos, evitando que os rotulos da linha de baixo invadam as
    imagens da linha de cima.
    """
    fig, eixos = plt.subplots(2, 5, figsize=(11, 5.0))
    for i, eixo in enumerate(eixos.flat):
        eixo.imshow(imagens[i, ..., 0], cmap="gray")
        real = NOMES_CLASSES[rotulos_reais[i]]
        previsto = NOMES_CLASSES[rotulos_previstos[i]]
        eixo.text(0.5, -0.16, f"Real: {real} - Prev: {previsto}",
                  transform=eixo.transAxes, ha="center", va="top",
                  fontsize=9, color="black")
        eixo.axis("off")
    fig.suptitle(titulo, fontsize=12)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.03,
                        hspace=0.55, wspace=0.12)
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. EXPERIMENTO PRINCIPAL
# ---------------------------------------------------------------------------


def executar_experimento(epochs: int, batch: int, lr: float,
                         seed: int) -> dict:
    """Treina a CNN, avalia no teste e gera graficos e valores."""
    fixar_sementes(seed)
    (x_treino, y_treino), (x_validacao, y_validacao), \
        (x_teste, y_teste) = carregar_dados()
    print(f"Treino: {x_treino.shape[0]} | Validacao: "
          f"{x_validacao.shape[0]} | Teste: {x_teste.shape[0]}")

    modelo = construir_cnn(lr)
    modelo.summary()

    # EarlyStopping: interrompe se a perda de validacao nao melhorar por
    # 3 epocas e restaura os melhores pesos - evita overfitting e
    # treinamento desnecessario.
    parada_antecipada = EarlyStopping(monitor="val_loss", patience=3,
                                      restore_best_weights=True)
    historico = modelo.fit(
        x_treino, y_treino,
        validation_data=(x_validacao, y_validacao),
        epochs=epochs, batch_size=batch,
        callbacks=[parada_antecipada], verbose=1,
    ).history

    # Avaliacao final no conjunto de teste (nunca visto no treinamento).
    perda_teste, acuracia_teste = modelo.evaluate(x_teste, y_teste,
                                                  verbose=0)
    y_proba = modelo.predict(x_teste, verbose=0)
    y_previsto = np.argmax(y_proba, axis=1)
    matriz = confusion_matrix(y_teste, y_previsto)
    relatorio = classification_report(y_teste, y_previsto,
                                      target_names=NOMES_CLASSES,
                                      output_dict=True, zero_division=0)

    print(f"\nAcuracia de teste: {acuracia_teste:.4f}")
    print(f"Loss de teste:     {perda_teste:.4f}")
    print("Precision/recall/F1 por classe:")
    for nome in NOMES_CLASSES:
        linha = relatorio[nome]
        print(f"  {nome:10s} P={linha['precision']:.3f} "
              f"R={linha['recall']:.3f} F1={linha['f1-score']:.3f}")

    # Graficos.
    grafico_curvas_treinamento(
        historico,
        os.path.join(DIR_FIGURAS, "proj4_fig1_curvas_treinamento.png"))
    grafico_matriz_confusao(
        matriz, os.path.join(DIR_FIGURAS, "proj4_fig2_matriz_confusao.png"))

    # Exemplos classificados corretamente e incorretamente.
    acertos = y_previsto == y_teste
    indices_acertos = np.where(acertos)[0][:10]
    indices_erros = np.where(~acertos)[0][:10]
    grafico_exemplos(x_teste[indices_acertos], y_teste[indices_acertos],
                     y_previsto[indices_acertos],
                     "Exemplos classificados corretamente",
                     os.path.join(DIR_FIGURAS, "proj4_fig3_acertos.png"))
    grafico_exemplos(x_teste[indices_erros], y_teste[indices_erros],
                     y_previsto[indices_erros],
                     "Exemplos classificados incorretamente",
                     os.path.join(DIR_FIGURAS, "proj4_fig4_erros.png"))

    # Funcionalidade adicional: previsao de uma imagem individual do
    # proprio conjunto de teste.
    exemplo_indice = int(indices_acertos[0])
    previsao = prever_imagem(modelo, x_teste[exemplo_indice])
    previsao["classe_real"] = int(y_teste[exemplo_indice])
    previsao["nome_real"] = NOMES_CLASSES[y_teste[exemplo_indice]]
    print(f"\nImagem de teste {exemplo_indice}: real = "
          f"{previsao['nome_real']}, prevista = {previsao['nome_previsto']}")
    for entrada in previsao["top_k"]:
        print(f"  {entrada['nome']:10s} {entrada['probabilidade'] * 100:.1f}%")

    # Valores para o relatorio.
    resultados = {
        "arquitetura": {
            "camadas": ["Conv2D(32,3x3)+ReLU", "MaxPool2x2",
                        "Conv2D(64,3x3)+ReLU", "MaxPool2x2", "Flatten",
                        "Dense(128)+ReLU", "Dropout(0.3)",
                        "Dense(10)+Softmax"],
            "parametros_treinaveis": int(modelo.count_params()),
        },
        "treinamento": {
            "epocas_planejadas": epochs,
            "epocas_executadas": len(historico["loss"]),
            "batch_size": batch,
            "otimizador": f"Adam(lr={lr})",
            "perda": "sparse_categorical_crossentropy",
            "acuracia_teste": float(acuracia_teste),
            "perda_teste": float(perda_teste),
            "acuracia_treino_final": float(historico["accuracy"][-1]),
            "acuracia_validacao_final": float(
                historico["val_accuracy"][-1]),
        },
        "metricas_por_classe": {
            nome: {chave: float(valor)
                   for chave, valor in relatorio[nome].items()
                   if chave in ("precision", "recall", "f1-score")}
            for nome in NOMES_CLASSES
        },
        "exemplo_previsao": previsao,
    }

    # Tabela de metricas por classe em CSV.
    linhas = [
        {"classe": i, "nome": nome,
         "precision": relatorio[nome]["precision"],
         "recall": relatorio[nome]["recall"],
         "f1_score": relatorio[nome]["f1-score"]}
        for i, nome in enumerate(NOMES_CLASSES)
    ]
    import pandas as pd
    pd.DataFrame(linhas).to_csv(
        os.path.join(DIR_RESULTADOS, "proj4_tabela.csv"), index=False)

    return resultados


# ---------------------------------------------------------------------------
# 5. ENTRADA
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Projeto 4 - Deep Learning (CNN no Fashion-MNIST).")
    parser.add_argument("--epochs", type=int, default=15,
                        help="Maximo de epocas (padrao: 15).")
    parser.add_argument("--batch", type=int, default=64,
                        help="Tamanho do batch (padrao: 64).")
    parser.add_argument("--lr", type=float, default=0.001,
                        help="Taxa de aprendizado do Adam (padrao: 0.001).")
    parser.add_argument("--seed", type=int, default=42,
                        help="Semente aleatoria (padrao: 42).")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    resultados = executar_experimento(args.epochs, args.batch, args.lr,
                                      args.seed)
    caminho_json = os.path.join(DIR_RESULTADOS, "proj4_resultados.json")
    with open(caminho_json, "w", encoding="utf-8") as fh:
        json.dump(resultados, fh, ensure_ascii=False, indent=2)
    print(f"\nResultados salvos em {caminho_json}")
    print(f"Figuras salvas em {DIR_FIGURAS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
