# Parte 4 — Aprendizado de Máquina

Quatro projetos, um por paradigma de aprendizado de máquina, conforme o
Plano de Ensino (FGA0221 – Inteligência Artificial, 2º/2026):

| Arquivo | Paradigma | Conteúdo |
|---|---|---|
| `proj1_supervisionado.py` | Supervisionado | Random Forest vs. Regressão Logística (Employee Satisfaction Index) |
| `proj2_nao_supervisionado.py` | Não supervisionado | K-Means em características sonoras do Spotify Tracks |
| `proj3_reforco.py` | Reforço | Q-Learning tabular para semáforo de cruzamento (simulação) |
| `proj4_deep_learning.py` | Deep Learning | CNN (Keras/TensorFlow) no Fashion-MNIST |

## Como executar

Requer Python 3.12+ com numpy, pandas, matplotlib, scikit-learn e
tensorflow (o ambiente usado foi um venv gerenciado por `uv`).

```bash
python proj1_supervisionado.py      # figuras e valores em figures/ e results/
python proj2_nao_supervisionado.py
python proj3_reforco.py             # ~1 minuto (treinamento + avaliação)
python proj4_deep_learning.py       # ~3 minutos em CPU
```

Cada script aceita argumentos opcionais (veja `--help`) e é comentado em
português. Todos usam sementes fixas para reproducibilidade.

## Datasets

- **Employee Satisfaction Index** (Kaggle, fictício): `data/Employee Satisfaction Index.csv` (incluído no repositório).
- **Spotify Tracks** (Kaggle, 114.000 faixas): baixar para `data/` antes de executar o projeto 2 (arquivo grande, fora do git):

```bash
curl -L -o data/spotify_tracks_dataset.csv \
  https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset/resolve/main/dataset.csv
```

- **Fashion-MNIST**: baixado automaticamente pelo Keras na primeira execução (cache em `~/.keras`).

## Relatório

`relatorio_parte4_ml_IA.md` (fonte) e `relatorio_parte4_ml_IA.pdf`
(gerado a partir do markdown, via HTML + LibreOffice).
