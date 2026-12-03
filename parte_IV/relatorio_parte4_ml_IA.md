# Portfólio — Parte 4: Aprendizado de Máquina

---

| Campo | Informação |
|---|---|
| **Autor** | Gabriel Alves |
| **Matrícula** | 241025523 |
| **Disciplina** | FGA0221 – Inteligência Artificial |
| **Professor** | Fabiano Araujo Soares |
| **Turma** | T01 — 2º/2026 |
| **Data de entrega** | 08/12/2026 |

---

## Sumário

1. [Introdução](#1-introdução)
   - 1.1 [Organização do Relatório](#11-organização-do-relatório)
2. [Projetos](#2-projetos)
   - 2.1 [Projeto 1: Aprendizado Supervisionado](#21-projeto-1-aprendizado-supervisionado)
   - 2.2 [Projeto 2: Aprendizado Não Supervisionado](#22-projeto-2-aprendizado-não-supervisionado)
   - 2.3 [Projeto 3: Aprendizado por Reforço](#23-projeto-3-aprendizado-por-reforço)
   - 2.4 [Projeto 4: Deep Learning](#24-projeto-4-deep-learning)
3. [Considerações Finais Gerais](#3-considerações-finais-gerais)
4. [Referências Bibliográficas](#referências-bibliográficas)

---

## 1 Introdução

Este relatório integra a **Parte 4 do Portfólio** da disciplina FGA0221 – Inteligência Artificial (2º/2026), conforme o Plano de Ensino do Prof. Fabiano Araujo Soares. O tema desta parte é **Aprendizado de Máquina**, cobrindo os quatro principais paradigmas: aprendizado supervisionado (sem redes neurais), aprendizado não supervisionado, aprendizado por reforço e arquiteturas de Deep Learning.

Cada um dos quatro projetos a seguir é acompanhado de: (i) descrição do problema, (ii) descrição detalhada do algoritmo desenvolvido, (iii) resultados com imagens e valores e (iv) considerações finais. Os arquivos Python comentados são entregues em conjunto, nomeados conforme indicado ao início de cada seção.

### 1.1 Organização do Relatório

O relatório está estruturado em quatro seções principais, uma por projeto:

- **Projeto 1** — Aprendizado Supervisionado (sem redes neurais) &nbsp;&nbsp;`proj1_supervisionado.py`
- **Projeto 2** — Aprendizado Não Supervisionado &nbsp;&nbsp;`proj2_nao_supervisionado.py`
- **Projeto 3** — Aprendizado por Reforço &nbsp;&nbsp;`proj3_reforco.py`
- **Projeto 4** — Deep Learning &nbsp;&nbsp;`proj4_deep_learning.py`

---

## 2 Projetos

---

### 2.1 Projeto 1: Aprendizado Supervisionado

> **Arquivo:** `proj1_supervisionado.py`

#### Descrição do Problema

O projeto desenvolve um classificador para prever a **satisfação profissional** de um funcionário (satisfeito ou insatisfeito) a partir de características pessoais, profissionais e da vaga ocupada. A motivação é um sistema conceitual de apoio à decisão para processos seletivos de RH: dado o perfil de um candidato e as condições da vaga, estimar a probabilidade de ele ficar satisfeito.

O dataset é o **Employee Satisfaction Index** (Kaggle), um conjunto **fictício** de 500 registros com 13 atributos: `age`, `Dept`, `location`, `education`, `recruitment_type`, `job_level` (1–5), `rating` (1–5), `onsite`, `awards`, `certifications`, `salary` e o alvo binário `satisfied` (263 positivos e 237 negativos — classes balanceadas). `emp_id` é apenas um identificador e foi removido. Como o dataset representa funcionários existentes, e não candidatos, a aplicação a processos seletivos é uma **simulação conceitual**, e não um modelo validado de comportamento real.

O problema é uma classificação binária tabular; foram escolhidos dois algoritmos clássicos: **Regressão Logística** como baseline linear e **Random Forest** como modelo principal (ensemble de árvores de decisão), comparados a um **classificador majoritário** que sempre prevê a classe mais frequente.

#### Algoritmo Desenvolvido

A implementação usa `pandas`, `numpy` e `scikit-learn`. O pré-processamento é encapsulado em um único `Pipeline` com `ColumnTransformer`: `OneHotEncoder` para as quatro variáveis categóricas (`Dept`, `location`, `education`, `recruitment_type`) e `StandardScaler` para as sete numéricas. Encapsular o pré-processamento no pipeline garante que a padronização e o encoding sejam ajustados **apenas no treino**, eliminando vazamento de dados para o teste.

Os dados foram divididos de forma **estratificada** em 80% treino / 20% teste com semente fixa (42), preservando a proporção das classes. A Regressão Logística usou `max_iter=1000`; a Random Forest usou 200 árvores com semente fixa — parâmetros simples e reproduzíveis, sem busca extensa de hiperparâmetros. Foram medidas acurácia, precisão, recall, F1-score, matriz de confusão, curva ROC/AUC e, para a Random Forest, a importância das características.

#### Resultados

A Tabela 1 resume o desempenho no conjunto de teste.

| Modelo | Acurácia | Precisão | Recall | F1-score | AUC |
|---|---|---|---|---|---|
| Baseline majoritário | 0.530 | 0.530 | 1.000 | 0.693 | 0.500 |
| Regressão Logística | 0.430 | 0.467 | 0.528 | 0.496 | 0.430 |
| Random Forest | 0.510 | 0.531 | 0.642 | 0.581 | 0.492 |

*Tabela 1 — Métricas dos modelos no conjunto de teste (100 exemplos).*

![Figura 1 — Matrizes de confusão dos três modelos no conjunto de teste.](figures/proj1_fig1_confusao.png)

![Figura 2 — Curvas ROC dos modelos treinados.](figures/proj1_fig2_roc.png)

**Nenhum modelo supera o baseline majoritário**: a Random Forest alcança 0.510 de acurácia e AUC 0.492, e a Regressão Logística fica até abaixo do acaso (0.430). A explicação aparece na análise dos dados: as correlações de Pearson entre cada feature numérica e o alvo são todas próximas de zero (Figura 4), com máximo em `rating` (+0.093). As taxas de satisfação por categoria também são quase idênticas entre si (todas entre 0.46 e 0.57). Ou seja, o dataset fictício foi gerado **sem associação real** entre as características e a satisfação — o alvo é, na prática, aleatório.

![Figura 3 — Importância das características segundo a Random Forest.](figures/proj1_fig3_importancia.png)

![Figura 4 — Correlação das características numéricas com o alvo.](figures/proj1_fig4_correlacoes.png)

A Figura 3 reforça o achado: como não há sinal para aprender, a "importância" atribuída pela floresta distribui-se quase uniformemente entre as features (e depende de ruído). Por fim, a funcionalidade de previsão individual exemplifica o uso conceitual do sistema: para um candidato fictício (24 anos, Technology, Suburb, UG, Referral, job_level 2, rating 4, com certificação), o modelo prevê *Insatisfeito* com 58% de probabilidade — valor que, dadas as limitações dos dados, não deve ser interpretado como evidência de comportamento real.

#### Considerações Finais

O resultado central do projeto é, ironicamente, a **ausência de resultado preditivo**: nenhuma característica do dataset se associa à satisfação. Isso tem duas lições metodológicas importantes. Primeiro, o trade-off viés-variância não é o gargalo aqui — modelos mais complexos (Random Forest) não ganham nada sobre o baseline porque não há padrão a extrair. Segundo, a experimentação honesta protege contra conclusões enganosas: um analista que reportasse apenas a precisão de 0.53 da floresta poderia apresentar o modelo como "moderadamente útil", quando ele é indistinguível de adivinhação.

Limitações conhecidas: o dataset é fictício e pequeno (500 linhas), e a métrica AUC com poucos exemplos é ruidosa. Extensões naturais seriam repetir a análise com dados reais de RH (ex.: o dataset de *attrition* da IBM), validar por validação cruzada estratificada e calibrar as probabilidades com `CalibratedClassifierCV`. A função de previsão implementada (`prever_candidato`) já está preparada para receber futuramente os dados da vaga, sem inventar variáveis inexistentes.

---

### 2.2 Projeto 2: Aprendizado Não Supervisionado

> **Arquivo:** `proj2_nao_supervisionado.py`

#### Descrição do Problema

O projeto identifica **grupos de músicas com características sonoras semelhantes** sem usar rótulos: o algoritmo deve descobrir sozinho, a partir de nove atributos de áudio (danceability, energy, loudness, speechiness, acousticness, instrumentalness, liveness, valence e tempo), padrões de organização do catálogo. A motivação prática é a de plataformas de streaming, que precisam organizar milhões de faixas independentemente dos rótulos fornecidos pelas gravadoras.

O dataset é o **Spotify Tracks** (Kaggle), com 114.000 faixas e 125 gêneros. Foi usada uma **amostra de 15.000 faixas** com semente fixa (42) — o dataset completo é processável, mas a amostra torna o experimento reprodutível e rápido sem alterar as conclusões. A coluna `track_genre` foi preservada **fora do treinamento**, apenas para validar os agrupamentos: o rótulo é usado como "verdade de referência" externa, não como entrada do K-Means.

#### Algoritmo Desenvolvido

A implementação usa `pandas`, `numpy` e `scikit-learn`. As nove features foram padronizadas com `StandardScaler` — essencial porque o K-Means minimiza distâncias euclidianas e variáveis com escalas diferentes (tempo em BPM vs. loudness em dB) dominariam o cálculo. Em seguida, o **K-Means** foi executado para k de 2 a 10, com 10 inicializações por valor (`n_init=10`) e semente fixa.

A escolha de k combinou dois critérios clássicos, ambos calculados e reportados: o **método do cotovelo** (inércia) e o **Silhouette Score**. Como o máximo absoluto de silhueta ocorre em k=2 — divisão trivial que quase sempre é favorecida —, o critério adotado foi o ponto de maior distância perpendicular à reta entre os extremos da curva de inércia (regra geométrica reprodutível), que indicou **k=6**, com silhueta 0.195, próxima ao platô. O PCA (2 componentes) foi usado **apenas para visualização**; o modelo agrupa no espaço original de 9 dimensões.

#### Resultados

![Figura 1 — Método do cotovelo e Silhouette score para k = 2 a 10.](figures/proj2_fig1_cotovelo_silhueta.png)

![Figura 2 — Projeção PCA das 15.000 músicas, colorida por cluster.](figures/proj2_fig2_pca_clusters.png)

A Figura 1 mostra a inércia decaindo suavemente (sem cotovelo abrupto — esperado em dados contínuos) e a silhueta com máximo em k=2 (0.263) e platô em torno de 0.18–0.20. O k=6 escolhido está no platô. A projeção PCA (Figura 2) explica 47.8% da variância em duas dimensões e revela grupos coerentes, ainda que com fronteiras suaves — a silhueta modesta (0.195) indica que o espaço de áudio do Spotify é contínuo, sem separação rígida entre grupos.

A distribuição por cluster (Figura 3) mostra tamanhos desiguais (de 143 a 5.489 faixas), e o perfil sonoro (Figura 4, médias padronizadas) permite interpretar cada grupo:

![Figura 3 — Distribuição das músicas por cluster.](figures/proj2_fig3_distribuicao.png)

| Cluster | Tamanho | Perfil sonoro dominante | Gêneros mais frequentes |
|---|---|---|---|
| 0 | 1.032 | Acústico e instrumental (acousticness 0.82, instrumentalness 0.80, baixa energia) | sleep, new-age, classical, ambient, piano |
| 1 | 5.489 | Dançante e alegre (danceability 0.70, valence 0.68) | latino, dancehall, reggaeton, reggae |
| 2 | 1.086 | Gravada ao vivo (liveness 0.73, alta energia) | pagode, sertanejo, samba, mpb, gospel |
| 3 | 3.218 | Acústica suave (acousticness 0.68, energia 0.38) | tango, jazz, romance, cantopop, honky-tonk |
| 4 | 4.032 | Intensa e "pesada" (energy 0.82, tempo 138 BPM, valence 0.31) | grindcore, black-metal, death-metal, hardstyle, dubstep |
| 5 | 143 | Falada (speechiness 0.86) | comedy, kids, children |

*Tabela 1 — Perfil interpretativo dos 6 clusters.*

![Figura 4 — Perfil sonoro (médias padronizadas) por cluster.](figures/proj2_fig4_perfil.png)

![Figura 5 — Distribuição dos gêneros mais frequentes entre os clusters (%).](figures/proj2_fig5_generos.png)

A Figura 5 confirma a coerência: gêneros como metal concentram-se quase totalmente no cluster 4 e *comedy* no cluster 5, enquanto gêneros amplos (pop, rock) se espalham por vários clusters. O **Adjusted Rand Index** entre clusters e os 114 gêneros é 0.014: baixo porque a granularidade de 114 rótulos não corresponde à estrutura natural dos dados — o agrupamento não "erra" os gêneros, ele organiza o catálogo em um nível mais grosso. A funcionalidade adicional (`prever_cluster`) classificou uma música hipotética (energia 0.80, tempo 120 BPM, dançável) no cluster 1, coerente com seu perfil.

#### Considerações Finais

O K-Means encontrou **grupos interpretáveis sem nenhum rótulo**, o que demonstra o valor do aprendizado não supervisionado para exploração de catálogos. As limitações são as clássicas do algoritmo: sensibilidade à escala (mitigada pela padronização) e à inicialização (mitigada por `n_init=10`), necessidade de fixar k a priori e suposição implícita de clusters esféricos — a silhueta modesta sugere que a estrutura dos dados é difusa, não falha do algoritmo. Extensões naturais: usar PCA como entrada para reduzir ruído, comparar com DBSCAN (que não exige k e captura densidades irregulares) ou agrupar por supercategorias de gênero (ex.: "metal" em vez de 10 subgêneros) para elevar a concordância externa.

---

### 2.3 Projeto 3: Aprendizado por Reforço

> **Arquivo:** `proj3_reforco.py`

#### Descrição do Problema

O projeto treina um **agente que controla o semáforo de um cruzamento de quatro vias**, decidindo a cada segundo se mantém ou troca o sinal verde para reduzir filas e tempo de espera. Diferentemente do semáforo convencional (tempos fixos), o agente adapta a decisão ao estado do trânsito. O ambiente é inteiramente simulado em Python/numpy — sem dados reais de trânsito —, o que permite controlar todas as condições experimentais.

O cruzamento tem **duas fases** (Norte-Sul e Leste-Oeste verdes, com as vias de uma fase operando juntas) e avança em passos de 1 segundo: veículos chegam às vias (distribuição de **Poisson**), o agente observa o estado, decide manter ou trocar a fase, os veículos da fase verde avançam (1 veículo por via por segundo) e a recompensa é calculada, com **tempo mínimo de verde** de 5 s como restrição de segurança.

O problema é um **MDP**: estado = tupla discretizada `(fila_NS, fila_EW, fase_atual, duração_da_fase)` — filas em 4 faixas (0–2, 3–5, 6–10, >10) e duração em 4 faixas (0–5, 6–10, 11–20, >20), totalizando 128 estados; ações = manter (0) ou trocar (1); recompensa por passo `R = −(fila_NS + fila_EW) − λ·1(troca)`, com λ = 1 desestimulando alternâncias excessivas. A discretização mantém o Q-Learning tabular viável.

#### Algoritmo Desenvolvido

Foi implementado **Q-Learning tabular** com atualização `Q(s,a) ← Q(s,a) + α[r + γ·max Q(s′,·) − Q(s,a)]`, α = 0.1, γ = 0.95, estratégia **ε-greedy** com ε decaindo de 1.0 a 0.01 (fator 0.995 por episódio) e 5.000 episódios de 600 segundos. O agente foi treinado em **três cenários** com taxas Poisson configuráveis: A — fluxo equilibrado (0.25 veíc./s por via); B — assimétrico (NS 0.40, EW 0.10); C — horário de pico (fluxo sobe de 0.20 para 0.45 na segunda metade).

O ponto metodológico central é a **avaliação**: o agente não é julgado pela recompensa de treinamento. As três estratégias — **semáforo fixo** (alterna a cada 30 s), **heurística** (troca quando a fila da fase verde esvazia e a outra tem veículos) e **Q-Learning** (política gulosa, sem exploração) — foram avaliadas em **30 episódios independentes** com as mesmas sementes de chegada, de modo que as diferenças decorrem apenas da política. Mediram-se espera média por veículo (Lei de Little), fila média, veículos atendidos, espera acumulada, número de trocas e o desequilíbrio NS/EW.

#### Resultados

![Figura 1 — Recompensa média por episódio durante o treinamento do Q-Learning.](figures/proj3_fig1_recompensa.png)

A Figura 1 mostra o aprendizado: nos três cenários a recompensa média sai de −2.4/−4.7/−8.2 e converge para −2.2/−2.1/−4.3, respectivamente. A Tabela 1 resume a avaliação comparativa.

| Estratégia | Cenário | Espera média (s) | Fila média | Fila NS | Fila EW | Trocas |
|---|---|---|---|---|---|---|
| Fixo | A — equilibrado | 10.29 | 10.00 | 4.82 | 5.18 | 19.0 |
| Fixo | B — assimétrico | 11.83 | 11.20 | 9.51 | 1.69 | 19.0 |
| Fixo | C — pico | 13.12 | 16.37 | 8.00 | 8.36 | 19.0 |
| Heurística | A | 1.93 | 1.92 | 0.94 | 0.98 | 114.3 |
| Heurística | B | 1.89 | 1.87 | 1.50 | 0.37 | 96.2 |
| Heurística | C | 3.49 | 4.49 | 2.20 | 2.29 | 98.4 |
| Q-Learning | A | 2.00 | 1.99 | 0.98 | 1.01 | 107.8 |
| Q-Learning | B | 1.99 | 1.96 | 0.99 | 0.96 | 58.5 |
| Q-Learning | C | 4.03 | 5.17 | 2.87 | 2.30 | 105.1 |

*Tabela 1 — Avaliação das três estratégias nos três cenários (médias de 30 episódios).*

![Figura 2 — Espera média por veículo: comparação entre estratégias.](figures/proj3_fig2_espera.png)

![Figura 3 — Fila média: comparação entre estratégias.](figures/proj3_fig3_filas.png)

Três achados merecem destaque. Primeiro, o semáforo fixo é dominado em todos os cenários: esperas de 10 a 13 s contra 2 a 4 s das políticas adaptativas. Segundo, o **Q-Learning praticamente iguala a heurística especializada** (2.00 vs. 1.93 s em A; 1.99 vs. 1.89 s em B; 4.03 vs. 3.49 s em C) **sem nenhuma regra manual**: a política foi aprendida apenas da recompensa. Terceiro, no cenário assimétrico o agente realiza 58 trocas contra 96 da heurística — desempenho equivalente com ~40% menos alternâncias — e prioriza a direção carregada (fila NS 0.99 vs. 1.50 da heurística). Em nenhum cenário houve favorecimento sistemático de uma via sobre a outra.

![Figura 4 — Evolução das filas em um episódio do cenário de pico (C).](figures/proj3_fig4_evolucao_filas.png)

![Figura 5 — Retrato do cruzamento sob a política aprendida (t = 600 s, cenário C).](figures/proj3_fig5_cruzamento.png)

#### Considerações Finais

O resultado é metodologicamente honesto: o Q-Learning **converge** (Figura 1) e alcança desempenho próximo de uma heurística que já codifica a solução "óbvia" do problema — o agente descobriu sozinho, a partir de uma recompensa escalar, uma política que um engenheiro escreveria à mão. O pequeno déficit no cenário de pico (4.03 vs. 3.49 s) é esperado: a discretização grosseira limita a precisão da tabela Q nos estados raros do pico.

Limitações: a recompensa por passo penaliza filas mesmo quando vazias, o λ fixo não distingue "boa" de "má" troca, e a discretização é artesanal. Extensões naturais incluem aproximação de função (DQN) para estados contínuos, recompensa baseada em espera real por veículo, quatro fases com conversões à esquerda e comparação com controladores otimizados (ex.: ciclo de Webster).

---

### 2.4 Projeto 4: Deep Learning

> **Arquivo:** `proj4_deep_learning.py`

#### Descrição do Problema

O projeto classifica imagens de roupas e acessórios em **dez categorias** (camiseta, calça, pulôver, vestido, casaco, sandália, camisa, tênis, bolsa, bota) usando uma **Rede Neural Convolucional (CNN)** treinada do zero. O dataset é o **Fashion-MNIST** (Xiao et al., 2017), 70.000 imagens em escala de cinza de 28×28 pixels — 60.000 de treino e 10.000 de teste —, distribuído nativamente pelo Keras e criado como substituto do MNIST por ser reconhecidamente mais difícil.

A CNN é a arquitetura natural do problema: categorias de vestuário se distinguem por **padrões locais** (golas, listras, solados, alças) que filtros convolucionais detectam em qualquer posição da imagem. Um MLP ignoraria a estrutura espacial; a convolução a explora explicitamente. Nenhuma feature é extraída manualmente: a rede aprende os filtros a partir dos pixels — o cerne do paradigma conexionista.

#### Algoritmo Desenvolvido

A implementação usa TensorFlow/Keras. O pré-processamento é mínimo: pixels normalizados para [0, 1] e adição da dimensão de canal (28, 28, 1). O treino foi dividido em 54.000 imagens de treino e 6.000 de validação (semente fixa); o conjunto oficial de teste permaneceu intocado até a avaliação final.

A arquitetura (225.034 parâmetros treináveis) segue o padrão clássico de duas etapas convolucionais:

```
Input (28x28x1) → Conv2D(32, 3x3)+ReLU → MaxPooling2D(2x2)
→ Conv2D(64, 3x3)+ReLU → MaxPooling2D(2x2) → Flatten
→ Dense(128)+ReLU → Dropout(0.3) → Dense(10)+Softmax
```

O treinamento usou otimizador Adam (lr = 0.001), perda `sparse_categorical_crossentropy`, batch de 64, até 15 épocas e **EarlyStopping** (paciência 3, monitorando `val_loss`, restaurando os melhores pesos) para interromper o treinamento quando a validação para de melhorar — evitando tanto overfitting quanto computação desnecessária. As sementes de numpy e TensorFlow foram fixadas para reproducibilidade.

#### Resultados

O treinamento executou **11 épocas** até a parada antecipada: acurácia de treino 0.936, validação 0.905 e, no conjunto de teste, **acurácia 0.903** com loss 0.280.

![Figura 1 — Acurácia e loss de treino e validação por época.](figures/proj4_fig1_curvas_treinamento.png)

A Figura 1 mostra a convergência estável, com o pequeno afastamento entre treino e validação (≈0.03) indicando overfitting leve, contido pelo Dropout e pela parada antecipada. A matriz de confusão (Figura 2) revela onde a rede erra: as confusões concentram-se em pares visualmente próximos — *Camisa* × *Camiseta/Pulôver* (recall 0.61 para Camisa, o menor do conjunto) e, em menor grau, *Casaco* × *Pulôver* e *Bota* × *Tênis*.

![Figura 2 — Matriz de confusão do conjunto de teste (normalizada por linha).](figures/proj4_fig2_matriz_confusao.png)

| Classe | Precisão | Recall | F1-score |
|---|---|---|---|
| Camiseta | 0.786 | 0.906 | 0.842 |
| Calça | 0.991 | 0.978 | 0.984 |
| Pulôver | 0.835 | 0.873 | 0.854 |
| Vestido | 0.942 | 0.877 | 0.908 |
| Casaco | 0.817 | 0.901 | 0.857 |
| Sandália | 0.984 | 0.978 | 0.981 |
| Camisa | 0.804 | 0.614 | 0.696 |
| Tênis | 0.933 | 0.981 | 0.957 |
| Bolsa | 0.967 | 0.981 | 0.974 |
| Bota | 0.981 | 0.941 | 0.961 |

*Tabela 1 — Precision, recall e F1-score por classe no conjunto de teste.*

![Figura 3 — Exemplos classificados corretamente.](figures/proj4_fig3_acertos.png)

![Figura 4 — Exemplos classificados incorretamente.](figures/proj4_fig4_erros.png)

As Figuras 3 e 4 ilustram o comportamento qualitativo: os acertos são típicos de cada categoria, e os erros ocorrem em exemplos ambíguos (camisas de manga comprida confundidas com casacos ou pulôveres). A funcionalidade adicional `prever_imagem` devolve a classe prevista e as probabilidades: para a primeira imagem de teste, a rede prevê *Bota* com 100% de confiança — corretamente.

#### Considerações Finais

A CNN atingiu 90.3% de acurácia no teste com uma arquitetura pequena e ~2,7 minutos de treinamento em CPU, evidenciando que o paradigma convolucional extrai representações úteis mesmo em imagens de baixa resolução. O overfitting observado é leve (treino 0.936 vs. teste 0.903) e foi atenuado por Dropout e EarlyStopping; sem essas medidas, as 15 épocas previstas tenderiam a ampliar a distância treino/validação.

Limitações: as classes irmãs (camisa/camiseta/pulôver/casaco) são intrinsecamente ambíguas em 28×28 cinza — o erro concentra-se aí, não em falhas da rede; o custo computacional cresce rapidamente com o número de filtros e a resolução. Extensões naturais: data augmentation (rotações e translações), BatchNormalization, arquiteturas clássicas (LeNet-5, VGG reduzido) e — quando o dataset permitir imagens coloridas — transfer learning com redes pré-treinadas. Neste projeto, o uso de transfer learning foi deliberadamente evitado, pois o objetivo é demonstrar o treinamento completo de uma CNN no próprio dataset.

---

## 3 Considerações Finais Gerais

Os quatro projetos ilustram, cada um à sua maneira, o papel dos dados em aprendizado de máquina. O **supervisionado** mostrou que nenhum algoritmo extrai padrão onde não existe associação entre features e alvo — o modelo honesto que reporta "não há sinal" vale mais que um classificador superestimado. O **não supervisionado** revelou estrutura latente (seis "famílias sonoras" interpretáveis) sem nenhum rótulo, com o trade-off de que a avaliação externa depende de rótulos que o algoritmo não viu. O **reforço** demonstrou que um agente aprende, a partir de uma recompensa escalar, uma política comparável a uma heurística especializada — com a disciplina experimental de comparar sob as mesmas condições e de não confundir recompensa de treinamento com desempenho real. O **deep learning** alcançou 90% de acurácia com uma CNN que descobriu sozinha os filtros relevantes, ao custo de maior computação e menor interpretabilidade.

O contraste entre os paradigmas resume o estado da arte: métodos tabulares clássicos são interpretáveis e baratos, mas dependem de boas features e de dados com sinal; redes profundas aprendem a representação, mas exigem volume de dados, poder computacional e cuidado contra overfitting; o reforço é o único paradigma que otimiza comportamento sequencial sob incerteza, e o não supervisionado é o único que prescinde de rótulos. Comparado às partes anteriores do portfólio (busca, CSPs, lógica, incerteza), o aprendizado de máquina troca a garantia de raciocínio sobre conhecimento declarado pela generalização a partir de exemplos — mais flexível, porém estatística: nenhum dos quatro resultados se sustenta sem validação experimental rigorosa.

Do ponto de vista de implantação, os quatro projetos também expõem desafios práticos comuns: vazamento de dados (evitado com pipelines), avaliação em conjuntos independentes, sementes fixas para reproducibilidade e a leitura crítica de métricas (um AUC de 0.49 deve ser reportado como acaso, não como "quase 50%"). Esses cuidados, aplicados aqui, são exatamente os que separam protótipos acadêmicos de sistemas confiáveis em produção.

---

## Referências Bibliográficas

RUSSELL, S.; NORVIG, P. **Artificial Intelligence: A Modern Approach**. 4. ed. Pearson, 2022.

BISHOP, C. M. **Pattern Recognition and Machine Learning**. Springer, 2006.

GÉRON, A. **Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow**. 3. ed. O'Reilly, 2022.

SUTTON, R. S.; BARTO, A. G. **Reinforcement Learning: An Introduction**. 2. ed. MIT Press, 2018. Disponível em: http://incompleteideas.net/book/the-book.html.

GOODFELLOW, I.; BENGIO, Y.; COURVILLE, A. **Deep Learning**. MIT Press, 2016. Disponível em: https://www.deeplearningbook.org.

XIAO, H.; RASUL, K.; VOLLGRAF, R. **Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms**. arXiv preprint arXiv:1708.07747, 2017.

HARRIS, M. **Employee Satisfaction Index Dataset**. Kaggle. Disponível em: https://www.kaggle.com/datasets/mohamedharris/employee-satisfaction-index-dataset.

PANDYA, M. **Spotify Tracks Dataset**. Kaggle. Disponível em: https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset.

PEDREGOSA, F. et al. **Scikit-learn: Machine Learning in Python**. Journal of Machine Learning Research, v. 12, p. 2825–2830, 2011.

ABADI, M. et al. **TensorFlow: A System for Large-Scale Machine Learning**. In: OSDI'16, 2016.
