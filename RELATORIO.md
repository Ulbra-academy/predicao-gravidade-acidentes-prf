# Relatório Técnico - Predição de Gravidade de Acidentes em Rodovias Federais (PRF)

**Disciplina:** Aprendizado de Máquina (G2)  
**Integrantes:** Danilo Fernandes Araujo Gama, Joao Victor da Silva Carvalho, Lucas da Silva Nascimento  
**Data de Entrega:** 07/12/2026

---

## 1. Definição do Problema e Descrição dos Dados

### 1.1. Contexto e Pergunta Preditiva
As rodovias federais brasileiras concentram grande parte do fluxo de cargas e passageiros do país. Neste trabalho, investigamos a seguinte pergunta preditiva de **classificação supervisionada**:
> *Dado o registro inicial das circunstâncias ambientais, temporais e viárias de um acidente em rodovia federal, é possível prever o nível de gravidade da ocorrência (`classificacao_acidente`)?*

### 1.2. Fonte e Características da Base Bruta
* **Fonte:** Polícia Rodoviária Federal (PRF) - [Portal de Dados Abertos da PRF](https://www.gov.br/prf/pt-br/acesso-a-informacao/dados-abertos/dados-abertos-da-prf).
* **Unidade amostral:** Acidentes agrupados por ocorrência (`datatran`), onde cada linha representa um único evento viário.
* **Critérios de exclusão a priori (Prevenção de *Data Leakage*):** As variáveis `mortos`, `feridos_graves`, `feridos_leves`, `ilesos`, `feridos` e `ignorados` determinam a variável-alvo `classificacao_acidente` e só são consolidadas após o atendimento completo da ocorrência; `pessoas` é a soma dessas contagens. Portanto, foram excluídas antes de qualquer etapa de modelagem. A evidência está na seção 3 do notebook 01. `veiculos` foi mantida por ser uma circunstância do acidente, não uma contagem de vítimas.
* **Variáveis conhecidas só após o fato:** `tipo_acidente` e `causa_acidente` não são vazamento do alvo, mas só existem depois do acidente. Foram mantidas, e a seção 4 compara o desempenho com e sem elas.

---

## 2. Etapa 1: Exploração dos Dados (EDA)

*(Resultados de `notebooks/01_exploracao.ipynb` sobre o `datatran2025.csv`. Todos os números desta seção são do conjunto de treino, exceto a volumetria bruta.)*

### 2.1. Volumetria e Distribuição da Variável-Alvo
* **Base bruta:** **72.529 linhas e 30 colunas** (ocorrências de 01/01/2025 a 31/12/2025), sem linhas duplicadas nem `id` repetido. Uma linha sem `classificacao_acidente` foi removida.
* **Divisão:** 58.022 linhas de treino e 14.506 de teste (80/20 estratificado), separadas antes da exploração.
* **Proporção das classes em `classificacao_acidente` (treino):**
  * *Com Vítimas Feridas:* **77,46%**
  * *Sem Vítimas:* **15,36%**
  * *Com Vítimas Fatais:* **7,18%**
* **Vazamento confirmado:** uma regra que usa só as contagens de vítimas ("houve morto?", "houve ferido?") reconstrói a classificação com **100% de acerto**, o que confirma a exclusão dessas colunas.
* **Formulação do alvo:** a razão entre a classe mais e a menos frequente é de 10,8x. Optamos pelo alvo **multiclasse**: a classe fatal tem cerca de 4.200 exemplos no treino, suficientes para aprender, e o desbalanceamento é tratado com `class_weight="balanced"` e com métricas que não dependem da classe majoritária (seção 5.1).

### 2.2. Qualidade dos Dados: O que falta e o que é estranho

Antes da exploração, levantamos hipóteses a partir do dicionário de dados. Várias não se confirmaram: a base de 2025 é mais limpa do que esperávamos.

| Hipótese | Notebook 01 | Resultado observado |
| :--- | :---: | :--- |
| Há `NaN` em `br`, `km` e `classificacao_acidente` | Seção 6 | **Não confirmada.** Nenhuma coluna preditora tem `NaN`; só 1 linha sem classificação. |
| Categóricas usam textos como `"Ignorado"` para dado não preenchido | Seção 6 | **Confirmada em parte.** Só em `condicao_metereologica` ("Ignorado", 1,40%) e `sentido_via` ("Não Informado", 0,24%). `fase_dia` não tem ausentes. |
| O dado ausente é informativo | Seção 6 | **Confirmada.** Sem condição meteorológica, a taxa de fatais é 9,75% (contra 7,15%). Nas 139 linhas sem sentido da via não há fatais. |
| Há coordenadas zeradas ou fora do território brasileiro | Seção 9 | **Não confirmada.** Nenhuma coordenada ausente, zerada ou fora do Brasil. |
| `km` tem valores extremos | Seção 9 | **Confirmada em parte.** 280 linhas com `km ≤ 0` e nenhuma acima de 1.500 km. Em `veiculos` há 50 acidentes com mais de 10 veículos (máximo de 82). |
| `tracado_via` gera muitas combinações raras | Seção 8 | **Confirmada.** 547 combinações formadas por só 12 elementos; 25,9% das linhas combinam mais de um. |
| `municipio`, `causa_acidente` e `br` têm cardinalidade alta | Seção 7 | **Confirmada.** 1.802 municípios, 69 causas e 114 rodovias. |
| `horario` vem como texto e a gravidade varia ao longo do dia | Seção 10 | **Confirmada.** Nenhum horário inválido. A taxa de fatais é de 10,1% à noite e 11,0% ao amanhecer, contra 5,1% em pleno dia. |

### 2.3. Relação das Variáveis com a Gravidade

Taxa de acidentes fatais por categoria no treino (taxa geral: 7,18%):

| Variável | Maior taxa de fatais | Menor taxa de fatais |
| :--- | :--- | :--- |
| `tipo_pista` | Simples: 9,9% | Múltipla: 3,9% |
| `uso_solo` | Fora de área urbana: 9,1% | Área urbana: 4,6% |
| `fase_dia` | Amanhecer: 11,0% / Plena noite: 10,1% | Pleno dia: 5,1% |
| `veiculos` | Mais de 5 veículos: 17,5% | 1 veículo: 3,5% |
| `tracado_via` | Ponte: 11,3% / Declive: 9,7% | Rotatória: 2,1% / Interseção: 3,1% |
| `condicao_metereologica` | Nevoeiro/Neblina: 10,8% | Garoa/Chuvisco: 5,8% (chuva: 6,5%) |
| `uf` | MA: 19,3% / PA: 17,6% | SP: 4,2% / DF: 4,5% |
| `tipo_acidente` | Colisão frontal: 29,4% / Atropelamento de pedestre: 28,8% | Incêndio: 0% |

* **Chuva não aumenta a gravidade:** a taxa de fatais na chuva (6,5%) fica abaixo da geral. Uma explicação provável é que a chuva aumenta o número de acidentes leves, e não a proporção de graves.
* **A sazonalidade é fraca:** a taxa mensal varia só entre 6,6% e 8,0%.
* **`tipo_acidente` e `causa_acidente` são as variáveis que mais separam as classes.** Causas ligadas a pedestres e contramão passam de 24% de fatais. Como são registradas depois do acidente, a seção 4.3 mede quanto o desempenho depende delas.

---

## 3. Etapa 2: Preparação dos Dados

*(Implementada em `src/preparacao.py` e demonstrada em `notebooks/02_preparacao.ipynb`. As justificativas foram conferidas com os números da exploração.)*

### 3.1. Isolamento Imediato do Conjunto de Teste
Antes de qualquer exploração, imputação ou escalonamento, o conjunto de dados é dividido de forma estratificada (`train_test_split` com `stratify=y` e `random_state=42`, no notebook 01) em:
* **Conjunto de Treino ($80\%$):** Usado para exploração, ajuste de transformadores (`Pipeline`) e validação cruzada.
* **Conjunto de Teste ($20\%$):** Mantido intocado até a avaliação final (Etapa 4).

### 3.2. Tratamento de Dados Ausentes (Justificativa)
* **Numéricas (`km`, `latitude`, `longitude`):** Imputação pela **mediana** via `SimpleImputer(strategy="median", add_indicator=True)`, mais robusta que a média a assimetria e *outliers*. O indicador preserva a informação de que o valor estava ausente. Coordenadas zeradas ou fora do Brasil são tratadas como ausentes antes da imputação. Na base de 2025 nenhuma numérica tem ausentes e nenhuma coordenada é inválida (seção 2.2), então essa etapa funciona como proteção para dados de outros anos.
* **Categóricas (`condicao_metereologica`, `sentido_via`):** Padronização de termos `"Ignorado"`/`"Não Informado"`/`NaN` em uma categoria explícita `"Desconhecido"`, em vez de imputar pela moda. A escolha se apoia na EDA: quando falta a condição meteorológica, a taxa de fatais sobe de 7,15% para 9,75%, e imputar pela moda ("Céu Claro") apagaria essa diferença.

### 3.3. Tratamento de Variáveis Categóricas e Engenharia de Atributos
* **Transformação Cíclica de Horário:** Conversão da hora $h \in [0, 23]$ em componentes trigonométricos para preservar a continuidade à meia-noite:
  $$\text{hora\_sin} = \sin\left(\frac{2\pi \cdot h}{24}\right), \quad \text{hora\_cos} = \cos\left(\frac{2\pi \cdot h}{24}\right)$$
* **Mês cíclico:** `data_inversa` é reduzida ao mês, também codificado em seno e cosseno, para capturar sazonalidade. A sazonalidade observada é fraca (seção 2.3), mas o atributo foi mantido; a importância por permutação mostra quanto ele contribui.
* **Simplificação de `tracado_via`:** As 547 combinações são substituídas por indicadores binários (*flags*) para os elementos da via (`tem_curva`, `tem_aclive_declive`, `tem_intersecao`, `em_obras`, `tem_ponte_viaduto_tunel`), evitando explosão dimensional. No CSV real, só o elemento "Reta" fica fora dos indicadores; ele é o caso padrão (todos em 0).
* **`br` como categórica:** o número da rodovia é um identificador, não uma quantidade.
* **`municipio` removida:** 1.802 categorias, 1.783 delas com menos de 0,5% das linhas, e redundante com `uf`, `br`, `km` e coordenadas.
* **Codificação (*Encoding*):** `OneHotEncoder` com `min_frequency=0.01` em todas as categóricas: categorias com menos de 1% das linhas são agrupadas, o que controla a dimensionalidade de `uf`, `br` e `causa_acidente` (por exemplo, `br` passa de 114 rodovias para 24 colunas e `causa_acidente` de 69 causas para 19). No total, as 23 colunas de entrada viram 118 depois do pré-processamento. Preferimos esse agrupamento ao `TargetEncoder` porque ele não usa o alvo e, portanto, não traz risco de vazamento na codificação.

### 3.4. Escalonamento de Variáveis Numéricas
* Aplicação de `StandardScaler` (padronização com média $\mu = 0$ e desvio-padrão $\sigma = 1$) sobre as variáveis contínuas e de contagem (`km`, `veiculos`, `latitude`, `longitude` e os componentes cíclicos de hora e mês).
* **Justificativa:** Indispensável para a convergência e penalização justa dos coeficientes na **Regressão Logística** (regularização $L_2$) e nos pesos da **Rede Neural (MLP)**, embora invariante para modelos baseados em árvores.

---

## 4. Etapas 3 e 5: Modelagem e Busca de Hiperparâmetros

Avaliamos quatro famílias distintas de algoritmos encapsuladas em `Pipeline` do `scikit-learn` para impedir vazamento entre *folds*:

1. **Modelo Linear:** `LogisticRegression(class_weight="balanced", max_iter=1000)`
2. **Árvore de Decisão:** `DecisionTreeClassifier(class_weight="balanced")`
3. **Método de Conjunto (Boosting):** `HistGradientBoostingClassifier(class_weight="balanced")` *(Alvo #1 de Tuning)*
4. **Escolha Livre:** `MLPClassifier` (Rede Neural Multilayer Perceptron) *(Alvo #2 de Tuning)*. O `MLPClassifier` não aceita pesos de classe, limitação registrada na seção 5.3.

Um `DummyClassifier` (sorteio conforme a proporção das classes) entra na comparação como linha de base, sem contar como modelo.

### 4.1. Árvore de Decisão: efeito da poda
*(A preencher com a tabela treino vs. validação por `max_depth`, seção 4 do notebook 03.)*

### 4.2. Busca de Hiperparâmetros
Busca aleatória (`RandomizedSearchCV`, mesma validação cruzada de 5 folds, otimizando F1-Macro) nos dois modelos mais flexíveis:

| Modelo | Hiperparâmetros buscados | Melhor combinação |
| :--- | :--- | :--- |
| Gradient Boosting | `learning_rate`, `max_iter`, `max_leaf_nodes`, `min_samples_leaf`, `l2_regularization` | *A preencher* |
| MLP | `hidden_layer_sizes`, `alpha`, `learning_rate_init`, `batch_size` | *A preencher* |

### 4.3. Efeito de `tipo_acidente` e `causa_acidente`
*(A preencher com a comparação com e sem as duas colunas, seção 7 do notebook 03.)*

---

## 5. Etapa 4: Avaliação Honesta e Discussão dos Resultados

### 5.1. Estratégia de Validação e Métricas Escolhidas
* **Validação Cruzada:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` executado exclusivamente sobre o conjunto de treino.
* **Métricas Principais:** Como a distribuição de gravidade dos acidentes é desbalanceada, a **Acurácia** isolada é enganosa. Adotamos **F1-Macro** (métrica principal de escolha), **Recall da classe fatal** e **ROC-AUC (One-vs-Rest / Binário)**, com a acurácia balanceada como apoio.
* **Uso do teste:** os quatro modelos são avaliados no conjunto de teste uma única vez, depois de fechadas todas as escolhas por validação cruzada.

### 5.2. Tabela Comparativa (Validação Cruzada vs. Conjunto de Teste)

| Modelo | F1-Macro (CV Média $\pm$ DP) | ROC-AUC (CV Média $\pm$ DP) | F1-Macro (Teste Final) | ROC-AUC (Teste Final) |
| :--- | :---: | :---: | :---: | :---: |
| 1. Regressão Logística (Linear) | *A preencher* | *A preencher* | *A preencher* | *A preencher* |
| 2. Árvore de Decisão | *A preencher* | *A preencher* | *A preencher* | *A preencher* |
| 3. Gradient Boosting (Pós-Tuning) | *A preencher* | *A preencher* | *A preencher* | *A preencher* |
| 4. Escolha Livre — MLP (Pós-Tuning) | *A preencher* | *A preencher* | *A preencher* | *A preencher* |

### 5.3. Conclusões e Limitações
*(Análise crítica dos erros da matriz de confusão e importância das variáveis a ser preenchida após a Etapa 4).*
