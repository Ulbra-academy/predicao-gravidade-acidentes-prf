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

*(Seção a consolidar com os resultados de `notebooks/01_exploracao.ipynb`. **Pendente:** o notebook ainda não foi executado sobre o CSV real.)*

### 2.1. Volumetria e Distribuição da Variável-Alvo
* **Total de linhas e atributos brutos:** *[A preencher após execução do notebook 01]*
* **Proporção das classes em `classificacao_acidente`:**
  * *Com Vítimas Feridas:* *[X]%*
  * *Sem Vítimas:* *[Y]%*
  * *Com Vítimas Fatais:* *[Z]%*

### 2.2. Qualidade dos Dados: O que falta e o que é estranho

Os itens abaixo são **hipóteses levantadas a partir do dicionário de dados**, ainda não confirmadas. Cada uma tem uma seção correspondente no notebook 01 e deve ser reescrita com os números observados.

| Hipótese | Onde verificar (notebook 01) | Resultado observado |
| :--- | :--- | :--- |
| Há `NaN` em `br`, `km` e `classificacao_acidente` | Seção 6 | *A preencher* |
| Categóricas usam textos como `"Ignorado"` para dado não preenchido (`fase_dia`, `condicao_metereologica`, `sentido_via`) | Seção 6 | *A preencher* |
| O dado ausente é informativo (taxa de fatais diferente quando falta) | Seção 6 | *A preencher* |
| Há coordenadas zeradas ou fora do território brasileiro | Seção 9 | *A preencher* |
| `km` tem valores extremos | Seção 9 | *A preencher* |
| `tracado_via` concatena elementos com `;` e gera muitas combinações raras | Seção 8 | *A preencher* |
| `municipio`, `causa_acidente` e `br` têm cardinalidade alta | Seção 7 | *A preencher* |
| `horario` vem como texto `HH:MM:SS` e a gravidade varia ao longo do dia | Seção 10 | *A preencher* |

---

## 3. Etapa 2: Preparação dos Dados

*(Implementada em `src/preparacao.py` e demonstrada em `notebooks/02_preparacao.ipynb`. As justificativas que citam números serão confirmadas com a exploração.)*

### 3.1. Isolamento Imediato do Conjunto de Teste
Antes de qualquer exploração, imputação ou escalonamento, o conjunto de dados é dividido de forma estratificada (`train_test_split` com `stratify=y` e `random_state=42`, no notebook 01) em:
* **Conjunto de Treino ($80\%$):** Usado para exploração, ajuste de transformadores (`Pipeline`) e validação cruzada.
* **Conjunto de Teste ($20\%$):** Mantido intocado até a avaliação final (Etapa 4).

### 3.2. Tratamento de Dados Ausentes (Justificativa)
* **Numéricas (`km`, `latitude`, `longitude`):** Imputação pela **mediana** via `SimpleImputer(strategy="median", add_indicator=True)`, mais robusta que a média a assimetria e *outliers*. O indicador preserva a informação de que o valor estava ausente. Coordenadas zeradas ou fora do Brasil são tratadas como ausentes antes da imputação.
* **Categóricas (`condicao_metereologica`, `tipo_pista`, etc.):** Padronização de termos `"Ignorado"`/`NaN` em uma categoria explícita `"Desconhecido"`, preservando a informação de que o agente não pôde aferir a condição no local.

### 3.3. Tratamento de Variáveis Categóricas e Engenharia de Atributos
* **Transformação Cíclica de Horário:** Conversão da hora $h \in [0, 23]$ em componentes trigonométricos para preservar a continuidade à meia-noite:
  $$\text{hora\_sin} = \sin\left(\frac{2\pi \cdot h}{24}\right), \quad \text{hora\_cos} = \cos\left(\frac{2\pi \cdot h}{24}\right)$$
* **Mês cíclico:** `data_inversa` é reduzida ao mês, também codificado em seno e cosseno, para capturar sazonalidade.
* **Simplificação de `tracado_via`:** Extração de indicadores binários (*flags*) para os elementos da via (`tem_curva`, `tem_aclive_declive`, `tem_intersecao`, `em_obras`, `tem_ponte_viaduto_tunel`), evitando explosão dimensional.
* **`br` como categórica:** o número da rodovia é um identificador, não uma quantidade.
* **`municipio` removida:** cardinalidade muito alta e redundante com `uf`, `br`, `km` e coordenadas.
* **Codificação (*Encoding*):** `OneHotEncoder` com `min_frequency=0.01` em todas as categóricas: categorias com menos de 1% das linhas são agrupadas, o que controla a dimensionalidade de `uf`, `br` e `causa_acidente`. Preferimos esse agrupamento ao `TargetEncoder` porque ele não usa o alvo e, portanto, não traz risco de vazamento na codificação.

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
