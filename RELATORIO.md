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
2. **Árvore de Decisão:** `DecisionTreeClassifier(class_weight="balanced")`, com profundidade escolhida por validação cruzada (seção 4.1)
3. **Método de Conjunto (Boosting):** `HistGradientBoostingClassifier(class_weight="balanced")` *(Alvo #1 de Tuning)*
4. **Escolha Livre:** `MLPClassifier` (Rede Neural Multilayer Perceptron) *(Alvo #2 de Tuning)*. O `MLPClassifier` não aceita pesos de classe, limitação discutida na seção 5.3.

Um `DummyClassifier` (sorteio conforme a proporção das classes) entra na comparação como linha de base, sem contar como modelo.

### 4.1. Árvore de Decisão: efeito da poda

F1-Macro médio no treino e na validação (5 folds) para diferentes profundidades máximas:

| `max_depth` | Treino | Validação | Diferença (*overfitting*) |
| :--- | :---: | :---: | :---: |
| sem limite | 1,000 | 0,456 | 0,544 |
| 20 | 0,689 | 0,458 | 0,231 |
| 12 | 0,498 | 0,451 | 0,047 |
| 8 | 0,463 | 0,450 | 0,013 |
| 5 | 0,482 | 0,479 | 0,003 |
| **3** | **0,491** | **0,491** | **0,000** |

Sem limite, a árvore **decora o treino**: acerta tudo nele e perde mais da metade da nota na validação. Ao restringir a profundidade, a diferença some e a validação melhora. A profundidade 3 foi escolhida pela validação e é a árvore usada na comparação final. O ganho em F1-Macro (0,425 → 0,491 em relação à árvore inicial, que tinha só `min_samples_leaf=20`) vem com uma perda em recall da classe fatal (0,579 → 0,435) e em ROC-AUC (0,706 → 0,632): uma árvore com no máximo 8 folhas produz poucas probabilidades distintas e ordena mal os casos.

### 4.2. Busca de Hiperparâmetros
Busca aleatória (`RandomizedSearchCV`, 20 combinações, mesma validação cruzada de 5 folds sobre o treino completo, otimizando F1-Macro) nos dois modelos mais flexíveis:

| Modelo | Hiperparâmetros buscados | Melhor combinação | F1-Macro antes → depois |
| :--- | :--- | :--- | :---: |
| Gradient Boosting | `learning_rate`, `max_iter`, `max_leaf_nodes`, `min_samples_leaf`, `l2_regularization` | `learning_rate=0,038`, `max_iter=363`, `max_leaf_nodes=54`, `min_samples_leaf=44`, `l2_regularization=0,008` | 0,493 → 0,499 |
| MLP | `hidden_layer_sizes`, `alpha`, `learning_rate_init`, `batch_size` | `hidden_layer_sizes=(64,)`, `alpha=1,3e-5`, `learning_rate_init=0,0008`, `batch_size=128` | 0,471 → 0,475 |

O ganho foi modesto nos dois casos. No boosting, as cinco melhores combinações ficaram entre 0,497 e 0,499, ou seja, o modelo é pouco sensível aos hiperparâmetros nessa faixa. Na rede neural, a busca não resolveu o problema principal: o recall da classe fatal continuou em torno de 0,11, porque a causa é o desbalanceamento e não a configuração da rede.

### 4.3. Efeito de `tipo_acidente` e `causa_acidente`

Gradient Boosting ajustado, validação cruzada de 5 folds:

| Atributos | F1-Macro | Recall fatal | ROC-AUC | Acurácia balanceada |
| :--- | :---: | :---: | :---: | :---: |
| Com tipo e causa | 0,499 ± 0,005 | 0,651 ± 0,010 | 0,782 ± 0,004 | 0,614 ± 0,005 |
| Sem tipo e causa | 0,401 ± 0,005 | 0,634 ± 0,016 | 0,679 ± 0,006 | 0,515 ± 0,008 |

Boa parte do poder preditivo vem dessas duas colunas, que só são registradas depois do acidente. O recall da classe fatal quase não muda por causa do `class_weight="balanced"`, mas a precisão cai: o modelo continua sinalizando os fatais, com muito mais falsos alarmes. A **versão principal usa as duas colunas**, porque a pergunta do trabalho parte do registro das circunstâncias do acidente. A versão sem elas é a referência para um uso antecipado (antes de o agente registrar tipo e causa).

---

## 5. Etapa 4: Avaliação Honesta e Discussão dos Resultados

### 5.1. Estratégia de Validação e Métricas Escolhidas
* **Validação Cruzada:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` executado exclusivamente sobre o conjunto de treino.
* **Métricas Principais:** Como a distribuição de gravidade dos acidentes é desbalanceada, a **Acurácia** isolada é enganosa. Adotamos **F1-Macro** (métrica principal de escolha), **Recall da classe fatal** e **ROC-AUC (One-vs-Rest)**, com a acurácia balanceada como apoio.
* **Uso do teste:** os quatro modelos, na versão final de cada um (após a poda ou a busca), foram reajustados no treino completo e avaliados no conjunto de teste **uma única vez**, depois de fechadas todas as escolhas por validação cruzada.

### 5.2. Tabela Comparativa (Validação Cruzada vs. Conjunto de Teste)

| Modelo | F1-Macro (CV Média $\pm$ DP) | ROC-AUC (CV Média $\pm$ DP) | F1-Macro (Teste) | ROC-AUC (Teste) | Recall fatal (Teste) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 0. Linha de base (`DummyClassifier`) | 0,335 ± 0,007 | 0,501 ± 0,006 | 0,329 | 0,498 | 0,064 |
| 1. Regressão Logística (Linear) | 0,487 ± 0,003 | 0,770 ± 0,003 | 0,488 | 0,773 | 0,655 |
| 2. Árvore de Decisão (`max_depth=3`) | 0,491 ± 0,007 | 0,632 ± 0,004 | 0,499 | 0,638 | 0,456 |
| **3. Gradient Boosting (Pós-Tuning)** | **0,499 ± 0,005** | **0,782 ± 0,004** | **0,504** | **0,785** | **0,674** |
| 4. Escolha Livre — MLP (Pós-Tuning) | 0,475 ± 0,010 | 0,779 ± 0,008 | 0,483 | 0,783 | 0,131 |

As notas no teste ficaram dentro da faixa da validação cruzada (ligeiramente acima, diferença de até 0,008), e a ordem dos modelos se manteve. Isso indica que as escolhas feitas por validação não se ajustaram demais aos folds e que a estimativa de desempenho é confiável.

### 5.3. Conclusões e Limitações

**Modelo escolhido.** O Gradient Boosting (`HistGradientBoostingClassifier`, `class_weight="balanced"`, após a busca) teve o melhor resultado em todas as métricas principais, com custo de treino baixo (cerca de 12 s no treino completo). A Regressão Logística ficou a cerca de 0,01 em F1-Macro e ROC-AUC, treina em metade do tempo e tem coeficientes interpretáveis: é uma alternativa razoável se a explicação do modelo for prioridade.

**Onde o modelo erra.** Relatório de classificação no teste (Gradient Boosting):

| Classe | Precisão | Recall | F1 | Casos |
| :--- | :---: | :---: | :---: | :---: |
| Com Vítimas Fatais | 0,229 | 0,674 | 0,342 | 1.042 |
| Com Vítimas Feridas | 0,886 | 0,624 | 0,732 | 11.236 |
| Sem Vítimas | 0,357 | 0,565 | 0,437 | 2.228 |

Matriz de confusão normalizada por classe real (linhas: real; colunas: previsto):

| Real \ Previsto | Fatais | Feridas | Sem Vítimas |
| :--- | :---: | :---: | :---: |
| Com Vítimas Fatais | **0,674** | 0,190 | 0,136 |
| Com Vítimas Feridas | 0,187 | **0,624** | 0,189 |
| Sem Vítimas | 0,119 | 0,316 | **0,565** |

* O modelo identifica dois terços dos acidentes fatais, mas a **precisão da classe fatal é baixa (0,229)**: para cada acidente fatal sinalizado corretamente, há cerca de três alarmes falsos, quase todos acidentes com feridos. É a consequência direta do `class_weight="balanced"`, que troca precisão por recall na classe rara. Para uso em triagem (priorizar atendimento), esse equilíbrio é aceitável; para outros usos, o limiar de decisão poderia ser ajustado.
* A maior confusão entre as classes não fatais é de "Sem Vítimas" previstos como "Com Vítimas Feridas" (31,6%): as circunstâncias registradas (via, horário, tipo de acidente) são muito parecidas entre um acidente sem vítimas e um com feridos leves.

**Importância das variáveis.** Pela importância por permutação (queda no F1-Macro ao embaralhar a coluna, em uma fatia de validação do treino), as variáveis que mais contribuem são `tipo_acidente` (0,082), `veiculos` (0,021), `causa_acidente` (0,019), a hora do dia (`hora_cos` 0,014 e `hora_sin` 0,007), `latitude` (0,012) e `uso_solo` (0,008). Mês, fase do dia, condição meteorológica e `uf` têm importância próxima de zero: fase do dia e `uf` são redundantes com a hora e com as coordenadas, e a condição meteorológica confirma a EDA, em que a chuva não aumentava a gravidade.

**Resposta à pergunta preditiva.** É possível prever a gravidade bem acima do acaso (F1-Macro 0,50 contra 0,33 da linha de base; ROC-AUC 0,79), mas não com precisão alta. As circunstâncias registradas explicam parte da gravidade; o restante depende de fatores que a base não traz.

**Limitações.**
* **Variáveis pós-fato:** `tipo_acidente` e `causa_acidente` só existem depois do acidente e respondem por boa parte do desempenho (seção 4.3). Sem elas, o F1-Macro cai para 0,40.
* **Rede neural sem ponderação de classes:** o `MLPClassifier` não aceita `class_weight`, e por isso quase não prevê a classe fatal (recall 0,13 no teste), apesar do ROC-AUC alto. Uma reamostragem do treino (por exemplo, sobreamostrar a classe fatal dentro de cada fold) poderia corrigir isso, e fica como trabalho futuro.
* **Um único ano de dados (2025):** não sabemos se o modelo se mantém em outros anos.
* **Fatores não registrados:** velocidade, uso de cinto e capacete, tipo de veículo e tempo de socorro influenciam a gravidade e não estão na base agrupada por ocorrência.
