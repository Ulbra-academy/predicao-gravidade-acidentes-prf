# Diário de Bordo - Projeto Prático de Machine Learning (G2)

**Tema:** Predição de Gravidade de Acidentes em Rodovias Federais Brasileiras (PRF)  
**Fonte dos Dados:** [Portal de Dados Abertos da PRF (Gov.br)](https://www.gov.br/prf/pt-br/acesso-a-informacao/dados-abertos/dados-abertos-da-prf) - Base `datatran` (Agrupados por ocorrência)  
**Link para Download do CSV:** [Dados Abertos PRF - Seção BAT (Acidentes Agrupados por Ocorrência)](https://www.gov.br/prf/pt-br/acesso-a-informacao/dados-abertos/dados-abertos-da-prf)  
**Dicionário de Dados Oficial:** [Dicionário de Dados - Acidentes PRF](https://www.gov.br/prf/pt-br/acesso-a-informacao/dados-abertos/dicionario-acidentes)

## Integrantes
* Danilo Fernandes Araujo Gama
* Joao Victor da Silva Carvalho
* Lucas da Silva Nascimento

## Cronograma de Entregas

| Marco de Entrega | Data Limite |
| :--- | :--- |
| Escolha do dataset e definição do problema | 26/10/2026 |
| Entrega final do repositório | 07/12/2026 |
| Apresentação final | 12/12/2026 |

---

## Sessão 01 - 25/10/2026: Triagem de Datasets, Descarte de Alternativas e Definição do Escopo

### 1. O que tentamos
Reunimos o grupo para definir a pergunta preditiva e auditar conjuntos de dados no Kaggle, no UCI Machine Learning Repository e no Portal Brasileiro de Dados Abertos frente aos critérios da disciplina (mínimo de $1.000$ linhas e $6$ atributos, presença de desafios reais de pré-processamento e ineditismo em relação aos conjuntos usados em aula).

Avaliamos inicialmente quatro candidatos:
1. **Wine Quality e Student Performance (UCI):** Analisados preliminarmente para regressão de qualidade e notas escolares.
2. **Heart Disease / Credit Card Default (UCI):** Avaliados para classificação binária.
3. **Consumo de Energia Industrial - Steel Industry (UCI):** Avaliado para regressão de consumo energético (`Usage_kWh`).
4. **Acidentes em Rodovias Federais - PRF (`datatran` / Gov.br):** Inspecionado quanto à volumetria anual (cerca de $65.000$ ocorrências por ano e $30$ colunas), tipagem de variáveis, presença de valores ausentes e desafios reais de engenharia de atributos.

### 2. O que deu errado / O que descartamos (e por quê)
* **Tentativa 1 - Wine Quality e Student Performance (UCI):** Descartados. Apesar de bem documentados, os conjuntos são excessivamente limpos (praticamente sem dados ausentes reais) e muito recorrentes em listas de exercícios, o que empobreceria nossa **Etapa 2 (Preparação justificada)** e aumentaria o risco de colisão de tema com outros grupos.
* **Tentativa 2 - Base da PRF agrupada por pessoa vs. agrupada por ocorrência:** Ao explorar o [Portal de Dados Abertos da PRF](https://www.gov.br/prf/pt-br/acesso-a-informacao/dados-abertos/dados-abertos-da-prf), vimos que existem três formatos de CSV por ano: *Agrupados por ocorrência*, *Agrupados por pessoa* e *Agrupados por pessoa - Todas as causas e tipos*. Percebemos que usar a tabela agrupada por pessoa geraria duplicação de contexto da via e do clima para um mesmo acidente (`id`), o que violaria a independência entre observações caso o mesmo `id` de acidente caísse simultaneamente nos conjuntos de treino e de teste. Por isso, descartamos a visão por pessoa e fixamos a base **Agrupados por ocorrência** (`datatran`).
* **Tentativa 3 - Risco de Vazamento de Dados (*Data Leakage*) na base bruta da PRF:** Ao inspecionar o [Dicionário de Dados da PRF](https://www.gov.br/prf/pt-br/acesso-a-informacao/dados-abertos/dicionario-acidentes), identificamos que a planilha bruta traz contagens registradas após o desfecho do evento (`mortos`, `feridos_graves`, `feridos_leves`, `ilesos`, `feridos`, `ignorados`). Se mantivéssemos essas colunas como preditoras para prever `classificacao_acidente` (*Sem Vítimas*, *Com Vítimas Feridas*, *Com Vítimas Fatais*), os modelos atingiriam $100\%$ de acurácia artificialmente por *data leakage*, já que a classificação deriva diretamente dessas contagens.
* **Tentativa 4 - Leitura padrão do CSV com `pd.read_csv()`:** Na primeira tentativa rápida de carregar o CSV da PRF com os parâmetros padrão do `pandas`, ocorreu erro de decodificação (`UnicodeDecodeError` em `utf-8`) e falha de separação de colunas, pois o arquivo governamental utiliza codificação `latin-1` (`ISO-8859-1`), delimitador ponto e vírgula (`;`) e vírgula (`,`) como separador decimal nas colunas `km`, `latitude` e `longitude`.

### 3. O que decidimos e por quê
1. **Escolha oficial do Dataset:** Base oficial de **Acidentes em Rodovias Federais da PRF (Agrupados por ocorrência)**, utilizando o recorte anual consolidado (`datatran2025.csv` / `datatran2024.csv`), que supera amplamente o requisito mínimo (mais de $60.000$ linhas e mais de $15$ atributos preditivos válidos).
2. **Pergunta Preditiva (Classificação):**  
   *"É possível prever a gravidade de um acidente rodoviário federal a partir das condições meteorológicas, fase do dia, características geométricas da via e tipo de acidente?"*
   * **Variável-alvo (`target`):** `classificacao_acidente` (será avaliada na Etapa 1 tanto em sua forma multiclasse original quanto binarizada para medir o impacto do desbalanceamento da classe *Com Vítimas Fatais*).
3. **Bloqueio de *Data Leakage* e Seleção Preliminar de Atributos:**
   * **Removidas imediatamente:** `id`, `mortos`, `feridos_graves`, `feridos_leves`, `ilesos`, `feridos`, `ignorados`, `pessoas` (pós-evento) e metadados administrativos (`regional`, `delegacia`, `uop`).
   * **Mantidas para exploração e preparação:** `dia_semana`, `horario`, `uf`, `br`, `km`, `causa_acidente`, `tipo_acidente`, `fase_dia`, `sentido_via`, `condicao_metereologica`, `tipo_pista`, `tracado_via`, `uso_solo`, `veiculos`, `latitude`, `longitude`.
4. **Planejamento dos 4 Modelos Obrigatórios:**
   * **Modelo Linear:** `LogisticRegression` (exigirá `StandardScaler` nas numéricas e `OneHotEncoder`/`TargetEncoder` nas categóricas).
   * **Árvore de Decisão:** `DecisionTreeClassifier` (para avaliar *overfitting* sem poda vs. com restrição de `max_depth` e `min_samples_leaf`).
   * **Método de Conjunto (Ensemble):** `RandomForestClassifier` ou `HistGradientBoostingClassifier` / `LightGBM` (Alvo #1 da busca de hiperparâmetros).
   * **Escolha Livre:** `MLPClassifier` (Rede Neural Multilayer Perceptron) (Alvo #2 da busca de hiperparâmetros).

### 4. Próximos passos (Sessão 02)
* [x] Comunicar oficialmente o tema e o dataset ao professor até **26/10/2026**.
* [ ] Executar a exploração sobre o CSV baixado para quantificar valores ausentes, inspecionar a multivaloração da coluna `tracado_via` (que concatena múltiplos atributos separados por `;`) e realizar a separação estratificada entre treino ($80\%$) e teste ($20\%$).

---

## Sessão 02 - 09/11/2026: [título a preencher]

> **A preencher pelo grupo.** O repositório não tem registro do que foi feito nesta data (o único commit é de 26/10/2026), então esta sessão ficou em branco de propósito, em vez de ser reconstruída de memória.

### 1. O que tentamos

### 2. O que deu errado / O que descartamos (e por quê)

### 3. O que decidimos e por quê

### 4. Próximos passos

---

## Sessão 03 - 15/11/2026: Revisão frente aos requisitos, reorganização do repositório e código das Etapas 1 a 5

### 1. O que tentamos
Conferimos o estado do projeto contra os cinco requisitos do trabalho (exploração, preparação, quatro modelos, avaliação honesta e busca de hiperparâmetros), com apoio de um assistente de IA (Claude) na revisão e na escrita do código. A partir da revisão:

1. Reorganizamos o repositório na estrutura exigida (`README.md`, `RELATORIO.md`, `DIARIO.md`, `notebooks/`), com `src/` para o código compartilhado.
2. Convertemos o script inicial de exploração no `notebooks/01_exploracao.ipynb` e o ampliamos (evidência do vazamento, ausentes implícitos, `tracado_via`, coordenadas, horário, relação com o alvo).
3. Escrevemos `notebooks/02_preparacao.ipynb` e `notebooks/03_modelagem_e_avaliacao.ipynb`, com a preparação centralizada em `src/preparacao.py`.
4. Como o CSV da PRF ainda não estava na máquina de trabalho, testamos os três notebooks de ponta a ponta com um **CSV sintético** no mesmo formato do `datatran` (6.000 linhas geradas aleatoriamente).

### 2. O que deu errado / O que descartamos (e por quê)
* **Relatório adiantado em relação aos dados:** a seção 2.2 do relatório descrevia ausentes e anomalias como achados, mas o script de exploração nunca tinha rodado sobre o CSV real. Reescrevemos a seção como hipóteses a verificar, com os números marcados como pendentes.
* **Nomes de arquivos inconsistentes:** relatório e diário citavam `notebooks/01_exploracao.py`, mas o arquivo era `script_inicial_de_explora_o_de_dados.py` na raiz, e não havia `README.md`. Corrigido na reorganização.
* **Colunas sem decisão registrada:** `municipio` não estava nem na lista de removidas nem na de mantidas e seguia no DataFrame; `data_inversa` era descartada pelo script sem registro no diário. Ambas agora têm decisão explícita (item 3).
* **`TargetEncoder` descartado:** estava previsto para as categóricas de alta cardinalidade. Trocamos por One-Hot com agrupamento de categorias raras (`min_frequency`), que controla a dimensionalidade sem usar o alvo e, portanto, sem risco de vazamento na codificação.
* **Resultados sintéticos não valem como resultado:** nos dados sintéticos o alvo é aleatório, então todos os modelos ficaram no nível da linha de base (F1-macro em torno de $0{,}33$). Isso só confirma que o código executa; nenhum número desse teste entra no relatório.
* **Tempo de execução:** o notebook 03 levou cerca de 5 minutos com 6.000 linhas em 2 núcleos. Com a base real (dez vezes maior) a busca de hiperparâmetros pode demorar bastante; deixamos o parâmetro `AMOSTRA_BUSCA` para rodar a busca em uma amostra estratificada do treino, se necessário.

### 3. O que decidimos e por quê
Decisões propostas nesta sessão, **a confirmar pelo grupo**:

1. **Ano da base:** `datatran2025.csv` (ano completo mais recente).
2. **Método de conjunto:** `HistGradientBoostingClassifier`, por ser rápido em dezenas de milhares de linhas e aceitar `class_weight="balanced"`.
3. **`pessoas` removida e `veiculos` mantida:** `pessoas` é a soma das contagens de vítimas e ilesos, ou seja, carrega a informação pós-evento; `veiculos` é uma circunstância do acidente.
4. **`tipo_acidente` e `causa_acidente` mantidas, com comparação:** só são conhecidas depois do acidente. O notebook 03 compara o desempenho com e sem elas, e o relatório registra a limitação.
5. **`municipio` removida:** cardinalidade muito alta e redundante com `uf`, `br`, `km` e coordenadas.
6. **`data_inversa` vira mês cíclico** (seno/cosseno), para capturar sazonalidade; `br` passa a ser tratada como categórica.
7. **Linha de base:** incluímos um `DummyClassifier` na comparação, para medir o ganho real dos quatro modelos.
8. **Conjunto de teste protegido:** a avaliação final no notebook 03 só roda com `AVALIAR_NO_TESTE = True`, para garantir que o teste seja usado uma única vez.

Seguem **em aberto**, porque dependem da exploração com os dados reais: alvo multiclasse ou binário, e as justificativas de preparação que citam números.

### 4. Próximos passos (Sessão 04)
* [x] Baixar `datatran2025.csv` para `data/raw/` e rodar o `01_exploracao.ipynb`.
* [x] Preencher as células de observações do notebook 01 e a seção 2 do relatório com os números reais.
* [x] Decidir entre alvo multiclasse e binário e ajustar `ALVO` no notebook 03.
* [x] Conferir no notebook 02 se os indicadores de `tracado_via` cobrem os elementos do CSV real.
* [x] Rodar o notebook 03, registrar a validação cruzada e a busca de hiperparâmetros, e só então fazer a avaliação final no teste.
* [ ] Preencher a sessão 02 deste diário.

---

## Sessão 04 - 29/11/2026: Exploração com os dados reais, modelagem e avaliação final

### 1. O que tentamos
1. **Versionamos o trabalho da Sessão 03.** A versão reorganizada (notebooks 01 a 03, `src/`, `README.md`, `RELATORIO.md`, `DIARIO.md`) existia só em um zip no Google Drive e foi levada para o repositório, substituindo o script inicial e as versões antigas do diário e do relatório.
2. **Baixamos a base de 2025** do Portal de Dados Abertos da PRF nos três formatos (por ocorrência, por pessoa e por pessoa com todas as causas). Só o `datatran2025.csv` (por ocorrência) é usado; os outros ficam em `data/raw/` sem uso, conforme a decisão da Sessão 01.
3. **Rodamos os notebooks 01 e 02 sobre o CSV real** e preenchemos as observações do notebook 01, as confirmações do notebook 02 e as seções 2 e 3 do relatório com os números observados.
4. **Rodamos o notebook 03 em duas etapas.** Primeiro só com validação cruzada (`AVALIAR_NO_TESTE = False`, 8m50s em 12 núcleos): quatro modelos, poda da árvore, busca de hiperparâmetros com 20 combinações no treino completo (sem precisar do `AMOSTRA_BUSCA`) e comparação com e sem `tipo_acidente`/`causa_acidente`. Depois de conferir os resultados e corrigir a árvore (item 2), rodamos uma única vez com `AVALIAR_NO_TESTE = True` (6m13s).
5. **Preenchemos as seções 4 e 5 do relatório** e as observações e conclusões do notebook 03.

### 2. O que deu errado / O que descartamos (e por quê)
* **Várias hipóteses de qualidade dos dados não se confirmaram.** A base de 2025 é bem mais limpa do que supúnhamos pelo dicionário: nenhuma coluna preditora tem `NaN`, nenhuma coordenada é zerada ou fica fora do Brasil, e só duas colunas têm ausentes implícitos (`condicao_metereologica` com 1,40% e `sentido_via` com 0,24%). Reescrevemos a seção 2.2 do relatório como hipótese contra resultado, em vez de apagar as hipóteses, para registrar o que esperávamos e o que encontramos.
* **A etapa de coordenadas inválidas não é acionada em 2025.** Mantivemos a regra no código como proteção para outros anos, mas o relatório deixa claro que ela não altera nenhuma linha desta base.
* **Hipótese de que a chuva aumenta a gravidade:** descartada pelos dados. A taxa de fatais na chuva (6,5%) fica abaixo da geral (7,18%); nevoeiro é que aparece acima (10,8%).
* **A árvore da comparação final não era a melhor árvore.** A tabela de poda mostrou que `max_depth=3` chega a F1-Macro 0,491 na validação, mas o notebook comparava a árvore inicial (só com `min_samples_leaf=20`, 0,425) e não usava o resultado da poda. Corrigimos o notebook para que a árvore final seja a de melhor validação; a escolha continua feita só no treino, antes de abrir o teste. Registramos também a contrapartida: a árvore rasa perde em recall da classe fatal (0,579 → 0,435) e em ROC-AUC (0,706 → 0,632).
* **A rede neural quase não prevê a classe fatal** (recall de 0,11 na validação e 0,13 no teste), apesar do ROC-AUC alto (0,78). O `MLPClassifier` não aceita `class_weight`, e a busca de hiperparâmetros não resolveu, porque a causa é o desbalanceamento. Mantivemos o modelo como está e registramos a limitação; a reamostragem da classe fatal fica como trabalho futuro.
* **A busca de hiperparâmetros rendeu pouco:** +0,006 de F1-Macro no boosting e +0,004 na rede neural. As cinco melhores combinações do boosting ficaram entre 0,497 e 0,499.
* **Python do sistema sem as bibliotecas:** criamos um ambiente virtual `.venv` no projeto (já ignorado pelo `.gitignore`) e instalamos o `requirements.txt`.

### 3. O que decidimos e por quê
1. **Alvo multiclasse.** A classe fatal tem 7,18% (cerca de 4.200 casos no treino), suficiente para aprender. O desbalanceamento (10,8x) é tratado com `class_weight="balanced"` e com F1-macro e recall da classe fatal como métricas. A versão binária continua disponível no código.
2. **Ausentes implícitos como categoria `Desconhecido`, e não pela moda.** O ausente é informativo: sem condição meteorológica, a taxa de fatais é 9,75%, contra 7,15% com ela preenchida.
3. **`municipio` removida** (confirmado): 1.802 categorias, 1.783 com menos de 0,5% das linhas.
4. **Indicadores de `tracado_via` mantidos como estão:** as 547 combinações vêm de 12 elementos, e os 5 indicadores cobrem todos, exceto "Reta", que é o caso padrão.
5. **Mês cíclico mantido**, mesmo com sazonalidade fraca (taxa de fatais entre 6,6% e 8,0% por mês). A importância por permutação vai mostrar se ele contribui.
6. **`km ≤ 0` (280 linhas) e acidentes com mais de 10 veículos (50) mantidos:** são valores plausíveis ou eventos reais (engavetamentos), não erros evidentes.
7. **Ordem da avaliação:** primeiro rodar o notebook 03 só com validação cruzada, conferir os resultados e, só depois, rodar uma única vez com `AVALIAR_NO_TESTE = True`.
8. **Modelo escolhido: Gradient Boosting após a busca** (F1-Macro 0,499 e ROC-AUC 0,782 na validação). No teste: F1-Macro 0,504, ROC-AUC 0,785 e recall da classe fatal 0,674, dentro da faixa da validação, com a mesma ordem entre os modelos. A Regressão Logística ficou a cerca de 0,01 e é a alternativa mais interpretável.
9. **Versão principal com `tipo_acidente` e `causa_acidente`.** Sem elas o F1-Macro cai de 0,499 para 0,401 e o ROC-AUC de 0,782 para 0,679. Como a pergunta parte do registro das circunstâncias do acidente, a versão com as duas colunas é a principal, e a dependência delas fica registrada como limitação.
10. **Resultado do teste reportado como está.** Depois da avaliação no teste nada mais foi ajustado.

### 4. Próximos passos
* [x] Registrar no relatório (seção 4) e nas observações do notebook 03 os resultados da validação cruzada, da poda e da busca de hiperparâmetros.
* [x] Rodar a avaliação final no teste, uma única vez, e preencher a seção 5 do relatório.
* [ ] Revisar o relatório em grupo e preparar a apresentação de 12/12/2026.
* [ ] Preencher a sessão 02 deste diário.
* [ ] Confirmar com o grupo as decisões propostas na Sessão 03.
