# Predição de Gravidade de Acidentes em Rodovias Federais (PRF)

Projeto prático de Machine Learning (G2). A partir das circunstâncias de um acidente em rodovia federal (via, clima, horário, tipo de acidente), prevemos a gravidade da ocorrência (`classificacao_acidente`).

**Integrantes:** Danilo Fernandes Araujo Gama, Joao Victor da Silva Carvalho, Lucas da Silva Nascimento

## Estrutura

```
├── README.md                 este arquivo
├── RELATORIO.md              relatório técnico
├── DIARIO.md                 diário de bordo (o que tentamos, o que deu errado, o que decidimos)
├── requirements.txt
├── notebooks/
│   ├── 01_exploracao.ipynb               Etapa 1: exploração e separação do teste
│   ├── 02_preparacao.ipynb               Etapa 2: preparação justificada
│   └── 03_modelagem_e_avaliacao.ipynb    Etapas 3 a 5: modelos, validação cruzada, busca e teste final
├── src/
│   ├── preparacao.py         atributos e pré-processador (usado nos notebooks 02 e 03)
│   └── avaliacao.py          métricas
├── data/                     não versionada (ver "Dados")
└── resultados/               tabelas geradas pelo notebook 03
```

## Dados

Fonte: [Portal de Dados Abertos da PRF](https://www.gov.br/prf/pt-br/acesso-a-informacao/dados-abertos/dados-abertos-da-prf), base `datatran` (acidentes **agrupados por ocorrência**).

Os dados não ficam no repositório. Para reproduzir:

1. Baixe o CSV "Agrupados por ocorrência" do ano de 2025.
2. Salve como `data/raw/datatran2025.csv`.

## Como executar

```bash
pip install -r requirements.txt
jupyter lab
```

Rode os notebooks em ordem:

1. `01_exploracao.ipynb` lê o CSV, separa 20% para teste e grava `data/interim/train.csv` e `test.csv`.
2. `02_preparacao.ipynb` mostra e justifica cada transformação.
3. `03_modelagem_e_avaliacao.ipynb` treina os quatro modelos, faz a validação cruzada e a busca de hiperparâmetros. A avaliação no teste só roda com `AVALIAR_NO_TESTE = True`, uma única vez, no fim.

## Modelos

| Família | Modelo | Busca de hiperparâmetros |
| :--- | :--- | :---: |
| Linear | Regressão Logística | |
| Árvore de decisão | `DecisionTreeClassifier` | |
| Conjunto (boosting) | `HistGradientBoostingClassifier` | sim |
| Escolha livre | Rede Neural (`MLPClassifier`) | sim |

## Situação

As cinco etapas foram executadas sobre o `datatran2025.csv` (29/11/2026). Modelo escolhido: Gradient Boosting, com F1-Macro de 0,504 e ROC-AUC de 0,785 no conjunto de teste. Os resultados completos estão no `RELATORIO.md` e em `resultados/`.
