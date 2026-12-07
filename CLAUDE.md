# Contexto do projeto — Predição de Gravidade de Acidentes (PRF)

Trabalho prático de Machine Learning (G2). Classificação de `classificacao_acidente` (Sem Vítimas / Com Vítimas Feridas / Com Vítimas Fatais) a partir das circunstâncias do acidente, base `datatran` da PRF (agrupada por ocorrência), ano 2025.

Integrantes: Danilo Fernandes Araujo Gama, Joao Victor da Silva Carvalho, Lucas da Silva Nascimento.

**Prazos:** entrega final do repositório 07/12/2026 · apresentação 12/12/2026.

## Idioma

Toda a documentação, comentários e mensagens de commit são em português (pt-br), com acentuação correta.

## Estrutura

- `notebooks/01_exploracao.ipynb` — EDA; separa 80/20 estratificado e grava `data/interim/train.csv` e `test.csv`.
- `notebooks/02_preparacao.ipynb` — demonstra e justifica a preparação.
- `notebooks/03_modelagem_e_avaliacao.ipynb` — 4 modelos + Dummy, validação cruzada, poda, busca, ablação, importância e teste final.
- `src/preparacao.py` — fonte única da preparação (`criar_atributos` sem estado; `construir_preprocessador` dentro do `Pipeline`).
- `src/avaliacao.py` — métricas (F1-macro principal, recall da classe fatal, ROC-AUC OvR, acurácia balanceada).
- `RELATORIO.md` (relatório técnico), `DIARIO.md` (diário de bordo por sessão), `resultados/` (CSVs gerados pelo notebook 03).

## Como rodar

```bash
uv venv --python 3.14 .venv && uv pip install --python .venv/bin/python -r requirements.txt nbconvert ipykernel
.venv/bin/python -m ipykernel install --user --name prf-venv
cd notebooks
../.venv/bin/jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=prf-venv 01_exploracao.ipynb
```

O CSV não é versionado: `data/raw/datatran2025.csv` (baixar "Agrupados por ocorrência" no portal de dados abertos da PRF). `data/` e `.venv/` estão no `.gitignore`. O notebook 03 leva cerca de 6 a 9 minutos em 12 núcleos. Se o Python do sistema mudar de versão, o `.venv` quebra (as bibliotecas ficam na pasta da versão antiga): recrie-o com o comando acima.

## Estado em 06/12/2026

As cinco etapas foram executadas sobre os dados reais e o relatório está preenchido. A reprodução do zero foi conferida em 06/12/2026 (Sessão 04 do diário): métricas idênticas.

- Base: 72.529 linhas × 30 colunas; treino 58.022 / teste 14.506. Classes no treino: Feridas 77,46%, Sem Vítimas 15,36%, Fatais 7,18%.
- Alvo **multiclasse**, com `class_weight="balanced"`.
- Modelo escolhido: **HistGradientBoosting após a busca** — CV F1-macro 0,499 / ROC-AUC 0,782; teste F1-macro 0,504 / ROC-AUC 0,785 / recall fatal 0,674.
- Árvore final com `max_depth=3`, escolhida pela tabela de poda (validação cruzada).
- O MLP quase não prevê fatais (recall ≈ 0,13), porque não aceita `class_weight`: limitação registrada, não corrigida.
- Sem `tipo_acidente` e `causa_acidente`, o F1-macro cai para 0,401 (essas colunas são pós-fato; a versão principal as mantém).

## Regras importantes

- **O conjunto de teste já foi usado uma vez (commit `18d4cae`).** Não ajustar modelo, atributos ou hiperparâmetros com base no teste. Qualquer mudança feita a partir de agora precisa ser registrada no `DIARIO.md` como posterior à avaliação final, e o resultado do teste é reportado como está.
- Mantenha `AVALIAR_NO_TESTE` (notebook 03) como está e não reexecute o teste sem registrar no diário.
- Toda transformação que aprende estatísticas fica dentro do `Pipeline` (sem vazamento entre folds). Colunas de contagem de vítimas e `pessoas` são vazamento e nunca entram no modelo.
- Registrar cada sessão de trabalho no `DIARIO.md` (o que tentamos / o que deu errado / o que decidimos / próximos passos).

## Diário

Quatro sessões: 01 (25/10), 02 (15/11), 03 (29/11, avaliação final no teste) e 04 (06/12, reprodução, apresentação e fechamento). Não houve trabalho em 09/11/2026; essa sessão em branco foi removida e as seguintes renumeradas. As decisões da Sessão 02 foram confirmadas pelo grupo.

## Apresentação

Slides (10 minutos, 11 slides) no Claude: https://claude.ai/artifact/BxFFKgcvjCwzV9FrLHVRjD. Exportados em PowerPoint (fontes atuais embutidas) na raiz: `Predição de Gravidade de Acidentes (PRF) — Apresentação.pptx`. O `estudo_podcast.md` na raiz é material de estudo pessoal e fica fora do versionamento (`.gitignore`). Identidade visual do `icon.jpeg`: fundo `#061528`, verde `#45BC56`, amarelo `#F7D530` (marca risco e a classe fatal), azul `#0D5F97`, painel `#082A3F`. Divisão: Danilo (problema, vazamento, exploração), Joao Victor (preparação, modelos, ajustes), Lucas (resultados, erros, conclusões).

## Pendências

- Revisão do relatório em grupo.
- Ensaiar a apresentação (10 minutos) e exportar os slides em PDF.
