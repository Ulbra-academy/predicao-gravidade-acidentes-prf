"""Métricas e utilitários de avaliação compartilhados."""
from __future__ import annotations

import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, make_scorer, recall_score, roc_auc_score


def rotulo_fatal(y) -> object:
    """Rótulo da classe de maior interesse (acidente com vítima fatal)."""
    classes = pd.unique(pd.Series(y))
    if set(classes) <= {0, 1}:
        return 1
    return next(c for c in classes if "fatais" in str(c).lower())


def metricas_cv(y) -> dict:
    """Dicionário de métricas para cross_validate / RandomizedSearchCV.

    A acurácia simples fica de fora de propósito: com classes desbalanceadas,
    um modelo que nunca prevê a classe fatal ainda teria acurácia alta.
    """
    fatal = rotulo_fatal(y)
    binario = fatal == 1
    return {
        "f1_macro": "f1_macro",
        "recall_fatal": make_scorer(recall_score, labels=[fatal], average="macro", zero_division=0),
        "roc_auc": "roc_auc" if binario else "roc_auc_ovr",
        "acuracia_balanceada": "balanced_accuracy",
    }


def resumir_cv(resultados: dict, tempo: bool = True) -> dict:
    """Média ± desvio-padrão das métricas de validação de um cross_validate."""
    linha = {}
    for chave, valores in resultados.items():
        if chave.startswith("test_"):
            linha[chave.removeprefix("test_")] = f"{valores.mean():.3f} ± {valores.std():.3f}"
    if tempo and "fit_time" in resultados:
        linha["tempo de treino (s)"] = round(float(resultados["fit_time"].mean()), 1)
    return linha


def avaliar(modelo, X, y) -> dict:
    """Métricas de um modelo já treinado sobre um conjunto (usar no teste uma vez só)."""
    fatal = rotulo_fatal(y)
    previsto = modelo.predict(X)
    proba = modelo.predict_proba(X)
    if fatal == 1:
        auc = roc_auc_score(y, proba[:, 1])
    else:
        auc = roc_auc_score(y, proba, multi_class="ovr", labels=modelo.classes_)
    return {
        "f1_macro": f1_score(y, previsto, average="macro"),
        "recall_fatal": recall_score(y, previsto, labels=[fatal], average="macro", zero_division=0),
        "roc_auc": auc,
        "acuracia_balanceada": balanced_accuracy_score(y, previsto),
    }
