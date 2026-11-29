"""Preparação dos dados do datatran (PRF).

Fonte única das transformações usadas nos notebooks 02 e 03.

Duas camadas:

1. `criar_atributos`: transformações linha a linha, sem estado (não aprendem nada
   dos dados), portanto podem ser aplicadas antes da validação cruzada.
2. `construir_preprocessador`: imputação, codificação e escala. Aprendem estatísticas
   dos dados e por isso ficam dentro do `Pipeline`, ajustadas só nos folds de treino.
"""
from __future__ import annotations

import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
TARGET = "classificacao_acidente"

# Textos que a PRF usa para "não preenchido".
AUSENTES_IMPLICITOS = {"ignorado", "ignorada", "(null)", "null", "não informado", "nao informado", "na", "nan", ""}

# Caixa delimitadora aproximada do Brasil.
LAT_MIN, LAT_MAX = -34.0, 5.5
LON_MIN, LON_MAX = -74.5, -34.5

NUMERICAS = ["km", "latitude", "longitude", "veiculos", "hora_sin", "hora_cos", "mes_sin", "mes_cos"]

# Indicadores extraídos de `tracado_via` (termos sem acento, em minúsculas).
FLAGS_TRACADO = {
    "tem_curva": ("curva",),
    "tem_aclive_declive": ("aclive", "declive"),
    "tem_intersecao": ("intersecao", "rotatoria", "retorno"),
    "em_obras": ("obras", "desvio"),
    "tem_ponte_viaduto_tunel": ("ponte", "viaduto", "tunel"),
}
FLAGS = list(FLAGS_TRACADO)

CATEGORICAS = [
    "dia_semana", "uf", "br", "fase_dia", "sentido_via", "condicao_metereologica",
    "tipo_pista", "uso_solo", "tipo_acidente", "causa_acidente",
]

# Só são conhecidas depois do acidente. Mantidas por padrão; o notebook 03 compara
# o desempenho com e sem elas.
POS_FATO = ["tipo_acidente", "causa_acidente"]


def raiz_do_projeto() -> Path:
    """Raiz do repositório, rodando da raiz ou de dentro de notebooks/."""
    atual = Path.cwd()
    return atual if (atual / "data").exists() else atual.parent


def carregar_treino(raiz: Path | None = None) -> pd.DataFrame:
    return _carregar("train.csv", raiz)


def carregar_teste(raiz: Path | None = None) -> pd.DataFrame:
    """Usar uma única vez, na avaliação final."""
    return _carregar("test.csv", raiz)


def _carregar(nome: str, raiz: Path | None) -> pd.DataFrame:
    caminho = (raiz or raiz_do_projeto()) / "data" / "interim" / nome
    if not caminho.exists():
        raise FileNotFoundError(f"{caminho} não existe. Rode antes o notebooks/01_exploracao.ipynb.")
    return pd.read_csv(caminho, low_memory=False)


def _sem_acento(texto: str) -> str:
    return unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode("ascii").lower()


def criar_atributos(df: pd.DataFrame) -> pd.DataFrame:
    """Limpeza e engenharia de atributos linha a linha (sem estado)."""
    out = df.copy()

    # Texto: remove espaços e transforma ausentes implícitos em NaN.
    for col in out.columns:
        if not pd.api.types.is_numeric_dtype(out[col]):
            s = out[col].astype(object).where(out[col].notna(), np.nan)
            s = s.map(lambda v: v.strip() if isinstance(v, str) else v)
            implicito = s.map(lambda v: isinstance(v, str) and v.lower() in AUSENTES_IMPLICITOS)
            out[col] = s.mask(implicito, np.nan)

    # Hora cíclica: 23h fica vizinha de 0h.
    hora = pd.to_datetime(out["horario"], format="%H:%M:%S", errors="coerce")
    hora_decimal = hora.dt.hour + hora.dt.minute / 60
    out["hora_sin"] = np.sin(2 * np.pi * hora_decimal / 24)
    out["hora_cos"] = np.cos(2 * np.pi * hora_decimal / 24)

    # Mês cíclico, para capturar sazonalidade.
    if "data_inversa" in out.columns:
        mes = pd.to_datetime(out["data_inversa"], errors="coerce").dt.month
    else:
        mes = pd.Series(np.nan, index=out.index)
    out["mes_sin"] = np.sin(2 * np.pi * (mes - 1) / 12)
    out["mes_cos"] = np.cos(2 * np.pi * (mes - 1) / 12)

    # tracado_via: coluna multivalorada vira indicadores binários.
    tracado = out["tracado_via"].map(lambda v: _sem_acento(v) if isinstance(v, str) else "")
    for flag, termos in FLAGS_TRACADO.items():
        out[flag] = tracado.map(lambda t: int(any(termo in t for termo in termos)))

    # Coordenadas zeradas ou fora do Brasil são erro de registro: viram ausentes.
    lat, lon = out["latitude"], out["longitude"]
    invalida = (lat == 0) | (lon == 0) | ~lat.between(LAT_MIN, LAT_MAX) | ~lon.between(LON_MIN, LON_MAX)
    out.loc[invalida, ["latitude", "longitude"]] = np.nan

    # br é identificador de rodovia, não quantidade: tratada como categoria.
    out["br"] = out["br"].map(lambda v: f"BR-{int(v)}" if pd.notna(v) else np.nan).astype(object)

    out = out[NUMERICAS + FLAGS + CATEGORICAS]
    # dtype object garante o mesmo comportamento do scikit-learn em qualquer versão do pandas.
    out[CATEGORICAS] = out[CATEGORICAS].astype(object)
    return out


def separar_xy(df: pd.DataFrame, alvo: str = "multiclasse") -> tuple[pd.DataFrame, pd.Series]:
    """Devolve X (com atributos criados) e y.

    alvo="multiclasse": as três classes originais.
    alvo="binario": 1 para acidente com vítima fatal, 0 para os demais.
    """
    y = df[TARGET].astype(str).str.strip()
    if alvo == "binario":
        y = y.str.contains("Fatais", case=False).astype(int)
    elif alvo != "multiclasse":
        raise ValueError("alvo deve ser 'multiclasse' ou 'binario'")
    X = criar_atributos(df.drop(columns=[TARGET]))
    return X, y


def construir_preprocessador(excluir: tuple[str, ...] | list[str] = (), frequencia_minima: float = 0.01) -> ColumnTransformer:
    """Imputação, codificação e escala. Sempre usado dentro de um Pipeline."""
    numericas = [c for c in NUMERICAS if c not in excluir]
    flags = [c for c in FLAGS if c not in excluir]
    categoricas = [c for c in CATEGORICAS if c not in excluir]

    numerico = Pipeline([
        # Mediana: robusta à assimetria e aos extremos de km e coordenadas.
        # add_indicator preserva a informação de que o valor estava ausente.
        ("imputar", SimpleImputer(strategy="median", add_indicator=True)),
        ("escalar", StandardScaler()),
    ])
    categorico = Pipeline([
        # Categoria própria: "não foi possível aferir" é informação, não ruído.
        ("imputar", SimpleImputer(strategy="constant", fill_value="Desconhecido")),
        # Categorias com menos de 1% das linhas são agrupadas, o que controla a
        # dimensionalidade de uf, br e causa_acidente.
        ("codificar", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                    min_frequency=frequencia_minima, sparse_output=False)),
    ])
    return ColumnTransformer(
        [("num", numerico, numericas), ("flag", "passthrough", flags), ("cat", categorico, categoricas)],
        verbose_feature_names_out=False,
    )
