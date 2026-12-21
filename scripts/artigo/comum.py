"""Funções compartilhadas pelos scripts do artigo (passos a2 a a5)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))

from src.qualidade_dados import verificar  # noqa: E402

DADOS = RAIZ / "data" / "artigo"
RESULTADOS = RAIZ / "resultados" / "artigo"
RESULTADOS.mkdir(parents=True, exist_ok=True)

PARAMETROS = ["T", "OD", "pH", "CE", "Fe2", "Fe3", "NH4", "NO3", "PO4", "P",
              "STS", "Pig", "Turb", "ORP"]
PONTOS = ["M1", "M3", "M5"]   # JT (jusante) fica fora: logo abaixo das turbinas

# Cheia (chuvas) de dezembro a abril, como na dissertação
MESES_CHEIA = {12, 1, 2, 3, 4}


def campanhas() -> tuple[pd.DataFrame, "RelatorioQualidade"]:
    """Campanhas de superfície de M1, M3 e M5 em número, com a coluna 'suspeita'."""
    bruto = pd.read_csv(DADOS / "tucurui_superficie_campanhas_bruto.csv",
                        dtype=str, keep_default_na=False)
    bruto = bruto[bruto.ponto.isin(PONTOS)].reset_index(drop=True)
    bruto[["ano", "mes"]] = bruto[["ano", "mes"]].astype(int)
    rel = verificar(bruto, PARAMETROS)
    df = pd.concat([bruto[["ponto", "ano", "mes"]], rel.numerico], axis=1)
    df["suspeita"] = df.index.isin(rel.campanhas_suspeitas())
    df["estacao"] = np.where(df.mes.isin(MESES_CHEIA), "cheia", "estiagem")
    return df, rel


def matriz_anual(df: pd.DataFrame) -> pd.DataFrame:
    """Média anual por ponto (a matriz usada na ACP), com rótulo 'M1-04'."""
    m = df.groupby(["ponto", "ano"])[PARAMETROS].mean()
    m.index = [f"{p}-{str(a)[2:]}" for p, a in m.index]
    m.index.name = "codigo"
    return m


def versoes() -> dict[str, pd.DataFrame]:
    """As quatro versões dos dados da análise de sensibilidade."""
    df, _ = campanhas()
    pub = pd.read_csv(DADOS / "tucurui_matriz_dissertacao.csv", index_col=0)
    limpa = df[~df.suspeita]
    return {
        "A": pub,
        "B": matriz_anual(df),
        "C": matriz_anual(limpa),
        "D": matriz_anual(limpa).drop(index="M1-07"),
    }


def rand_ajustado(a, b) -> float:
    """Índice de Rand ajustado entre duas partições (1 = idênticas)."""
    tab = pd.crosstab(pd.Series(list(a)), pd.Series(list(b))).to_numpy()
    comb = lambda n: n * (n - 1) / 2  # noqa: E731
    soma_ij = comb(tab).sum()
    soma_a, soma_b = comb(tab.sum(1)).sum(), comb(tab.sum(0)).sum()
    esperado = soma_a * soma_b / comb(tab.sum())
    maximo = (soma_a + soma_b) / 2
    return float((soma_ij - esperado) / (maximo - esperado)) if maximo != esperado else 1.0
