"""Testes do módulo de verificação da qualidade dos dados (dados sintéticos)."""
import numpy as np
import pandas as pd

from src.qualidade_dados import verificar

P = ["a", "b", "c", "d", "e"]


def tabela():
    rng = np.random.default_rng(1)
    linhas = []
    for mes in range(1, 13):
        valores = rng.normal(10, 1, len(P)).round(3)
        linhas.append({"ponto": "X", "ano": 2020, "mes": mes, **dict(zip(P, map(str, valores)))})
    df = pd.DataFrame(linhas)
    # mês 6 copiado do mês 2
    df.loc[5, P] = df.loc[1, P].values
    # mês 9 = média dos meses 7 e 8
    df.loc[8, P] = ((df.loc[6, P].astype(float) + df.loc[7, P].astype(float)) / 2).astype(str).values
    # marcadores e um valor extremo
    df.loc[0, "a"] = "TR"
    df.loc[3, "b"] = "#DIV/0!"
    df.loc[10, "c"] = "999"
    # linha repetida (mesmo ponto e data)
    return pd.concat([df, df.iloc[[11]]], ignore_index=True)


def test_encontra_cada_problema():
    r = verificar(tabela(), P)
    a = r.achados
    assert set(a[a.tipo == "campanha copiada"].campanha) == {"X 06/2020"}
    assert set(a[a.tipo == "campanha interpolada"].campanha) == {"X 09/2020"}
    assert len(a[a.tipo == "campanha repetida"]) == 1
    assert set(a[a.tipo == "marcador de texto"].parametro) == {"a", "b"}
    extremos = a[a.tipo == "valor extremo"]
    assert ("X 11/2020", "c") in set(zip(extremos.campanha, extremos.parametro))


def test_nao_altera_os_dados():
    df = tabela()
    copia = df.copy()
    verificar(df, P)
    pd.testing.assert_frame_equal(df, copia)


def test_virgula_decimal():
    df = pd.DataFrame({"ponto": ["X"] * 3, "ano": [2020] * 3, "mes": [1, 2, 3],
                       "a": ["1,5", "2,0", "3"], "b": ["1", "2", "3"]})
    r = verificar(df, ["a", "b"])
    assert r.numerico["a"].tolist() == [1.5, 2.0, 3.0]
    assert r.achados[r.achados.tipo == "marcador de texto"].empty
