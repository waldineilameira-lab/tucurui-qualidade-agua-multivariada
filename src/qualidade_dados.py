"""Verificação automática da qualidade dos dados de monitoramento.

Roda antes da estatística e aponta o que pode distorcer o resultado:

  1. marcadores de texto      "TR", "<LD", "-", erros de planilha (#DIV/0!) etc.
  2. campanhas repetidas      mesmo local e mesma data aparecendo mais de uma vez
  3. campanhas copiadas       todos os valores iguais aos de outra campanha do mesmo local
  4. campanhas interpoladas   valores iguais à média de duas campanhas vizinhas
  5. lacunas                  % de valores vazios por parâmetro e local
  6. valores extremos         muito longe da mediana do local (escore robusto)

O módulo não altera os dados: devolve uma lista de achados para o usuário decidir.
Funciona com qualquer tabela que tenha uma coluna de local e colunas de ano e mês.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# Marcadores comuns em planilhas de laboratório e o que cada um significa
MARCADORES = {
    "TR": "traço (abaixo do limite de detecção)",
    "ND": "não detectado",
    "<LD": "abaixo do limite de detecção",
    "<LQ": "abaixo do limite de quantificação",
    "-": "sem medição",
    "*": "sem medição",
    "#DIV/0!": "erro de planilha (média de células vazias)",
    "#N/A": "erro de planilha",
    "#VALUE!": "erro de planilha",
}

LIMITE_LACUNA = 50.0      # % de vazios acima do qual o parâmetro é apontado
LIMITE_EXTREMO = 5.0      # escore robusto acima do qual o valor é apontado
MINIMO_COMUNS = 4         # parâmetros preenchidos em comum para comparar duas campanhas


@dataclass
class RelatorioQualidade:
    """Resultado da verificação."""
    achados: pd.DataFrame                 # uma linha por problema encontrado
    lacunas: pd.DataFrame                 # % de vazios por local × parâmetro
    marcadores: pd.DataFrame              # contagem de cada marcador por parâmetro
    numerico: pd.DataFrame                # dados convertidos para número
    avisos: list[str] = field(default_factory=list)

    def resumo(self) -> pd.DataFrame:
        """Quantos achados de cada tipo."""
        if self.achados.empty:
            return pd.DataFrame(columns=["tipo", "quantidade"])
        return (self.achados.groupby("tipo").size().rename("quantidade")
                .reset_index().sort_values("quantidade", ascending=False))

    def campanhas_suspeitas(self) -> pd.Index:
        """Índices das campanhas copiadas ou interpoladas (candidatas a sair da análise)."""
        tipos = {"campanha copiada", "campanha interpolada", "campanha repetida"}
        sel = self.achados[self.achados.tipo.isin(tipos)]
        return pd.Index(sel["indice"].unique())


def _normalizar(texto: str) -> str:
    return str(texto).strip().upper().replace(" ", "")


def converter(df: pd.DataFrame, parametros: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Converte para número (aceita vírgula decimal). Devolve (números, texto não numérico)."""
    texto = df[parametros].astype("string").fillna("").apply(lambda s: s.str.strip())
    numeros = texto.apply(lambda s: pd.to_numeric(s.str.replace(",", ".", regex=False),
                                                  errors="coerce"))
    nao_numerico = texto.where(numeros.isna() & (texto != ""), "")
    return numeros, nao_numerico


def _rotulo(linha: pd.Series, col_local: str, col_ano: str, col_mes: str) -> str:
    return f"{linha[col_local]} {int(linha[col_mes]):02d}/{int(linha[col_ano])}"


def _iguais(a: pd.Series, b: pd.Series, tol: float) -> bool:
    comuns = a.notna() & b.notna()
    return comuns.sum() >= MINIMO_COMUNS and np.allclose(a[comuns], b[comuns], rtol=0, atol=tol)


def verificar(df: pd.DataFrame, parametros: list[str], *, col_local: str = "ponto",
              col_ano: str = "ano", col_mes: str = "mes", tol: float = 1e-6
              ) -> RelatorioQualidade:
    """Verifica a tabela de campanhas e devolve o relatório de qualidade."""
    df = df.reset_index(drop=True)
    num, texto = converter(df, parametros)
    achados: list[dict] = []
    avisos: list[str] = []

    def achar(tipo, i, parametro="", detalhe=""):
        achados.append({"tipo": tipo, "indice": i,
                        "campanha": _rotulo(df.loc[i], col_local, col_ano, col_mes),
                        "parametro": parametro, "detalhe": detalhe})

    # 1. marcadores de texto
    contagem = {}
    for p in parametros:
        for i, valor in texto[p][texto[p] != ""].items():
            chave = _normalizar(valor)
            significado = MARCADORES.get(chave, "texto não reconhecido")
            contagem.setdefault(p, {}).setdefault(valor, 0)
            contagem[p][valor] += 1
            achar("marcador de texto", i, p, f'"{valor}": {significado}')
    marcadores = (pd.DataFrame(contagem).fillna(0).astype(int).T
                  if contagem else pd.DataFrame())

    # ordem cronológica dentro de cada local
    ordem = df.sort_values([col_local, col_ano, col_mes]).index

    # 2. campanhas repetidas (mesmo local, ano e mês)
    rep = df.loc[ordem].duplicated([col_local, col_ano, col_mes], keep="first")
    for i in rep[rep].index:
        achar("campanha repetida", i, detalhe="mesmo local e mesma data de outra linha")

    for local, idx in df.loc[ordem].groupby(col_local).groups.items():
        idx = list(idx)  # já em ordem cronológica

        # 3. campanhas copiadas: a mais recente de cada par idêntico é apontada
        copiadas = set()
        for a, b in itertools.combinations(idx, 2):
            if b in copiadas or rep.get(b, False):
                continue
            if _iguais(num.loc[a], num.loc[b], tol):
                copiadas.add(b)
                achar("campanha copiada", b,
                      detalhe=f"valores idênticos a {_rotulo(df.loc[a], col_local, col_ano, col_mes)}")

        # 4. campanhas interpoladas: média das duas anteriores ou das vizinhas
        for k in range(1, len(idx)):
            atual = idx[k]
            if atual in copiadas:
                continue
            pares = []
            if k >= 2:
                pares.append((idx[k - 2], idx[k - 1], "das duas campanhas anteriores"))
            if k + 1 < len(idx):
                pares.append((idx[k - 1], idx[k + 1], "da anterior e da seguinte"))
            for a, b, onde in pares:
                if _iguais(num.loc[atual], (num.loc[a] + num.loc[b]) / 2, tol):
                    achar("campanha interpolada", atual, detalhe=f"igual à média {onde}")
                    break

        # 6. valores extremos: escore robusto = |x − mediana| / (1,4826 · MAD)
        for p in parametros:
            x = num.loc[idx, p].dropna()
            if len(x) < 8:
                continue
            mad = 1.4826 * (x - x.median()).abs().median()
            if mad == 0:
                continue
            escore = (x - x.median()).abs() / mad
            for i, e in escore[escore > LIMITE_EXTREMO].items():
                achar("valor extremo", i, p,
                      f"{x[i]:g} (mediana do local {x.median():g}; escore robusto {e:.1f})")

    # 5. lacunas por local e parâmetro
    lacunas = (num.isna().groupby(df[col_local]).mean() * 100).round(1)
    for local, linha in lacunas.iterrows():
        for p, pct in linha.items():
            if pct > LIMITE_LACUNA:
                achados.append({"tipo": "lacuna", "indice": np.nan, "campanha": str(local),
                                "parametro": p, "detalhe": f"{pct:.0f}% das campanhas sem valor"})

    completas = num.notna().all(axis=1).sum()
    avisos.append(f"{completas} de {len(df)} campanhas têm todos os {len(parametros)} parâmetros.")

    tabela = pd.DataFrame(achados, columns=["tipo", "indice", "campanha", "parametro", "detalhe"])
    return RelatorioQualidade(tabela, lacunas, marcadores, num, avisos)
