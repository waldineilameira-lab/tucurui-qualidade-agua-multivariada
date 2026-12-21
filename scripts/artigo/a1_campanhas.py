"""Passo 1 do artigo: monta a tabela de campanhas da camada superficial.

Lê a planilha organizada em 2015 (abas M1, M3, M5 e JT, 2004–2010) e grava uma linha por
campanha (ponto, ano, mês) com os 14 parâmetros, mantendo o texto original de cada célula
(por exemplo "TR", traço abaixo do limite de detecção). A conversão para número e a
verificação dos dados ficam no passo 2.

  M1 e M3: linhas "MD" (média das profundidades da camada superficial, feita na planilha).
  M5 e JT: linha da profundidade 0.

Uso:
    python scripts/artigo/a1_campanhas.py CAMINHO/Superficie_23_11_15_SEM_K_Na.xlsx

Saída: data/artigo/tucurui_superficie_campanhas_bruto.csv
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import openpyxl
import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
SAIDA = RAIZ / "data" / "artigo" / "tucurui_superficie_campanhas_bruto.csv"

MESES = {"JAN": 1, "FEV": 2, "MAR": 3, "ABR": 4, "MAI": 5, "JUN": 6,
         "JUL": 7, "AGO": 8, "SET": 9, "OUT": 10, "NOV": 11, "DEZ": 12}

# início do cabeçalho na planilha -> código usado no artigo
COLUNAS = {"Temp": "T", "OD": "OD", "pH": "pH", "Cond": "CE", "Fe+2": "Fe2", "Fe+3": "Fe3",
           "NH+4": "NH4", "NO-3": "NO3", "PO-4": "PO4", "P Total": "P", "STS": "STS",
           "Pig": "Pig", "Turb": "Turb", "ORP": "ORP"}
ABAS = ["M1-2004-2010", "M3-2004-2010", "M5-2004-2010", "JT-2004-2010"]


def _posicoes(cabecalho: list[str]) -> dict[str, int]:
    """Posição de cada parâmetro no cabeçalho (a primeira coluna que começa com o nome)."""
    pos: dict[str, int] = {}
    for j, nome in enumerate(cabecalho):
        for inicio, codigo in COLUNAS.items():
            if nome.startswith(inicio) and codigo not in pos:
                pos[codigo] = j
    return pos


def _texto(valor) -> str:
    """Valor da célula como texto, sem perder casas decimais."""
    if valor is None:
        return ""
    if isinstance(valor, float):
        return repr(valor)
    return str(valor).strip()


def ler_planilha(caminho: Path) -> pd.DataFrame:
    wb = openpyxl.load_workbook(caminho, read_only=True, data_only=True)
    linhas = []
    for aba in ABAS:
        ponto = aba[:2]
        valores = list(wb[aba].iter_rows(values_only=True))
        # a linha de cabeçalho é a que tem a coluna "DATA"
        i_cab = next(i for i, r in enumerate(valores)
                     if r and "DATA" in [str(c).strip() for c in r if c])
        cabecalho = [str(c).strip() if c else "" for c in valores[i_cab]]
        c_data = cabecalho.index("DATA")
        pos = _posicoes(cabecalho)
        for r in valores[i_cab + 1:]:
            if not r or r[c_data] is None:
                continue
            data = str(r[c_data]).strip().upper()
            media = re.match(r"MD\s*([A-Z]{3})[-/ ]?(\d{2})$", data)
            bruta = re.match(r"([A-Z]{3})[-/ ]?(\d{2})$", data)
            if ponto in ("M1", "M3") and media:
                mes, ano = media.groups()
            elif ponto in ("M5", "JT") and bruta and _texto(r[c_data + 1]) in ("0", "0.0"):
                mes, ano = bruta.groups()
            else:
                continue
            if mes not in MESES:
                continue
            linhas.append({"ponto": ponto, "ano": 2000 + int(ano), "mes": MESES[mes],
                           **{cod: _texto(r[j]) for cod, j in pos.items()}})
    return pd.DataFrame(linhas)


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    df = ler_planilha(Path(sys.argv[1]))
    SAIDA.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(SAIDA, index=False)
    print(f"{len(df)} campanhas gravadas em {SAIDA.relative_to(RAIZ)}")
    print(df.groupby("ponto").size().to_string())


if __name__ == "__main__":
    main()
