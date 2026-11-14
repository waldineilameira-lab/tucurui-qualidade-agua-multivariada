"""
Dados diários de operação do reservatório da UHE Tucuruí, do Portal de Dados Abertos do ONS.

Fonte: https://dados.ons.org.br/dataset/dados-hidrologicos-res
Arquivos anuais: DADOS_HIDROLOGICOS_RES_{ANO}.csv, atualizados pelo ONS 3 vezes ao dia.
Dicionário de dados: DicionarioDados_DadosHidrologicosDiarios.pdf (ONS).
"""

from __future__ import annotations

import io
import urllib.request

import pandas as pd

URL_BASE = ("https://ons-aws-prod-opendata.s3.amazonaws.com/dataset/"
            "dados_hidrologicos_di/DADOS_HIDROLOGICOS_RES_{ano}.csv")
PAGINA_FONTE = "https://dados.ons.org.br/dataset/dados-hidrologicos-res"

# Colunas do dicionário de dados oficial do ONS que o app utiliza
VARIAVEIS = {
    "val_nivelmontante": ("Nível montante", "m"),
    "val_niveljusante": ("Nível jusante", "m"),
    "val_volumeutilcon": ("Volume útil", "%"),
    "val_vazaoafluente": ("Vazão afluente", "m³/s"),
    "val_vazaodefluente": ("Vazão defluente", "m³/s"),
    "val_vazaoturbinada": ("Vazão turbinada", "m³/s"),
    "val_vazaovertida": ("Vazão vertida", "m³/s"),
}


def _ler_csv(conteudo: bytes) -> pd.DataFrame:
    """Lê o CSV do ONS sem depender do separador (';' ou ',')."""
    texto = conteudo.decode("utf-8-sig", errors="replace")
    primeira_linha = texto.split("\n", 1)[0]
    separador = ";" if primeira_linha.count(";") > primeira_linha.count(",") else ","
    return pd.read_csv(io.StringIO(texto), sep=separador, dtype=str)


def baixar_ano(ano: int, timeout: int = 60) -> pd.DataFrame:
    """Baixa o arquivo anual completo (todos os reservatórios do SIN)."""
    req = urllib.request.Request(URL_BASE.format(ano=ano),
                                 headers={"User-Agent": "tucurui-portfolio/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resposta:
        return _ler_csv(resposta.read())


def filtrar_tucurui(bruto: pd.DataFrame) -> pd.DataFrame:
    """Filtra a UHE Tucuruí e converte datas e números."""
    bruto.columns = [c.strip().lower() for c in bruto.columns]
    nomes = bruto["nom_reservatorio"].fillna("").str.upper()
    nomes = nomes.str.normalize("NFKD").str.encode("ascii", "ignore").str.decode("ascii")
    df = bruto[nomes.str.contains("TUCURUI")].copy()

    df["data"] = pd.to_datetime(df["din_instante"], errors="coerce")
    for col in VARIAVEIS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col].str.replace(",", ".", regex=False), errors="coerce")
    colunas = ["data", "nom_reservatorio"] + [c for c in VARIAVEIS if c in df.columns]
    return df[colunas].dropna(subset=["data"]).sort_values("data").reset_index(drop=True)


def dados_tucurui(anos: list[int]) -> tuple[pd.DataFrame, list[str]]:
    """Junta os anos pedidos. Retorna (dados, avisos) sem interromper se um ano falhar."""
    partes, avisos = [], []
    for ano in sorted(set(anos)):
        try:
            partes.append(filtrar_tucurui(baixar_ano(ano)))
        except Exception as erro:  # rede, arquivo ainda não publicado, etc.
            avisos.append(f"{ano}: {type(erro).__name__} – {erro}")
    if not partes:
        return pd.DataFrame(), avisos
    return pd.concat(partes, ignore_index=True).drop_duplicates("data"), avisos


def resumo_atual(df: pd.DataFrame, dias_comparacao: int = 7) -> pd.DataFrame:
    """Último valor de cada variável e a variação em relação a N dias antes."""
    ultimo = df.iloc[-1]
    alvo = ultimo["data"] - pd.Timedelta(days=dias_comparacao)
    anterior = df[df["data"] <= alvo]
    anterior = anterior.iloc[-1] if len(anterior) else None
    linhas = []
    for col, (nome, unidade) in VARIAVEIS.items():
        if col not in df.columns or pd.isna(ultimo[col]):
            continue
        delta = None if anterior is None or pd.isna(anterior[col]) else ultimo[col] - anterior[col]
        linhas.append({"coluna": col, "variavel": nome, "unidade": unidade,
                       "valor": ultimo[col], "delta": delta})
    return pd.DataFrame(linhas)
