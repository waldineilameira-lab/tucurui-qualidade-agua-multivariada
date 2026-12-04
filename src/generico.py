"""
Modo genérico: a mesma análise da dissertação aplicada a qualquer corpo hídrico.

Fluxo:
    1. ler um CSV qualquer de monitoramento (uma amostra por linha);
    2. escolher os parâmetros numéricos que entram na análise;
    3. autoescalar (escore z), fazer a ACP e o agrupamento de Ward;
    4. descrever cada grupo em linguagem simples;
    5. comparar os valores medidos com a Resolução CONAMA 357/2005,
       na classe de água escolhida (doce, salobra ou salina).

Todas as funções são puras (sem Streamlit), para poderem ser testadas
e reaproveitadas pelo app e pelos scripts de figuras.
"""

from __future__ import annotations

import io
import re
import unicodedata
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage

from src.modelo import ResultadoACP, acp

# =========================================================================== CONAMA 357/2005
#
# Limites da Resolução CONAMA 357/2005 (arts. 14 a 22, tabelas I a IX), na unidade
# de referência de cada parâmetro. Um limite é (mínimo, máximo); None = sem limite.
# Parâmetros que dependem de condições (fósforo em água doce, nitrogênio amoniacal
# em água doce) são tratados à parte em `limite_para`.
# Parâmetro ausente numa classe = a resolução não o lista para aquela classe.

PARAMETROS_CONAMA: dict[str, dict] = {
    "OD":    {"nome": "Oxigênio dissolvido", "unidade": "mg/L",
              "apelidos": ["od", "oxigenio dissolvido", "oxigenio", "do", "o2"]},
    "pH":    {"nome": "pH", "unidade": "",
              "apelidos": ["ph"]},
    "Turb":  {"nome": "Turbidez", "unidade": "UNT",
              "apelidos": ["turb", "turbidez", "turbidity", "ntu", "unt"]},
    "DBO":   {"nome": "DBO (5 dias, 20 °C)", "unidade": "mg/L",
              "apelidos": ["dbo", "dbo5", "bod"]},
    "Clor":  {"nome": "Clorofila a", "unidade": "µg/L",
              "apelidos": ["clorofila", "clorofila a", "chla", "chl a", "pig", "pigmentacao"]},
    "SDT":   {"nome": "Sólidos dissolvidos totais", "unidade": "mg/L",
              "apelidos": ["sdt", "solidos dissolvidos", "solidos dissolvidos totais", "tds"]},
    "P":     {"nome": "Fósforo total", "unidade": "mg/L",
              "apelidos": ["p", "pt", "fosforo", "fosforo total", "p total", "total phosphorus"]},
    "NO3":   {"nome": "Nitrato (como N)", "unidade": "mg/L",
              "apelidos": ["no3", "nitrato", "nitrate", "n-no3"]},
    "NO2":   {"nome": "Nitrito (como N)", "unidade": "mg/L",
              "apelidos": ["no2", "nitrito", "nitrite", "n-no2"]},
    "NAmon": {"nome": "Nitrogênio amoniacal total", "unidade": "mg/L",
              "apelidos": ["nh4", "nh3", "amonia", "nitrogenio amoniacal",
                           "n amoniacal", "amoniacal", "n-nh4"]},
    "Fe":    {"nome": "Ferro dissolvido", "unidade": "mg/L",
              "apelidos": ["fe", "ferro", "ferro dissolvido", "fe dissolvido"]},
    "Mn":    {"nome": "Manganês total", "unidade": "mg/L",
              "apelidos": ["mn", "manganes", "manganes total"]},
    "Al":    {"nome": "Alumínio dissolvido", "unidade": "mg/L",
              "apelidos": ["al", "aluminio", "aluminio dissolvido"]},
    "Cu":    {"nome": "Cobre dissolvido", "unidade": "mg/L",
              "apelidos": ["cu", "cobre", "cobre dissolvido"]},
    "Pb":    {"nome": "Chumbo total", "unidade": "mg/L",
              "apelidos": ["pb", "chumbo", "chumbo total"]},
    "Cd":    {"nome": "Cádmio total", "unidade": "mg/L",
              "apelidos": ["cd", "cadmio", "cadmio total"]},
    "Hg":    {"nome": "Mercúrio total", "unidade": "mg/L",
              "apelidos": ["hg", "mercurio", "mercurio total"]},
    "Zn":    {"nome": "Zinco total", "unidade": "mg/L",
              "apelidos": ["zn", "zinco", "zinco total"]},
    "Ni":    {"nome": "Níquel total", "unidade": "mg/L",
              "apelidos": ["ni", "niquel", "niquel total"]},
    "Cr":    {"nome": "Cromo total", "unidade": "mg/L",
              "apelidos": ["cr", "cromo", "cromo total"]},
    "As":    {"nome": "Arsênio total", "unidade": "mg/L",
              "apelidos": ["as", "arsenio", "arsenio total"]},
    "COT":   {"nome": "Carbono orgânico total", "unidade": "mg/L",
              "apelidos": ["cot", "toc", "carbono organico total"]},
    "Colif": {"nome": "Coliformes termotolerantes", "unidade": "NMP/100 mL",
              "apelidos": ["coliformes", "coliformes termotolerantes", "e coli",
                           "coli termotolerantes", "cf"]},
}

# Fatores para levar a unidade informada pelo usuário à unidade de referência
CONVERSOES = {
    "mg/L": {"mg/L": 1.0, "µg/L": 0.001},
    "µg/L": {"µg/L": 1.0, "mg/L": 1000.0},
}

AMBIENTES = {"doce": "Água doce", "salobra": "Água salobra", "salina": "Água salina"}
CLASSES = {"doce": [1, 2, 3], "salobra": [1, 2], "salina": [1, 2]}
TIPOS_FOSFORO = {"lentico": "Lêntico (lago, reservatório)",
                 "intermediario": "Intermediário (tributário de lêntico)",
                 "lotico": "Lótico (rio)"}

_COMUNS_DOCE = {
    1: {"OD": (6.0, None), "pH": (6.0, 9.0), "Turb": (None, 40.0), "DBO": (None, 3.0),
        "Clor": (None, 10.0), "SDT": (None, 500.0), "NO3": (None, 10.0), "NO2": (None, 1.0),
        "Fe": (None, 0.3), "Mn": (None, 0.1), "Al": (None, 0.1), "Cu": (None, 0.009),
        "Pb": (None, 0.01), "Cd": (None, 0.001), "Hg": (None, 0.0002), "Zn": (None, 0.18),
        "Ni": (None, 0.025), "Cr": (None, 0.05), "As": (None, 0.01), "Colif": (None, 200.0)},
    2: {"OD": (5.0, None), "pH": (6.0, 9.0), "Turb": (None, 100.0), "DBO": (None, 5.0),
        "Clor": (None, 30.0), "SDT": (None, 500.0), "NO3": (None, 10.0), "NO2": (None, 1.0),
        "Fe": (None, 0.3), "Mn": (None, 0.1), "Al": (None, 0.1), "Cu": (None, 0.009),
        "Pb": (None, 0.01), "Cd": (None, 0.001), "Hg": (None, 0.0002), "Zn": (None, 0.18),
        "Ni": (None, 0.025), "Cr": (None, 0.05), "As": (None, 0.01), "Colif": (None, 1000.0)},
    3: {"OD": (4.0, None), "pH": (6.0, 9.0), "Turb": (None, 100.0), "DBO": (None, 10.0),
        "Clor": (None, 60.0), "SDT": (None, 500.0), "NO3": (None, 10.0), "NO2": (None, 1.0),
        "Fe": (None, 5.0), "Mn": (None, 0.5), "Al": (None, 0.2), "Cu": (None, 0.013),
        "Pb": (None, 0.033), "Cd": (None, 0.01), "Hg": (None, 0.002), "Zn": (None, 5.0),
        "Ni": (None, 0.025), "Cr": (None, 0.05), "As": (None, 0.033), "Colif": (None, 4000.0)},
}

LIMITES = {
    "doce": _COMUNS_DOCE,
    "salina": {
        1: {"OD": (6.0, None), "pH": (6.5, 8.5), "P": (None, 0.062), "NO3": (None, 0.40),
            "NO2": (None, 0.07), "NAmon": (None, 0.40), "Fe": (None, 0.3), "Mn": (None, 0.1),
            "Al": (None, 1.5), "Cu": (None, 0.005), "Pb": (None, 0.01), "Cd": (None, 0.005),
            "Hg": (None, 0.0002), "Zn": (None, 0.09), "Ni": (None, 0.025), "Cr": (None, 0.05),
            "As": (None, 0.01), "COT": (None, 3.0), "Colif": (None, 1000.0)},
        2: {"OD": (5.0, None), "pH": (6.5, 8.5), "P": (None, 0.093), "NO3": (None, 0.70),
            "NO2": (None, 0.20), "NAmon": (None, 0.70), "Cu": (None, 0.0078),
            "Pb": (None, 0.21), "Cd": (None, 0.04), "Hg": (None, 0.0018), "Zn": (None, 0.12),
            "Ni": (None, 0.074), "Cr": (None, 1.1), "As": (None, 0.069), "COT": (None, 5.0),
            "Colif": (None, 2500.0)},
    },
    "salobra": {
        1: {"OD": (5.0, None), "pH": (6.5, 8.5), "P": (None, 0.124), "NO3": (None, 0.40),
            "NO2": (None, 0.07), "NAmon": (None, 0.40), "Fe": (None, 0.3), "Mn": (None, 0.1),
            "Al": (None, 0.1), "Cu": (None, 0.005), "Pb": (None, 0.01), "Cd": (None, 0.005),
            "Hg": (None, 0.0002), "Zn": (None, 0.09), "Ni": (None, 0.025), "Cr": (None, 0.05),
            "As": (None, 0.01), "COT": (None, 3.0), "Colif": (None, 1000.0)},
        2: {"OD": (4.0, None), "pH": (6.5, 8.5), "P": (None, 0.186), "NO3": (None, 0.70),
            "NO2": (None, 0.20), "NAmon": (None, 0.70), "Cu": (None, 0.0078),
            "Pb": (None, 0.21), "Cd": (None, 0.04), "Hg": (None, 0.0018), "Zn": (None, 0.12),
            "Ni": (None, 0.074), "Cr": (None, 1.1), "As": (None, 0.069), "COT": (None, 5.0),
            "Colif": (None, 2500.0)},
    },
}

# Água doce: fósforo total conforme o tipo de ambiente (mg/L P)
FOSFORO_DOCE = {
    1: {"lentico": 0.020, "intermediario": 0.025, "lotico": 0.1},
    2: {"lentico": 0.030, "intermediario": 0.050, "lotico": 0.1},
    3: {"lentico": 0.05, "intermediario": 0.075, "lotico": 0.15},
}

# Água doce: nitrogênio amoniacal total conforme o pH (mg/L N)
# (pH máximo da faixa, limite); a última faixa vale para pH > 8,5
AMONIA_DOCE = {
    1: [(7.5, 3.7), (8.0, 2.0), (8.5, 1.0), (99, 0.5)],
    2: [(7.5, 3.7), (8.0, 2.0), (8.5, 1.0), (99, 0.5)],
    3: [(7.5, 13.3), (8.0, 5.6), (8.5, 2.2), (99, 1.0)],
}

NOTAS_CONAMA = [
    "Limites da Resolução CONAMA 357/2005 (arts. 14 a 22). Coliformes: o limite vale para "
    "80% ou mais de pelo menos 6 amostras no ano, não para uma amostra isolada.",
    "Nas águas salinas, o pH também não deve variar mais de 0,2 unidade em relação ao natural.",
    "A comparação é uma triagem. O enquadramento oficial do corpo d'água é definido pelo "
    "órgão gestor e pode ter condições específicas.",
]


def limite_para(ambiente: str, classe: int, parametro: str, *,
                tipo_fosforo: str = "lentico", ph: float | None = None) -> tuple:
    """Limite (mínimo, máximo) de um parâmetro numa classe; (None, None) se não houver."""
    if ambiente == "doce" and parametro == "P":
        return (None, FOSFORO_DOCE[classe][tipo_fosforo])
    if ambiente == "doce" and parametro == "NAmon":
        faixas = AMONIA_DOCE[classe]
        if ph is None or pd.isna(ph):
            return (None, faixas[0][1])
        for ph_max, lim in faixas:
            if ph <= ph_max:
                return (None, lim)
    return LIMITES[ambiente][classe].get(parametro, (None, None))


def texto_limite(minimo, maximo) -> str:
    if minimo is not None and maximo is not None:
        return f"{minimo:g} a {maximo:g}"
    if minimo is not None:
        return f"≥ {minimo:g}"
    if maximo is not None:
        return f"≤ {maximo:g}"
    return "—"


# =========================================================================== leitura do CSV

def _normalizar(texto: str) -> str:
    texto = unicodedata.normalize("NFKD", str(texto)).encode("ascii", "ignore").decode()
    texto = re.sub(r"\(.*?\)|\[.*?\]", " ", texto.lower())     # tira unidades entre parênteses
    texto = re.sub(r"[^a-z0-9]+", " ", texto)
    return texto.strip()


def ler_csv(arquivo) -> pd.DataFrame:
    """Lê CSV com separador ',' ou ';' e decimal '.' ou ',' (padrão brasileiro).

    Aceita caminho, bytes ou objeto de arquivo (como o do st.file_uploader).
    """
    if hasattr(arquivo, "read"):
        conteudo = arquivo.read()
    elif isinstance(arquivo, (bytes, bytearray)):
        conteudo = bytes(arquivo)
    else:
        with open(arquivo, "rb") as f:
            conteudo = f.read()
    for codificacao in ("utf-8-sig", "latin-1"):
        try:
            texto = conteudo.decode(codificacao)
            break
        except UnicodeDecodeError:
            continue
    primeira = texto.splitlines()[0] if texto else ""
    sep = ";" if primeira.count(";") > primeira.count(",") else ","
    df = pd.read_csv(io.StringIO(texto), sep=sep)
    df.columns = [str(c).strip() for c in df.columns]

    # Colunas de texto que na verdade são números com vírgula decimal ("7,25")
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            limpa = df[c].astype(str).str.strip().str.replace(" ", "", regex=False)
            if sep == ";":
                limpa = limpa.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
            convertida = pd.to_numeric(limpa.replace({"": np.nan, "nan": np.nan}),
                                       errors="coerce")
            preenchidos = df[c].notna() & (df[c].astype(str).str.strip() != "")
            if preenchidos.any() and convertida[preenchidos].notna().mean() >= 0.9:
                df[c] = convertida
    return df


def colunas_numericas(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]


def sugerir_parametros(df: pd.DataFrame) -> list[str]:
    """Colunas numéricas que parecem parâmetros (exclui ano, mês, coordenadas e códigos)."""
    excluir = {"ano", "mes", "dia", "year", "month", "lat", "latitude", "lon", "long",
               "longitude", "id", "codigo", "campanha", "profundidade", "hora", "x", "y"}
    return [c for c in colunas_numericas(df)
            if _normalizar(c) not in excluir and df[c].nunique(dropna=True) > 1]


def sugerir_rotulo(df: pd.DataFrame) -> list[str]:
    """Colunas não numéricas (ou ano/data) que podem identificar a amostra."""
    nomes = {"ponto", "estacao", "local", "codigo", "amostra", "campanha", "data", "ano",
             "mes", "periodo", "estacao do ano"}
    texto = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    preferidas = [c for c in df.columns if _normalizar(c) in nomes]
    return list(dict.fromkeys(preferidas + texto))


def sugerir_conama(coluna: str) -> str | None:
    """Tenta reconhecer o parâmetro CONAMA pelo nome da coluna."""
    alvo = _normalizar(coluna)
    for chave, info in PARAMETROS_CONAMA.items():
        if alvo in info["apelidos"] or alvo == chave.lower():
            return chave
    for chave, info in PARAMETROS_CONAMA.items():         # começo do nome ("od mg l")
        if any(alvo.split(" ")[0] == a for a in info["apelidos"] if " " not in a):
            return chave
    return None


def sugerir_unidade(coluna: str, parametro: str | None) -> str:
    """Unidade provável pelo nome da coluna; senão, a de referência da CONAMA."""
    texto = str(coluna).lower()
    if "µg" in texto or "ug/l" in texto or "μg" in texto:
        return "µg/L"
    if "mg/l" in texto or "mg l" in texto:
        return "mg/L"
    return PARAMETROS_CONAMA[parametro]["unidade"] if parametro else ""


# =========================================================================== análise

@dataclass
class ResultadoGenerico:
    dados: pd.DataFrame            # amostras usadas, valores originais
    z: pd.DataFrame                # autoescalado
    parametros: list[str]
    rotulos: pd.Series             # nome de cada amostra nos gráficos
    acp: ResultadoACP
    ligacao: np.ndarray            # matriz de ligação de Ward
    grupos: pd.Series
    n_grupos: int
    n_sugerido: int
    removidas: list[str]           # avisos sobre linhas/colunas descartadas

    @property
    def perfil(self) -> pd.DataFrame:
        """Média padronizada (z) de cada parâmetro por grupo (linhas = parâmetros)."""
        return self.z.groupby(self.grupos).mean().T

    def cargas(self, n: int = 2) -> pd.DataFrame:
        return self.acp.cargas(n)


def autoescalar(X: pd.DataFrame) -> pd.DataFrame:
    """Escore z de cada coluna (desvio amostral, n − 1, como no Minitab)."""
    return (X - X.mean()) / X.std(ddof=1)


def sugerir_n_grupos(Z: np.ndarray, maximo: int = 6) -> int:
    """Número de grupos pelo maior salto entre fusões sucessivas do dendrograma."""
    alturas = Z[:, 2]
    n = len(alturas) + 1
    maximo = max(2, min(maximo, n - 1))
    # cortar entre a fusão que deixa k grupos e a que deixa k − 1
    saltos = {k: alturas[n - k] - alturas[n - k - 1] for k in range(2, maximo + 1)}
    return max(saltos, key=saltos.get)


def analisar(df: pd.DataFrame, parametros: list[str], *, rotulo: list[str] | None = None,
             faltantes: str = "remover", n_grupos: int | None = None) -> ResultadoGenerico:
    """ACP + agrupamento de Ward num conjunto qualquer de amostras.

    faltantes: "remover" descarta linhas com algum valor vazio;
               "mediana" preenche com a mediana do parâmetro.
    """
    if len(parametros) < 2:
        raise ValueError("Escolha pelo menos 2 parâmetros.")
    avisos: list[str] = []
    dados = df.copy()
    X = dados[parametros].apply(pd.to_numeric, errors="coerce")

    vazias = [p for p in parametros if X[p].isna().all()]
    if vazias:
        avisos.append(f"Parâmetros sem nenhum valor numérico, retirados: {', '.join(vazias)}")
    parametros = [p for p in parametros if p not in vazias]

    if faltantes == "mediana":
        n_vazios = int(X[parametros].isna().sum().sum())
        if n_vazios:
            avisos.append(f"{n_vazios} valores vazios preenchidos com a mediana do parâmetro.")
        X = X[parametros].fillna(X[parametros].median())
    else:
        completas = X[parametros].notna().all(axis=1)
        if (~completas).sum():
            avisos.append(f"{int((~completas).sum())} amostras com valores vazios foram "
                          "retiradas (use 'preencher com a mediana' para mantê-las).")
        X, dados = X.loc[completas, parametros], dados.loc[completas]

    constantes = [p for p in parametros if X[p].std(ddof=1) == 0 or pd.isna(X[p].std(ddof=1))]
    if constantes:
        avisos.append(f"Parâmetros sem variação, retirados: {', '.join(constantes)}")
        parametros = [p for p in parametros if p not in constantes]
        X = X[parametros]

    if len(parametros) < 2:
        raise ValueError("Sobraram menos de 2 parâmetros com variação. Escolha outros.")
    if len(X) < 4:
        raise ValueError("São necessárias pelo menos 4 amostras completas.")
    if len(X) < len(parametros):
        avisos.append(f"Há menos amostras ({len(X)}) que parâmetros ({len(parametros)}): "
                      "os resultados são apenas exploratórios.")

    if rotulo:
        rotulos = dados[rotulo].astype(str).agg(" · ".join, axis=1)
    else:
        rotulos = pd.Series([f"A{i + 1}" for i in range(len(dados))], index=dados.index)
    rotulos = _desduplicar(rotulos)

    z = autoescalar(X)
    res = acp(z, parametros)
    Z = linkage(z.to_numpy(), method="ward", metric="euclidean")
    sugerido = sugerir_n_grupos(Z)
    k = int(n_grupos or sugerido)
    k = max(2, min(k, len(X) - 1))
    brutos = fcluster(Z, t=k, criterion="maxclust")

    # Numera os grupos na ordem em que aparecem nos dados (Grupo 1 = o da primeira amostra)
    ordem: dict[int, str] = {}
    for g in brutos:
        ordem.setdefault(int(g), f"Grupo {len(ordem) + 1}")
    grupos = pd.Series([ordem[int(g)] for g in brutos], index=z.index, name="grupo")

    return ResultadoGenerico(dados=dados, z=z, parametros=parametros, rotulos=rotulos,
                             acp=res, ligacao=Z, grupos=grupos, n_grupos=k,
                             n_sugerido=sugerido, removidas=avisos)


def _desduplicar(s: pd.Series) -> pd.Series:
    contagem: dict[str, int] = {}
    saida = []
    for v in s:
        contagem[v] = contagem.get(v, 0) + 1
        saida.append(v if contagem[v] == 1 else f"{v} ({contagem[v]})")
    return pd.Series(saida, index=s.index)


def descrever_grupos(r: ResultadoGenerico, limiar: float = 0.5,
                     nomes: dict[str, str] | None = None) -> dict[str, str]:
    """Frase curta sobre cada grupo: parâmetros acima e abaixo da média geral."""
    nomes = nomes or {}
    perfil = r.perfil
    frases = {}
    for g in perfil.columns:
        col = perfil[g].sort_values()
        altos = [nomes.get(p, p) for p in col[col > limiar].sort_values(ascending=False).index]
        baixos = [nomes.get(p, p) for p in col[col < -limiar].index]
        partes = []
        if altos:
            partes.append("mais alto(s): " + ", ".join(altos[:4]))
        if baixos:
            partes.append("mais baixo(s): " + ", ".join(baixos[:4]))
        n = int((r.grupos == g).sum())
        frases[g] = (f"{n} amostra(s) · " + ("; ".join(partes) if partes
                                             else "valores próximos da média geral"))
    return frases


def resumo_componentes(r: ResultadoGenerico, n: int | None = None,
                       limiar: float = 0.6) -> pd.DataFrame:
    """Para cada componente de Kaiser: variância e parâmetros com carga forte."""
    n = n or max(r.acp.n_kaiser, 2)
    cargas = r.acp.cargas(n)
    linhas = []
    for i, cp in enumerate(cargas.columns):
        c = cargas[cp]
        pos = c[c >= limiar].sort_values(ascending=False).index.tolist()
        neg = c[c <= -limiar].sort_values().index.tolist()
        linhas.append({"Componente": cp, "Variância (%)": round(r.acp.variancia[i], 1),
                       "Acumulada (%)": round(r.acp.variancia[: i + 1].sum(), 1),
                       "Aumenta com": ", ".join(pos) or "—",
                       "Diminui com": ", ".join(neg) or "—"})
    return pd.DataFrame(linhas)


# =========================================================================== CONAMA

def checar_conama(df: pd.DataFrame, mapeamento: dict[str, tuple[str, str]],
                  ambiente: str, classe: int, *, tipo_fosforo: str = "lentico",
                  coluna_ph: str | None = None,
                  rotulos: pd.Series | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compara cada amostra com os limites da classe escolhida.

    mapeamento: {coluna do CSV: (parâmetro CONAMA, unidade informada)}.
    Retorna (resumo por parâmetro, lista de amostras fora do limite).
    """
    resumo, fora = [], []
    for coluna, (param, unidade) in mapeamento.items():
        if not param or coluna not in df.columns:
            continue
        info = PARAMETROS_CONAMA[param]
        ref = info["unidade"]
        fator = CONVERSOES.get(ref, {}).get(unidade, 1.0)
        valores = pd.to_numeric(df[coluna], errors="coerce") * fator
        ph = (pd.to_numeric(df[coluna_ph], errors="coerce") if coluna_ph in df.columns
              else pd.Series(np.nan, index=df.index))

        limites = [limite_para(ambiente, classe, param, tipo_fosforo=tipo_fosforo, ph=p)
                   for p in ph]
        minimos = pd.Series([lm[0] for lm in limites], index=df.index, dtype=float)
        maximos = pd.Series([lm[1] for lm in limites], index=df.index, dtype=float)
        if minimos.isna().all() and maximos.isna().all():
            resumo.append({"Parâmetro": info["nome"], "Coluna": coluna, "Unidade": ref,
                           "Limite": "não listado nesta classe", "Amostras": int(valores.notna().sum()),
                           "Fora do limite": None, "% fora": None, "Pior valor": None})
            continue

        abaixo = valores < minimos
        acima = valores > maximos
        violou = (abaixo | acima) & valores.notna()
        validas = int(valores.notna().sum())
        variavel = param == "NAmon" and ambiente == "doce"
        limite_txt = ("conforme o pH" if variavel and coluna_ph
                      else texto_limite(limites[0][0], limites[0][1]))
        pior = (valores[violou].min() if abaixo.any() and not acima.any()
                else valores[violou].max()) if violou.any() else None
        resumo.append({"Parâmetro": info["nome"], "Coluna": coluna, "Unidade": ref,
                       "Limite": limite_txt, "Amostras": validas,
                       "Fora do limite": int(violou.sum()),
                       "% fora": round(100 * violou.sum() / validas, 1) if validas else None,
                       "Pior valor": None if pior is None else float(pior)})
        for idx in df.index[violou]:
            fora.append({"Amostra": rotulos[idx] if rotulos is not None else idx,
                         "Parâmetro": info["nome"], "Valor": float(valores[idx]),
                         "Unidade": ref,
                         "Limite": texto_limite(limites[df.index.get_loc(idx)][0],
                                                limites[df.index.get_loc(idx)][1]),
                         "Situação": "abaixo do mínimo" if abaixo[idx] else "acima do máximo"})
    return pd.DataFrame(resumo), pd.DataFrame(fora)


# =========================================================================== exemplos

def exemplo_tucurui() -> pd.DataFrame:
    """Dados da dissertação (14 parâmetros autoescalados), no formato de um CSV qualquer."""
    from src.modelo import carregar_dados
    return carregar_dados().reset_index()


def exemplo_tucurui_unidades() -> pd.DataFrame:
    """8 parâmetros de Tucuruí em unidades reais (reconstruídos), para testar a CONAMA."""
    from src.modelo import RAIZ
    df = pd.read_csv(RAIZ / "data" / "tucurui_medias_reconstruidas.csv")
    return df.rename(columns={"T": "Temperatura (°C)", "pH": "pH", "CE": "Condutividade (µS/cm)",
                              "NH4": "NH4 (µg/L)", "PO4": "PO4 (µg/L)", "P": "P total (µg/L)",
                              "STS": "STS (mg/L)", "Turb": "Turbidez (UNT)"})


# =========================================================================== indicadores para o gestor
#
# Traduz a análise em números que um gestor lê sem conhecer estatística.
# O semáforo usa a % de amostras com pelo menos um parâmetro fora do limite:
#   até 10% → Adequado · até 30% → Atenção · acima de 30% → Crítico.
# Os cortes são um critério de triagem deste sistema (ajustáveis), não da CONAMA.

SEMAFORO = [(10.0, "Adequado", "#1a7f37"), (30.0, "Atenção", "#b25e00"),
            (float("inf"), "Crítico", "#c62828")]

NOMES_LOCAL = {"ponto", "estacao", "local", "localidade", "ponto de coleta", "estacao de coleta"}
NOMES_TEMPO = {"ano", "data", "campanha", "mes", "periodo", "data da coleta", "data coleta"}


def status_semaforo(pct: float) -> tuple[str, str]:
    for limite, nome, cor in SEMAFORO:
        if pct <= limite:
            return nome, cor
    return SEMAFORO[-1][1], SEMAFORO[-1][2]


def sugerir_coluna(df: pd.DataFrame, nomes: set[str]) -> str | None:
    for c in df.columns:
        if _normalizar(c) in nomes and df[c].nunique(dropna=True) > 1:
            return c
    return None


def nome_curto(coluna: str, mapeamento: dict | None = None) -> str:
    """Nome do parâmetro em linguagem simples (nome CONAMA ou coluna sem unidade)."""
    if mapeamento and coluna in mapeamento and mapeamento[coluna][0]:
        return PARAMETROS_CONAMA[mapeamento[coluna][0]]["nome"]
    return re.sub(r"\s*[\(\[].*?[\)\]]", "", str(coluna)).strip()


def _lista(itens: list[str]) -> str:
    itens = [i for i in itens if i]
    if len(itens) <= 1:
        return "".join(itens)
    return ", ".join(itens[:-1]) + " e " + itens[-1]


@dataclass
class Indicadores:
    n_amostras: int
    n_parametros: int
    n_comparados: int                  # parâmetros com limite na classe escolhida
    pct_fora: float | None             # % de amostras com pelo menos um parâmetro fora do limite
    n_parametros_fora: int
    criticos: pd.DataFrame             # parâmetro, % fora, nº de amostras fora
    por_local: pd.DataFrame | None     # local, amostras, % não conforme, status, principal problema
    tendencia: dict | None             # períodos comparados e variação da % fora do limite
    perfis: pd.DataFrame               # grupo, amostras, onde, % não conforme, status, características
    fator_principal: dict              # % explicado e parâmetros que mais pesam
    coluna_local: str | None
    coluna_tempo: str | None


def indicadores(r: ResultadoGenerico, mapeamento: dict[str, tuple[str, str]], ambiente: str,
                classe: int, *, tipo_fosforo: str = "lentico", coluna_ph: str | None = None,
                coluna_local: str | None = None, coluna_tempo: str | None = None) -> Indicadores:
    """Indicadores de gestão a partir da análise e da comparação com a CONAMA 357."""
    dados = r.dados
    coluna_local = coluna_local or sugerir_coluna(dados, NOMES_LOCAL)
    coluna_tempo = coluna_tempo or sugerir_coluna(dados, NOMES_TEMPO)

    # matriz amostra × parâmetro: True = fora do limite
    violacoes = pd.DataFrame(index=dados.index)
    for coluna, (param, unidade) in mapeamento.items():
        if not param or coluna not in dados.columns:
            continue
        fator = CONVERSOES.get(PARAMETROS_CONAMA[param]["unidade"], {}).get(unidade, 1.0)
        valores = pd.to_numeric(dados[coluna], errors="coerce") * fator
        ph = (pd.to_numeric(dados[coluna_ph], errors="coerce") if coluna_ph in dados.columns
              else pd.Series(np.nan, index=dados.index))
        lims = [limite_para(ambiente, classe, param, tipo_fosforo=tipo_fosforo, ph=p) for p in ph]
        if all(lm == (None, None) for lm in lims):
            continue
        mn = pd.Series([lm[0] for lm in lims], index=dados.index, dtype=float)
        mx = pd.Series([lm[1] for lm in lims], index=dados.index, dtype=float)
        violacoes[nome_curto(coluna, mapeamento)] = ((valores < mn) | (valores > mx)) & valores.notna()

    n = len(dados)
    tem_limites = violacoes.shape[1] > 0
    nao_conforme = violacoes.any(axis=1) if tem_limites else pd.Series(False, index=dados.index)

    criticos = pd.DataFrame(columns=["Parâmetro", "% fora", "Amostras fora"])
    if tem_limites:
        soma = violacoes.sum()
        criticos = (pd.DataFrame({"Parâmetro": soma.index, "Amostras fora": soma.values.astype(int),
                                  "% fora": (100 * soma.values / n).round(1)})
                    .query("`Amostras fora` > 0").sort_values("% fora", ascending=False)
                    .reset_index(drop=True))[["Parâmetro", "% fora", "Amostras fora"]]

    def _resumo_bloco(idx) -> tuple[float, str]:
        pct = 100 * nao_conforme.loc[idx].mean() if tem_limites else 0.0
        principal = ""
        if tem_limites and violacoes.loc[idx].values.any():
            principal = violacoes.loc[idx].sum().idxmax()
        return round(float(pct), 1), principal

    por_local = None
    if coluna_local:
        linhas = []
        for local, idx in dados.groupby(coluna_local, sort=True).groups.items():
            pct, principal = _resumo_bloco(idx)
            linhas.append({"Local": str(local), "Amostras": len(idx), "% não conforme": pct,
                           "Situação": status_semaforo(pct)[0],
                           "Principal problema": principal or "—"})
        por_local = (pd.DataFrame(linhas).sort_values("% não conforme", ascending=False)
                     .reset_index(drop=True))

    tendencia = None
    if coluna_tempo and tem_limites:
        periodos = sorted(dados[coluna_tempo].dropna().unique(), key=str)
        if len(periodos) >= 2:
            meio = len(periodos) // 2
            antes, depois = periodos[:meio], periodos[meio:]
            # sempre em % de amostras FORA do limite: maior = pior
            fa = 100 * nao_conforme[dados[coluna_tempo].isin(antes)].mean()
            fd = 100 * nao_conforme[dados[coluna_tempo].isin(depois)].mean()
            delta = fd - fa
            direcao = "piorou" if delta > 5 else "melhorou" if delta < -5 else "estável"
            tendencia = {"antes": f"{antes[0]} a {antes[-1]}" if len(antes) > 1 else str(antes[0]),
                         "depois": f"{depois[0]} a {depois[-1]}" if len(depois) > 1 else str(depois[0]),
                         "fora_antes": round(float(fa), 1),
                         "fora_depois": round(float(fd), 1),
                         "variacao": round(float(delta), 1), "direcao": direcao}

    perfil = r.perfil
    linhas = []
    for grupo in sorted(r.grupos.unique()):
        idx = r.grupos.index[r.grupos == grupo]
        pct, _ = _resumo_bloco(idx)
        col = perfil[grupo]
        altos = [nome_curto(p, mapeamento) for p in col[col > 0.5].sort_values(ascending=False).index[:3]]
        baixos = [nome_curto(p, mapeamento) for p in col[col < -0.5].sort_values().index[:3]]
        partes = ([f"mais {_lista(altos)}"] if altos else []) + ([f"menos {_lista(baixos)}"] if baixos else [])
        onde = ""
        if coluna_local:
            contagem = dados.loc[idx, coluna_local].astype(str).value_counts()
            onde = _lista(list(contagem.index[:3]))
        linhas.append({"Perfil": grupo, "Amostras": len(idx), "Onde": onde,
                       "% não conforme": pct, "Situação": status_semaforo(pct)[0],
                       "Características": "; ".join(partes) or "perto da média geral"})
    perfis = pd.DataFrame(linhas)

    cargas = r.acp.cargas(1).iloc[:, 0]
    principais = cargas.abs().sort_values(ascending=False).index[:3]
    fator = {"variancia": round(float(r.acp.variancia[0]), 1),
             "parametros": [nome_curto(p, mapeamento) for p in principais]}

    return Indicadores(n_amostras=n, n_parametros=len(r.parametros),
                       n_comparados=violacoes.shape[1],
                       pct_fora=round(float(100 * nao_conforme.mean()), 1) if tem_limites else None,
                       n_parametros_fora=len(criticos), criticos=criticos, por_local=por_local,
                       tendencia=tendencia, perfis=perfis, fator_principal=fator,
                       coluna_local=coluna_local, coluna_tempo=coluna_tempo)


def frases_gestor(ind: Indicadores) -> list[str]:
    """Três a cinco frases curtas com a leitura dos indicadores."""
    frases = []
    if ind.pct_fora is not None:
        frases.append(f"{ind.pct_fora:.0f}% das amostras têm pelo menos um parâmetro fora do limite "
                      f"({ind.n_comparados} parâmetros com limite na classe escolhida).")
    if len(ind.criticos):
        top = ind.criticos.head(3)
        frases.append("Parâmetros que mais saem do limite: " + _lista(
            [f"{p} ({v:.0f}% das amostras)" for p, v in zip(top["Parâmetro"], top["% fora"])]) + ".")
    if ind.por_local is not None and len(ind.por_local):
        pior = ind.por_local.iloc[0]
        if pior["% não conforme"] > 0:
            frases.append(f"Local mais crítico: {pior['Local']}, com {pior['% não conforme']:.0f}% das "
                          f"amostras fora do limite, principalmente em {pior['Principal problema']}.")
    if ind.tendencia:
        t = ind.tendencia
        if t["direcao"] == "estável":
            frases.append(f"Situação estável: {t['fora_antes']:.0f}% das amostras fora do limite em "
                          f"{t['antes']} e {t['fora_depois']:.0f}% em {t['depois']}.")
        else:
            verbo = "subiram" if t["direcao"] == "piorou" else "caíram"
            frases.append(f"A situação {t['direcao']}: as amostras fora do limite {verbo} de "
                          f"{t['fora_antes']:.0f}% ({t['antes']}) para {t['fora_depois']:.0f}% "
                          f"({t['depois']}).")
    f = ind.fator_principal
    frases.append(f"O principal fator de variação da qualidade ({f['variancia']:.0f}% da variação) "
                  f"envolve {_lista(f['parametros'])}.")
    return frases
