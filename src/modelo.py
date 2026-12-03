"""
Modelo estatístico do projeto: ACP, agrupamento de Ward e classificador de novas amostras.

Todas as funções são puras (sem Streamlit), para poderem ser testadas e reaproveitadas
tanto pelo app quanto pelo script de geração de gráficos estáticos.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage

RAIZ = Path(__file__).resolve().parents[1]
DADOS = RAIZ / "data" / "tucurui_autoescalado.csv"
ESCALA = RAIZ / "data" / "parametros_escala.json"

PARAMETROS = ["T", "OD", "pH", "CE", "Fe2", "Fe3", "NH4", "NO3",
              "PO4", "P", "STS", "Pig", "Turb", "ORP"]

# Parâmetros cuja média e desvio originais foram recuperados (erro < 0,01):
# são os únicos que podem ser digitados em unidades reais no classificador.
PARAMETROS_CLASSIFICADOR = ["T", "pH", "CE", "NH4", "PO4", "P", "STS", "Turb"]

NOMES = {
    "T": "Temperatura", "OD": "Oxigênio dissolvido", "pH": "pH",
    "CE": "Condutividade elétrica", "Fe2": "Íon ferroso (Fe²⁺)", "Fe3": "Íon férrico (Fe³⁺)",
    "NH4": "Amônia (NH₄⁺)", "NO3": "Nitrato (NO₃⁻)", "PO4": "Fosfato (PO₄³⁻)",
    "P": "Fósforo total", "STS": "Sólidos totais em suspensão", "Pig": "Pigmentação",
    "Turb": "Turbidez", "ORP": "Potencial de óxido-redução",
}

UNIDADES = {
    "T": "°C", "OD": "mg/L", "pH": "", "CE": "µS/cm", "Fe2": "µg/L", "Fe3": "µg/L",
    "NH4": "µg/L", "NO3": "µg/L", "PO4": "µg/L", "P": "µg/L", "STS": "mg/L",
    "Pig": "µg/L", "Turb": "NTU", "ORP": "mV",
}

# Valores de referência usados na dissertação (Resolução CONAMA 357/2005).
# (mínimo, máximo); None = sem limite naquele sentido.
REFERENCIAS = {
    "T": (None, 30.0), "pH": (6.0, 9.0), "NH4": (None, 5600.0),
    "PO4": (None, 50.0), "P": (None, 50.0), "Turb": (None, 100.0),
}

PONTOS = {"M1": "M1 · barragem", "M3": "M3 · calha central", "M5": "M5 · montante"}

GRUPOS = {
    "Grupo 1": "M1 2004–2007 e M3 2004–2006",
    "Grupo 2": "M1 2008–2010 e M3 2007–2010",
    "Grupo 3": "M5 · entrada do reservatório",
}

CORES_GRUPO = {"Grupo 1": "#1f77b4", "Grupo 2": "#ff7f0e", "Grupo 3": "#d62728"}
CORES_PONTO = {"M1": "#1f77b4", "M3": "#2ca02c", "M5": "#d62728"}


# --------------------------------------------------------------------------- dados

def carregar_dados(caminho: Path = DADOS) -> pd.DataFrame:
    """Matriz autoescalada: 21 amostras (ponto × ano) × 14 parâmetros."""
    return pd.read_csv(caminho).set_index("codigo")


def carregar_escala(caminho: Path = ESCALA) -> dict[str, dict[str, float]]:
    """Média e desvio padrão originais dos parâmetros do classificador."""
    return json.loads(Path(caminho).read_text(encoding="utf-8"))


def medias_reais(df: pd.DataFrame, escala: dict) -> pd.DataFrame:
    """Reconstrói as médias anuais em unidades reais (somente parâmetros com escala)."""
    reais = pd.DataFrame(
        {p: df[p] * escala[p]["dp"] + escala[p]["media"] for p in escala}, index=df.index
    )
    return pd.concat([df[["ponto", "ano"]], reais.round(2)], axis=1)


# --------------------------------------------------------------------------- ACP

@dataclass
class ResultadoACP:
    autovalores: np.ndarray
    autovetores: np.ndarray          # colunas = componentes
    escores: np.ndarray
    correlacoes: np.ndarray
    parametros: list[str]

    @property
    def variancia(self) -> np.ndarray:
        return self.autovalores / self.autovalores.sum() * 100

    @property
    def n_kaiser(self) -> int:
        return int((self.autovalores > 1).sum())

    def cargas(self, n: int | None = None) -> pd.DataFrame:
        """Correlação entre cada parâmetro e cada componente."""
        n = n or self.n_kaiser
        c = self.autovetores[:, :n] * np.sqrt(self.autovalores[:n])
        return pd.DataFrame(c, index=self.parametros, columns=[f"CP{i + 1}" for i in range(n)])

    def tabela_variancia(self) -> pd.DataFrame:
        v = self.variancia
        return pd.DataFrame(
            {"Autovalor": self.autovalores, "Variância (%)": v, "Acumulada (%)": v.cumsum()},
            index=[f"CP{i + 1}" for i in range(len(v))],
        )

    def projetar(self, z: np.ndarray) -> np.ndarray:
        """Projeta amostras autoescaladas (mesma ordem de parâmetros) nos componentes."""
        return np.atleast_2d(z) @ self.autovetores


def acp(df: pd.DataFrame, parametros: list[str] = PARAMETROS) -> ResultadoACP:
    """ACP pela matriz de correlação (como no Minitab), com sinais alinhados à dissertação."""
    X = df[parametros].to_numpy(dtype=float)
    R = np.corrcoef(X, rowvar=False)
    autovalores, autovetores = np.linalg.eigh(R)
    ordem = np.argsort(autovalores)[::-1]
    autovalores, autovetores = autovalores[ordem], autovetores[:, ordem]

    # Convenção de sinal da Tabela 08 da dissertação
    referencia = ["STS", "PO4", "Fe2", "NH4"]
    for cp in range(autovetores.shape[1]):
        if cp < len(referencia) and referencia[cp] in parametros:
            i = parametros.index(referencia[cp])
        else:
            i = int(np.argmax(np.abs(autovetores[:, cp])))
        if autovetores[i, cp] < 0:
            autovetores[:, cp] *= -1

    return ResultadoACP(autovalores, autovetores, X @ autovetores, R, list(parametros))


# --------------------------------------------------------------------------- agrupamento

def agrupar(df: pd.DataFrame, n_grupos: int = 3) -> tuple[np.ndarray, pd.Series]:
    """Agrupamento hierárquico de Ward (euclidiana) nos 14 parâmetros.

    Retorna a matriz de ligação e a série de grupos nomeada como na dissertação.
    """
    X = df[PARAMETROS].to_numpy(dtype=float)
    Z = linkage(X, method="ward", metric="euclidean")
    rotulos = fcluster(Z, t=n_grupos, criterion="maxclust")
    mapa: dict[int, str] = {}
    for amostra in ["M1-04", "M1-08", "M5-04"]:
        mapa.setdefault(int(rotulos[df.index.get_loc(amostra)]), f"Grupo {len(mapa) + 1}")
    grupos = pd.Series([mapa.get(int(r), f"Grupo {r}") for r in rotulos],
                       index=df.index, name="grupo")
    return Z, grupos


def perfil_grupos(df: pd.DataFrame, grupos: pd.Series) -> pd.DataFrame:
    """Média padronizada de cada parâmetro por grupo (linhas = parâmetros)."""
    return df[PARAMETROS].groupby(grupos).mean().T


# --------------------------------------------------------------------------- classificador

@dataclass
class Classificador:
    """Centroide mais próximo no espaço autoescalado dos 8 parâmetros com unidade real."""

    centroides: pd.DataFrame          # linhas = grupos, colunas = parâmetros (escore z)
    escala: dict[str, dict[str, float]]
    parametros: list[str]

    def padronizar(self, valores: dict[str, float]) -> np.ndarray:
        return np.array([(valores[p] - self.escala[p]["media"]) / self.escala[p]["dp"]
                         for p in self.parametros])

    def classificar(self, valores: dict[str, float]) -> pd.DataFrame:
        """Distância da amostra a cada grupo e grau de semelhança (0–100%).

        A semelhança é proporcional ao inverso do quadrado da distância,
        normalizada para somar 100%.
        """
        z = self.padronizar(valores)
        dist = np.linalg.norm(self.centroides.to_numpy() - z, axis=1)
        peso = 1 / np.maximum(dist, 1e-9) ** 2
        tabela = pd.DataFrame({"distancia": dist, "semelhanca_%": peso / peso.sum() * 100},
                              index=self.centroides.index)
        return tabela.sort_values("distancia")

    def classificar_lote(self, amostras: pd.DataFrame) -> pd.DataFrame:
        """Classifica várias amostras (uma por linha, colunas = parâmetros)."""
        saida = []
        for _, linha in amostras.iterrows():
            r = self.classificar(linha[self.parametros].astype(float).to_dict())
            saida.append({"grupo_previsto": r.index[0],
                          "semelhanca_%": round(float(r["semelhanca_%"].iloc[0]), 1)})
        return pd.concat([amostras.reset_index(drop=True), pd.DataFrame(saida)], axis=1)


def treinar_classificador(df: pd.DataFrame, grupos: pd.Series, escala: dict,
                          parametros: list[str] = PARAMETROS_CLASSIFICADOR) -> Classificador:
    centroides = df[parametros].groupby(grupos).mean()
    return Classificador(centroides, escala, list(parametros))


def validacao_cruzada(df: pd.DataFrame, grupos: pd.Series, escala: dict,
                      parametros: list[str] = PARAMETROS_CLASSIFICADOR) -> pd.DataFrame:
    """Leave-one-out: cada amostra é classificada por um modelo treinado sem ela."""
    linhas = []
    for amostra in df.index:
        treino = df.index != amostra
        clf = treinar_classificador(df[treino], grupos[treino], escala, parametros)
        reais = {p: df.loc[amostra, p] * escala[p]["dp"] + escala[p]["media"] for p in parametros}
        previsto = clf.classificar(reais).index[0]
        linhas.append({"amostra": amostra, "grupo_real": grupos[amostra],
                       "grupo_previsto": previsto, "acerto": previsto == grupos[amostra]})
    return pd.DataFrame(linhas).set_index("amostra")


def checar_referencias(valores: dict[str, float]) -> pd.DataFrame:
    """Compara valores digitados com os limites de referência (CONAMA 357/2005)."""
    linhas = []
    for p, (minimo, maximo) in REFERENCIAS.items():
        if p not in valores:
            continue
        v = valores[p]
        fora = (minimo is not None and v < minimo) or (maximo is not None and v > maximo)
        if minimo is not None and maximo is not None:
            limite = f"{minimo:g} a {maximo:g}"
        elif maximo is not None:
            limite = f"até {maximo:g}"
        else:
            limite = f"acima de {minimo:g}"
        linhas.append({"Parâmetro": NOMES[p], "Valor": v, "Unidade": UNIDADES[p],
                       "Referência": limite, "Situação": "Fora do limite" if fora else "Dentro"})
    return pd.DataFrame(linhas)
