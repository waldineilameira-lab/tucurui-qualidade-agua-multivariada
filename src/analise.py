"""
Análise multivariada da qualidade da água do reservatório da UHE Tucuruí (PA), 2004–2010.

Reproduz em Python a Análise de Componentes Principais (ACP) e a Análise de
Agrupamento Hierárquico (AA) da dissertação de mestrado de Waldinei Lameira Rosa
(PPGCMA/UFPA, 2016), originalmente feitas no Minitab 14.

Uso:
    python src/analise.py

Gera tabelas em docs/resultados/ e gráficos em docs/img/.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage, set_link_color_palette

RAIZ = Path(__file__).resolve().parents[1]
DADOS = RAIZ / "data" / "tucurui_autoescalado.csv"
IMG = RAIZ / "docs" / "img"
RES = RAIZ / "docs" / "resultados"

PARAMETROS = ["T", "OD", "pH", "CE", "Fe2", "Fe3", "NH4", "NO3",
              "PO4", "P", "STS", "Pig", "Turb", "ORP"]

ROTULOS = {
    "T": "Temperatura", "OD": "Oxigênio dissolvido", "pH": "pH",
    "CE": "Condutividade elétrica", "Fe2": "Fe²⁺", "Fe3": "Fe³⁺",
    "NH4": "Amônia (NH₄⁺)", "NO3": "Nitrato (NO₃⁻)", "PO4": "Fosfato (PO₄³⁻)",
    "P": "Fósforo total", "STS": "Sólidos totais em suspensão", "Pig": "Pigmentação",
    "Turb": "Turbidez", "ORP": "Potencial redox",
}

CORES_GRUPO = {"Grupo 1": "#1f77b4", "Grupo 2": "#ff7f0e", "Grupo 3": "#d62728"}
CORES_PONTO = {"M1": "#1f77b4", "M3": "#2ca02c", "M5": "#d62728"}
DESC_PONTO = {"M1": "M1 · barragem", "M3": "M3 · calha central", "M5": "M5 · montante"}


def carregar_dados(caminho: Path = DADOS) -> pd.DataFrame:
    """Lê a matriz autoescalada (21 amostras × 14 parâmetros)."""
    return pd.read_csv(caminho).set_index("codigo")


def acp(X: np.ndarray):
    """ACP pela matriz de correlação, como no Minitab.

    Retorna autovalores, autovetores (colunas = CPs) e escores.
    O sinal de cada CP é ajustado para coincidir com a dissertação
    (Sólidos totais em suspensão com peso positivo na CP1).
    """
    R = np.corrcoef(X, rowvar=False)
    autovalores, autovetores = np.linalg.eigh(R)
    ordem = np.argsort(autovalores)[::-1]
    autovalores, autovetores = autovalores[ordem], autovetores[:, ordem]

    # Convenção de sinal alinhada à Tabela 08 da dissertação
    referencia = {0: "STS", 1: "PO4", 2: "Fe2", 3: "NH4"}
    for cp, par in referencia.items():
        if autovetores[PARAMETROS.index(par), cp] < 0:
            autovetores[:, cp] *= -1
    for cp in range(4, autovetores.shape[1]):
        if autovetores[np.argmax(np.abs(autovetores[:, cp])), cp] < 0:
            autovetores[:, cp] *= -1

    escores = X @ autovetores
    return autovalores, autovetores, escores, R


def main() -> None:
    IMG.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 160,
                         "axes.spines.top": False, "axes.spines.right": False})

    df = carregar_dados()
    X = df[PARAMETROS].to_numpy()
    autovalores, autovetores, escores, R = acp(X)
    n_cp = int((autovalores > 1).sum())  # critério de Kaiser
    nomes_cp = [f"CP{i + 1}" for i in range(len(autovalores))]

    # ---------- Tabelas ----------
    var = autovalores / autovalores.sum() * 100
    tab_var = pd.DataFrame({"autovalor": autovalores.round(3),
                            "variancia_%": var.round(1),
                            "acumulada_%": var.cumsum().round(1)}, index=nomes_cp)
    tab_var.to_csv(RES / "autovalores.csv")

    pesos = pd.DataFrame(autovetores[:, :n_cp], index=PARAMETROS, columns=nomes_cp[:n_cp])
    cargas = pesos * np.sqrt(autovalores[:n_cp])  # correlação variável × CP
    pd.concat({"autovetor": pesos.round(3), "carga": cargas.round(3)}, axis=1) \
        .to_csv(RES / "loadings.csv")

    tab_esc = pd.DataFrame(escores[:, :n_cp], index=df.index, columns=nomes_cp[:n_cp]).round(3)
    pd.DataFrame(R, index=PARAMETROS, columns=PARAMETROS).round(3).to_csv(RES / "correlacoes.csv")

    Z = linkage(X, method="ward", metric="euclidean")
    grupos = fcluster(Z, t=3, criterion="maxclust")
    # Renomeia os grupos na ordem da dissertação
    mapa = {}
    for cod in ["M1-04", "M1-08", "M5-04"]:
        mapa.setdefault(grupos[df.index.get_loc(cod)], f"Grupo {len(mapa) + 1}")
    tab_esc["grupo"] = [mapa[g] for g in grupos]
    tab_esc.to_csv(RES / "escores_e_grupos.csv")

    # ---------- Gráfico 1: scree plot ----------
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(1, 15), autovalores, "o-", color="#1f4e79")
    ax.axhline(1, ls="--", color="grey", lw=1)
    ax.text(14, 1.08, "critério de Kaiser (λ = 1)", ha="right", color="grey", fontsize=9)
    ax.set(xlabel="Componente principal", ylabel="Autovalor", xticks=range(1, 15),
           title=f"Scree plot · {n_cp} CPs explicam {var[:n_cp].sum():.1f}% da variância")
    fig.tight_layout(); fig.savefig(IMG / "01_scree_plot.png"); plt.close(fig)

    # ---------- Gráfico 2: mapa de correlações ----------
    fig, ax = plt.subplots(figsize=(8, 7))
    mascara = np.triu(np.ones_like(R, dtype=bool), k=0)
    im = ax.imshow(np.ma.masked_where(mascara, R), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(14), PARAMETROS, rotation=45, ha="right")
    ax.set_yticks(range(14), PARAMETROS)
    for i in range(14):
        for j in range(i + 1):
            if i != j:
                ax.text(j, i, f"{R[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if abs(R[i, j]) > 0.6 else "black")
    fig.colorbar(im, ax=ax, shrink=0.75, label="Correlação de Pearson")
    ax.set_title("Correlação entre os 14 parâmetros")
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout(); fig.savefig(IMG / "02_correlacoes.png"); plt.close(fig)

    # ---------- Gráfico 3: biplot (escores + cargas) ----------
    fig, ax = plt.subplots(figsize=(9, 7))
    for ponto, cor in CORES_PONTO.items():
        sel = (df["ponto"] == ponto).to_numpy()
        ax.scatter(escores[sel, 0], escores[sel, 1], s=70, color=cor,
                   label=DESC_PONTO[ponto], edgecolor="white", zorder=3)
        for idx in np.where(sel)[0]:
            ax.annotate(str(df["ano"].iloc[idx]), (escores[idx, 0], escores[idx, 1]),
                        xytext=(4, 4), textcoords="offset points", fontsize=8, color=cor)
    escala = 3.2
    for k, par in enumerate(PARAMETROS):
        x, y = cargas.iloc[k, 0] * escala, cargas.iloc[k, 1] * escala
        ax.arrow(0, 0, x, y, color="#555", alpha=0.6, head_width=0.08, length_includes_head=True)
        ajuste = {"pH": (0, 0.18), "Fe2": (0.1, -0.18)}.get(par, (0, 0))
        ax.text(x * 1.1 + ajuste[0], y * 1.1 + ajuste[1], par, fontsize=8.5,
                color="#333", ha="center", va="center")
    ax.axhline(0, color="lightgrey", lw=0.8); ax.axvline(0, color="lightgrey", lw=0.8)
    ax.set(xlabel=f"CP1 ({var[0]:.1f}%)", ylabel=f"CP2 ({var[1]:.1f}%)",
           title="Biplot da ACP · amostras por ponto e ano, setas = parâmetros")
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout(); fig.savefig(IMG / "03_biplot.png"); plt.close(fig)

    # ---------- Gráfico 4: dendrograma ----------
    dmax = Z[:, 2].max()
    fig, ax = plt.subplots(figsize=(10, 5))
    corte = (Z[-3, 2] + Z[-2, 2]) / 2
    # cores na ordem em que os grupos aparecem (M5, 2004–07, 2008–10)
    set_link_color_palette([CORES_GRUPO["Grupo 3"], CORES_GRUPO["Grupo 1"], CORES_GRUPO["Grupo 2"]])
    dendrogram(Z, labels=df.index.tolist(), color_threshold=corte,
               above_threshold_color="grey", ax=ax, leaf_rotation=90)
    ax.axhline(corte, ls="--", color="grey", lw=1)
    ax.set(ylabel="Distância (Ward, euclidiana)",
           title="Agrupamento hierárquico das amostras · 3 grupos")
    sec = ax.secondary_yaxis("right", functions=(lambda d: 100 * (1 - d / dmax),
                                                  lambda s: dmax * (1 - s / 100)))
    sec.set_ylabel("Similaridade (%)")
    fig.tight_layout(); fig.savefig(IMG / "04_dendrograma.png"); plt.close(fig)

    # ---------- Gráfico 5: perfil dos grupos ----------
    perfil = df[PARAMETROS].groupby(tab_esc["grupo"]).mean().T
    fig, ax = plt.subplots(figsize=(10, 5))
    largura = 0.27
    for i, g in enumerate(perfil.columns):
        ax.bar(np.arange(14) + (i - 1) * largura, perfil[g], largura, label=g, color=CORES_GRUPO[g])
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(range(14), PARAMETROS, rotation=45, ha="right")
    ax.set(ylabel="Média padronizada (escore z)",
           title="Perfil dos grupos · acima de 0 = concentração maior que a média geral")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(IMG / "05_perfil_grupos.png"); plt.close(fig)

    # ---------- Resumo no terminal ----------
    print(tab_var.head(6).to_string())
    print(f"\nCritério de Kaiser: {n_cp} componentes, {var[:n_cp].sum():.1f}% da variância\n")
    for g, sub in tab_esc.groupby("grupo"):
        print(g, "->", ", ".join(sub.index))
    print(f"\nTabelas em {RES.relative_to(RAIZ)} · gráficos em {IMG.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
