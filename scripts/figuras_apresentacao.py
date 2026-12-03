"""
Gera as figuras da apresentação do modo genérico (docs/img/generico/).

Todas saem do mesmo código da aba "Qualquer corpo hídrico" (src/generico.py):
    01_biplot_tucurui.png          dados reais da dissertação (água doce)
    02_dendrograma_tucurui.png     idem
    03_biplot_estuario_simulado.png   exemplo SIMULADO de estuário (salobra/salina)
    04_conama_estuario_simulado.png   % de amostras fora da CONAMA 357, salobra classe 1

Uso:
    python scripts/figuras_apresentacao.py
"""

import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.cluster.hierarchy import dendrogram, set_link_color_palette  # noqa: E402

from src import generico as g  # noqa: E402
from src.modelo import PARAMETROS  # noqa: E402

SAIDA = RAIZ / "docs" / "img" / "generico"
# Paleta categórica em ordem fixa (azul, laranja, verde-água, amarelo)
CORES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
TEXTO, TEXTO2, GRADE = "#191919", "#666666", "#d9d9d9"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "font.size": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": GRADE, "axes.labelcolor": TEXTO2,
    "xtick.color": TEXTO2, "ytick.color": TEXTO2, "text.color": TEXTO,
})


def biplot(r, nomes_grupo, arquivo, titulo, rotular=True, aviso=None):
    esc = r.acp.escores[:, :2]
    cargas = r.cargas(2)
    escala = 0.85 * np.abs(esc).max() / np.abs(cargas.to_numpy()).max()
    fig, ax = plt.subplots(figsize=(10, 6.8))
    grupos = sorted(r.grupos.unique())
    for i, gr in enumerate(grupos):
        sel = (r.grupos == gr).to_numpy()
        ax.scatter(esc[sel, 0], esc[sel, 1], s=80, color=CORES[i], edgecolor="white",
                   linewidth=2, zorder=3, label=f"{gr} · {nomes_grupo.get(gr, '')}")
        if rotular:
            for x, y, t in zip(esc[sel, 0], esc[sel, 1], r.rotulos[sel]):
                ax.annotate(t, (x, y), xytext=(5, 4), textcoords="offset points",
                            fontsize=7.5, color=TEXTO2)
    # rótulos das setas: nome curto (sem unidade) e afastados entre si
    pos = {p: np.array([x, y]) * escala for p, (x, y) in cargas.iterrows()}
    alcance = np.ptp(np.vstack([esc, np.vstack(list(pos.values()))]), axis=0)
    # setas quase paralelas (< 8°) dividem um único rótulo
    blocos = []
    for p, ponta in sorted(pos.items(), key=lambda kv: -np.hypot(*kv[1])):
        ang = np.degrees(np.arctan2(ponta[1], ponta[0]))
        for b in blocos:
            if abs((ang - b["ang"] + 180) % 360 - 180) < 8:
                b["nomes"].append(str(p).split(" (")[0])
                break
        else:
            blocos.append({"ang": ang, "ponta": ponta, "nomes": [str(p).split(" (")[0]]})
    for p, ponta in pos.items():
        ax.annotate("", xy=tuple(ponta), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color="#8a8a8a", lw=1.2))
    colocados = []
    for b in blocos:
        ponta = b["ponta"]
        nomes = b["nomes"]
        rotulo = "\n".join(" · ".join(nomes[i:i + 2]) for i in range(0, len(nomes), 2))
        txt = ponta * 1.12 + np.sign(ponta) * alcance * 0.03 * len(nomes) ** 0.5
        for _ in range(30):
            perto = [q for q in colocados
                     if abs(q[0] - txt[0]) < alcance[0] * 0.12 and abs(q[1] - txt[1]) < alcance[1] * 0.05]
            if not perto:
                break
            txt = txt + np.array([0, alcance[1] * 0.05 * (1 if txt[1] >= perto[0][1] else -1)])
        colocados.append(txt)
        ax.text(*txt, rotulo, fontsize=9, color=TEXTO, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    todos = np.vstack([esc, np.vstack(colocados)])
    margem = alcance * 0.08
    ax.set_xlim(todos[:, 0].min() - margem[0], todos[:, 0].max() + margem[0])
    ax.set_ylim(todos[:, 1].min() - margem[1], todos[:, 1].max() + margem[1])
    ax.axhline(0, color=GRADE, lw=0.8, zorder=0)
    ax.axvline(0, color=GRADE, lw=0.8, zorder=0)
    v = r.acp.variancia
    ax.set_xlabel(f"CP1 · {v[0]:.1f}% da variação")
    ax.set_ylabel(f"CP2 · {v[1]:.1f}% da variação")
    ax.set_title(titulo, loc="left", fontsize=13, fontweight="bold")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=9.5)
    if aviso:
        fig.text(0.99, 0.01, aviso, ha="right", fontsize=9, color="#b00020", fontweight="bold")
    fig.tight_layout()
    fig.savefig(SAIDA / arquivo)
    plt.close(fig)


def dendrograma(r, arquivo, titulo):
    Z, k = r.ligacao, r.n_grupos
    corte = (Z[-k, 2] + Z[-k + 1, 2]) / 2
    # cores dos ramos na ordem em que os grupos aparecem da esquerda para a direita
    ordem = dendrogram(Z, no_plot=True, labels=r.rotulos.tolist())["ivl"]
    grupo_de = dict(zip(r.rotulos, r.grupos))
    sequencia = list(dict.fromkeys(grupo_de[f] for f in ordem))
    grupos = sorted(r.grupos.unique())
    set_link_color_palette([CORES[grupos.index(gr)] for gr in sequencia])
    fig, ax = plt.subplots(figsize=(10, 5.2))
    dendrogram(Z, labels=r.rotulos.tolist(), color_threshold=corte,
               above_threshold_color="#9c9c9c", ax=ax, leaf_rotation=90, leaf_font_size=9)
    set_link_color_palette(None)
    ax.axhline(corte, ls="--", color=TEXTO2, lw=1)
    ax.text(ax.get_xlim()[1], corte, f"  corte em {k} grupos", va="bottom", ha="right",
            fontsize=9, color=TEXTO2)
    ax.set_ylabel("Distância (Ward)")
    ax.set_title(titulo, loc="left", fontsize=13, fontweight="bold")
    ax.spines["bottom"].set_visible(False)
    fig.tight_layout()
    fig.savefig(SAIDA / arquivo)
    plt.close(fig)


def main():
    SAIDA.mkdir(parents=True, exist_ok=True)

    # ---------------- Tucuruí: dados reais, 14 parâmetros, 3 grupos
    t = g.exemplo_tucurui()
    rt = g.analisar(t, PARAMETROS, rotulo=["codigo"], n_grupos=3)
    nomes_t = {"Grupo 1": "M1 2004–07 e M3 2004–06",
               "Grupo 2": "M1 2008–10 e M3 2007–10",
               "Grupo 3": "M5, entrada do reservatório"}
    membros = {gr: sorted(rt.rotulos[rt.grupos == gr]) for gr in nomes_t}
    assert membros["Grupo 3"] == [f"M5-{a:02d}" for a in range(4, 11)], membros
    biplot(rt, nomes_t, "01_biplot_tucurui.png",
           "Tucuruí (água doce) · 21 amostras × 14 parâmetros")
    dendrograma(rt, "02_dendrograma_tucurui.png",
                "Tucuruí · amostras parecidas se juntam primeiro")

    # ---------------- Estuário SIMULADO: água salobra
    e = g.ler_csv(RAIZ / "data" / "exemplos" / "estuario_SIMULADO.csv")
    re_ = g.analisar(e, g.sugerir_parametros(e), rotulo=["ponto", "campanha"])
    pontos = e.loc[re_.grupos.index, "ponto"]
    nomes_e = {gr: ", ".join(sorted(pontos[re_.grupos == gr].unique()))
               for gr in re_.grupos.unique()}
    biplot(re_, nomes_e, "03_biplot_estuario_simulado.png",
           "Estuário (água salobra) · 32 amostras × 10 parâmetros", rotular=False,
           aviso="DADOS SIMULADOS · demonstração do método")

    mapa = {c: (g.sugerir_conama(c), g.sugerir_unidade(c, g.sugerir_conama(c)))
            for c in g.sugerir_parametros(e) if g.sugerir_conama(c)}
    resumo, _ = g.checar_conama(e, mapa, "salobra", 1, coluna_ph="pH")
    resumo = resumo.dropna(subset=["% fora"]).sort_values("% fora")
    fig, ax = plt.subplots(figsize=(10, 5.2))
    barras = ax.barh(resumo["Parâmetro"], resumo["% fora"], color=CORES[1], height=0.6)
    for b, v in zip(barras, resumo["% fora"]):
        ax.text(b.get_width() + 1, b.get_y() + b.get_height() / 2, f"{v:.0f}%",
                va="center", fontsize=10, color=TEXTO)
    ax.set_xlim(0, 100)
    ax.set_xlabel("% das amostras fora do limite")
    ax.set_title("CONAMA 357/2005 · água salobra, classe 1", loc="left", fontsize=13,
                 fontweight="bold")
    ax.xaxis.grid(True, color=GRADE, lw=0.6)
    ax.set_axisbelow(True)
    fig.text(0.99, 0.01, "DADOS SIMULADOS · demonstração do método", ha="right", fontsize=9,
             color="#b00020", fontweight="bold")
    fig.tight_layout()
    fig.savefig(SAIDA / "04_conama_estuario_simulado.png")
    plt.close(fig)

    print("Tucuruí:", {k: len(v) for k, v in membros.items()},
          f"{rt.acp.variancia[:rt.acp.n_kaiser].sum():.1f}% em {rt.acp.n_kaiser} CPs")
    print("Estuário:", nomes_e, f"{re_.acp.variancia[:re_.acp.n_kaiser].sum():.1f}%",
          re_.acp.n_kaiser)
    print(g.descrever_grupos(re_))
    print(g.resumo_componentes(re_).to_string())
    print(resumo[["Parâmetro", "% fora"]].to_string())
    print("figuras em", SAIDA.relative_to(RAIZ))


if __name__ == "__main__":
    main()
