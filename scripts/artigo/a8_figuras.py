"""Passo 8 do artigo: figuras 2 a 5 em PNG (300 dpi), a partir dos resultados dos passos anteriores.

  Fig. 2  arquitetura do sistema (quatro módulos e três passos de uso)
  Fig. 3  biplot da ACP (CP1 × CP2), versão D, com os três grupos de Ward
  Fig. 4  dendrograma de Ward, versão D
  Fig. 5  % de campanhas fora do limite da classe 2 por ponto e ano, e na cheia × estiagem

A Fig. 1 (mapa) vem de Deus et al. (2013b) e a Fig. 6 é uma captura de tela do aplicativo.
Saídas em figuras/artigo/
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage  # noqa: E402

from a6_diagnostico_acp import acp, padronizar, preparar  # noqa: E402
from comum import PARAMETROS, RAIZ, RESULTADOS, versoes  # noqa: E402

SAIDA = RAIZ / "figuras" / "artigo"
SAIDA.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight"})

# cores: uma por grupo (paleta segura para daltônicos, Okabe-Ito)
COR_GRUPO = {"Grupo 1 · M1 e M3, 2004–2006": "#0072B2",
             "Grupo 2 · M1 e M3, 2007–2010": "#D55E00",
             "Grupo 3 · M5 (entrada)": "#009E73"}
COR_PONTO = {"M1": "#0072B2", "M3": "#D55E00", "M5": "#009E73"}
CINZA = "#6b6b6b"
NOMES = {"T": "T", "OD": "OD", "pH": "pH", "CE": "CE", "Fe2": "Fe²⁺", "Fe3": "Fe³⁺", "NH4": "NH₄⁺",
         "NO3": "NO₃⁻", "PO4": "PO₄³⁻", "P": "PT", "STS": "STS", "Pig": "Pig", "Turb": "Turb", "ORP": "ORP"}


def grupos_nomeados(codigos, g):
    nomes = {}
    for k in np.unique(g):
        membros = [c for c, gi in zip(codigos, g) if gi == k]
        if all(m.startswith("M5") for m in membros):
            nomes[k] = "Grupo 3 · M5 (entrada)"
        elif "M1-04" in membros:
            nomes[k] = "Grupo 1 · M1 e M3, 2004–2006"
        else:
            nomes[k] = "Grupo 2 · M1 e M3, 2007–2010"
    return [nomes[k] for k in g]


# ---------------------------------------------------------------- dados da versão D
D = versoes()["D"]
x = preparar(D).to_numpy(float)
z = padronizar(x)
val, cargas, _ = acp(z)
vet = cargas / np.sqrt(val)
# sinais como na Tabela 2: STS positivo no CP1, Fe3 negativo no CP2
for j, (par, sinal) in enumerate([("STS", 1), ("Fe3", -1)]):
    if np.sign(cargas[PARAMETROS.index(par), j]) != sinal:
        cargas[:, j] *= -1
        vet[:, j] *= -1
escores = z @ vet[:, :2]
var = 100 * val / val.sum()
ligacao = linkage(z, method="ward", metric="euclidean")
g = fcluster(ligacao, 3, "maxclust")
codigos = list(D.index)
grupo = grupos_nomeados(codigos, g)

# ---------------------------------------------------------------- Fig. 3 biplot
fig, ax = plt.subplots(figsize=(7, 5.6))
esc = np.abs(escores).max() / np.abs(cargas[:, :2]).max() * 0.85
for nome, cor in COR_GRUPO.items():
    idx = [i for i, gi in enumerate(grupo) if gi == nome]
    ax.scatter(escores[idx, 0], escores[idx, 1], s=42, color=cor, label=nome, zorder=3,
               edgecolor="white", linewidth=0.6)
    for i in idx:
        ax.annotate(codigos[i], (escores[i, 0], escores[i, 1]), xytext=(4, 3), textcoords="offset points",
                    fontsize=7, color=cor)
for k, par in enumerate(PARAMETROS):
    cx, cy = cargas[k, 0] * esc, cargas[k, 1] * esc
    forte = max(abs(cargas[k, 0]), abs(cargas[k, 1])) >= 0.6
    ax.add_patch(FancyArrowPatch((0, 0), (cx, cy), arrowstyle="-|>", mutation_scale=8,
                                 color="#333333" if forte else "#b0b0b0", lw=1.0 if forte else 0.7, zorder=2))
    dx, dy = {"Fe2": (0, -0.22), "pH": (0, 0.2), "NH4": (-0.35, 0.1)}.get(par, (0, 0))
    ax.text(cx * 1.08 + dx, cy * 1.08 + dy, NOMES[par], fontsize=8, ha="center", va="center",
            color="#222222" if forte else "#999999", fontweight="bold" if forte else "normal")
ax.axhline(0, color="#cccccc", lw=0.6, zorder=1)
ax.axvline(0, color="#cccccc", lw=0.6, zorder=1)
ax.set_xlabel(f"CP1 ({var[0]:.1f}%) · carga particulada")
ax.set_ylabel(f"CP2 ({var[1]:.1f}%) · redox")
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=8)
fig.savefig(SAIDA / "fig3_biplot.png")
plt.close(fig)

# ---------------------------------------------------------------- Fig. 4 dendrograma
fig, ax = plt.subplots(figsize=(7, 4))
corte = (ligacao[-3, 2] + ligacao[-2, 2]) / 2
cor_por_folha = {codigos[i]: COR_GRUPO[grupo[i]] for i in range(len(codigos))}
n = len(codigos)
folhas_do_no = {i: [codigos[i]] for i in range(n)}
for k, (a, b, *_rest) in enumerate(ligacao):
    folhas_do_no[n + k] = folhas_do_no[int(a)] + folhas_do_no[int(b)]


def cor_ramo(no):
    cores = {cor_por_folha[f] for f in folhas_do_no[no]}
    return cores.pop() if len(cores) == 1 else "#888888"


dendrogram(ligacao, labels=codigos, ax=ax, link_color_func=cor_ramo, leaf_rotation=90, leaf_font_size=8)
for lbl in ax.get_xmajorticklabels():
    lbl.set_color(cor_por_folha[lbl.get_text()])
ax.axhline(corte, color=CINZA, ls="--", lw=0.8)
ax.text(len(codigos) * 10 - 5, corte, " corte em 3 grupos", va="bottom", ha="right", fontsize=8, color=CINZA)
ax.set_ylabel("Distância (Ward, euclidiana sobre dados autoescalonados)")
ax.spines["bottom"].set_visible(False)
fig.savefig(SAIDA / "fig4_dendrograma.png")
plt.close(fig)

# ---------------------------------------------------------------- Fig. 5 indicadores
ano = pd.read_csv(RESULTADOS / "indicadores_principal_ano.csv", index_col=0)
estacao = pd.read_csv(RESULTADOS / "indicadores_principal_estacao.csv", index_col=0)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 3.2), gridspec_kw={"width_ratios": [1.7, 1]})
a1.axvspan(2006.5, 2010.5, color="#f2f2f2", zorder=0)
a1.text(2008.5, 97, "2007–2010", ha="center", va="top", fontsize=8, color=CINZA)
a1.text(2005, 97, "2004–2006", ha="center", va="top", fontsize=8, color=CINZA)
for p in ["M1", "M3", "M5"]:
    a1.plot(ano.index, ano[p], marker="o", ms=4, lw=1.4, color=COR_PONTO[p], label=p)
a1.axhline(30, color=CINZA, ls=":", lw=0.8)
a1.text(2010.6, 30, "30%", ha="left", va="center", fontsize=7, color=CINZA, clip_on=False)
a1.axhline(10, color=CINZA, ls=":", lw=0.8)
a1.text(2010.6, 10, "10%", ha="left", va="center", fontsize=7, color=CINZA, clip_on=False)
a1.set_xlim(2003.6, 2010.5)
a1.set_ylim(0, 100)
a1.set_ylabel("% de campanhas fora do limite")
a1.set_title("(a) Por ano", loc="left", fontsize=9)
a1.legend(frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0, 0.9), fontsize=8)
largura = 0.36
pos = np.arange(3)
for k, (est, alfa) in enumerate([("cheia", 1.0), ("estiagem", 0.45)]):
    vals = [estacao.loc[est, p] for p in ["M1", "M3", "M5"]]
    barras = a2.bar(pos + (k - 0.5) * largura, vals, largura, color=[COR_PONTO[p] for p in ["M1", "M3", "M5"]],
                    alpha=alfa, label="Cheia (dez–abr)" if k == 0 else "Estiagem (mai–nov)")
    for b, v in zip(barras, vals):
        a2.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}", ha="center", fontsize=7)
a2.set_xticks(pos, ["M1", "M3", "M5"])
a2.set_ylim(0, 100)
a2.set_title("(b) Cheia × estiagem", loc="left", fontsize=9)
a2.text(0.02, 0.97, "barras cheias = cheia\nbarras claras = estiagem", transform=a2.transAxes, va="top",
        fontsize=7, color=CINZA)
fig.tight_layout()
fig.savefig(SAIDA / "fig5_indicadores.png")
plt.close(fig)

# ---------------------------------------------------------------- Fig. 2 arquitetura
fig, ax = plt.subplots(figsize=(7.4, 4.4))
ax.set_xlim(0, 100)
ax.set_ylim(0, 62)
ax.axis("off")


def caixa(x0, y0, w, h, titulo, texto, destaque=False):
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                fc="#e8f1f8" if destaque else "white", ec="#0072B2" if destaque else "#888888",
                                lw=1.4 if destaque else 0.9))
    ax.text(x0 + 1.5, y0 + h - 2.2, titulo, fontsize=8.5, fontweight="bold", va="top")
    ax.text(x0 + 1.5, y0 + h - 5.4, texto, fontsize=7.2, va="top", color="#333333")


def seta(x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=10, color="#666666", lw=1))


caixa(0.5, 30, 22, 22, "Entrada", "Planilha CSV de\nqualquer rede de\nmonitoramento\n(físico-químicos,\nnutrientes, metais)")
ax.text(50, 59.5, "Motor de análise", ha="center", fontsize=9, fontweight="bold")
modulos = [("1 · Verificação dos dados", "cópias, interpolações, marcadores,\nlacunas e valores extremos", True),
           ("2 · Padronização", "escore z por parâmetro", False),
           ("3 · ACP e Ward + diagnóstico", "KMO, análise paralela, bootstrap", True),
           ("4 · Indicadores", "CONAMA 357 por ambiente; semáforo", True)]
for i, (t, s, d) in enumerate(modulos):
    caixa(28, 45 - i * 12.5, 44, 11, t, s, d)
    if i:
        pass
caixa(77, 30, 22, 22, "Saídas", "Painel do gestor:\n% fora do limite,\nsituação por ponto,\ntendência, estação\n+ gráficos técnicos\ne tabelas CSV")
seta(23.2, 41, 27.2, 48)
seta(72.8, 12, 76.6, 36)
for i, (t, s) in enumerate([("Passo 1", "Carregar a planilha"), ("Passo 2", "Conferir as colunas"),
                            ("Passo 3", "Ler o painel do gestor")]):
    ax.text(17 + i * 33, 2.5, f"{t} · {s}", fontsize=7.5, ha="center", color="#333333",
            bbox=dict(boxstyle="round,pad=0.4", fc="#f5f5f5", ec="#bbbbbb", lw=0.6))
ax.text(1, -1.5, "Em azul, módulos novos em relação a Rosa (2016).", fontsize=7, color=CINZA)
fig.savefig(SAIDA / "fig2_arquitetura.png")
plt.close(fig)

print("Figuras gravadas em", SAIDA.relative_to(RAIZ))
for f in sorted(SAIDA.glob("*.png")):
    print(" ", f.name)
