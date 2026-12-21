"""Passo 4 do artigo: correlações entre os 14 parâmetros, com valores de p corretos.

Para cada um dos 91 pares calcula Pearson e Spearman (este não supõe normalidade,
o que importa porque os parâmetros têm distribuição assimétrica). Os valores de p são
corrigidos para comparações múltiplas por dois métodos:
  Holm                  controla a chance de qualquer falso positivo (mais rigoroso)
  Benjamini-Hochberg    controla a proporção de falsos positivos entre os achados
Células vazias: cada par usa só as linhas com os dois valores.

Roda na versão D (análise principal) e na versão A (para comparar com o manuscrito antigo).
Saídas: resultados/artigo/correlacoes_D.csv e correlacoes_A.csv
"""
import itertools

import numpy as np
import pandas as pd
from scipy import stats

from comum import PARAMETROS, RESULTADOS, versoes


def holm(p: np.ndarray) -> np.ndarray:
    ordem = np.argsort(p)
    m = len(p)
    ajust = np.empty(m)
    acumulado = 0.0
    for posicao, i in enumerate(ordem):
        acumulado = max(acumulado, (m - posicao) * p[i])
        ajust[i] = min(acumulado, 1.0)
    return ajust


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    ordem = np.argsort(p)[::-1]
    m = len(p)
    ajust = np.empty(m)
    menor = 1.0
    for posicao, i in enumerate(ordem):
        menor = min(menor, p[i] * m / (m - posicao))
        ajust[i] = menor
    return ajust


def correlacoes(matriz: pd.DataFrame) -> pd.DataFrame:
    linhas = []
    for a, b in itertools.combinations(PARAMETROS, 2):
        par = matriz[[a, b]].dropna()
        r, p = stats.pearsonr(par[a], par[b])
        rho, p_s = stats.spearmanr(par[a], par[b])
        linhas.append({"par": f"{a} × {b}", "n": len(par), "r_pearson": r, "p_pearson": p,
                       "rho_spearman": rho, "p_spearman": p_s})
    tab = pd.DataFrame(linhas)
    tab["p_holm"] = holm(tab.p_pearson.to_numpy())
    tab["p_bh"] = benjamini_hochberg(tab.p_pearson.to_numpy())
    tab["p_spearman_holm"] = holm(tab.p_spearman.to_numpy())
    return tab.sort_values("p_pearson").reset_index(drop=True)


# pares discutidos no manuscrito recusado, com o r e o p que ele informava
MANUSCRITO = {"T × OD": (-0.678, 0.0007), "T × STS": (-0.674, 0.0008), "T × Turb": (-0.673, 0.0008),
              "OD × Turb": (0.712, 0.0002), "Fe3 × PO4": (-0.656, 0.0002), "P × STS": (0.722, 0.0002),
              "NO3 × P": (-0.658, 0.0002), "NO3 × STS": (-0.669, 0.0009),
              "NO3 × Turb": (-0.639, 0.0002), "STS × Turb": (0.603, 0.0002)}

v = versoes()
for nome in ["D", "A"]:
    tab = correlacoes(v[nome])
    tab.round(5).to_csv(RESULTADOS / f"correlacoes_{nome}.csv", index=False)
    sig = tab[tab.p_holm < 0.05]
    print(f"\n== Versão {nome}: {len(sig)} de {len(tab)} pares significativos após Holm "
          f"({(tab.p_bh < 0.05).sum()} pelo Benjamini-Hochberg; "
          f"{(tab.p_pearson < 0.05).sum()} sem correção)")
    print(sig[["par", "n", "r_pearson", "p_pearson", "p_holm", "rho_spearman"]]
          .round(4).to_string(index=False))

print("\n== Pares do manuscrito recusado (versão A)")
tab = correlacoes(v["A"]).set_index("par")
for par, (r_ms, p_ms) in MANUSCRITO.items():
    lin = tab.loc[par]
    print(f"  {par:12s} manuscrito r={r_ms:+.3f} p={p_ms:.4f} | recalculado r={lin.r_pearson:+.3f} "
          f"p={lin.p_pearson:.4f} | Holm p={lin.p_holm:.3f}")
