"""Passo 3 do artigo: os grupos da dissertação resistem às falhas dos dados?

Roda ACP + Ward (3 grupos) em quatro versões da matriz anual (21 ou 20 linhas × 14 parâmetros):
  A  matriz publicada na dissertação
  B  recalculada a partir das campanhas
  C  sem as campanhas copiadas ou interpoladas (verificação do passo 2)
  D  como C, sem M1-2007 (só restam 4 meses medidos nesse ano)
e compara cada partição com a da dissertação pelo índice de Rand ajustado (ARI).

Saídas: resultados/artigo/sensibilidade.csv, sensibilidade_grupos.csv e matriz_versao_D.csv
"""
import numpy as np
import pandas as pd

from comum import PARAMETROS, RESULTADOS, rand_ajustado, versoes
from src import generico as g

linhas, grupos = [], {}
for nome, matriz in versoes().items():
    r = g.analisar(matriz.reset_index(), PARAMETROS, rotulo=["codigo"], n_grupos=3,
                   faltantes="mediana")
    grupo = pd.Series(r.grupos.values, index=r.rotulos.values)
    grupos[nome] = grupo
    ref = grupos["A"]
    comum = grupo.index.intersection(ref.index)
    autov = r.acp.autovalores
    linhas.append({"versao": nome, "amostras": len(matriz),
                   "vazios_preenchidos": int(matriz.isna().sum().sum()),
                   **{f"autovalor_{k + 1}": round(float(autov[k]), 3) for k in range(4)},
                   "componentes_kaiser": int((autov > 1).sum()),
                   "variancia_4cp": round(float(r.acp.variancia[:4].sum()), 1),
                   "ari_vs_A": round(rand_ajustado(ref[comum], grupo[comum]), 3)})

tab = pd.DataFrame(linhas)
tab.to_csv(RESULTADOS / "sensibilidade.csv", index=False)
pd.DataFrame(grupos).to_csv(RESULTADOS / "sensibilidade_grupos.csv")
versoes()["D"].to_csv(RESULTADOS / "matriz_versao_D.csv")

print(tab.to_string(index=False))
print("\nGrupos na versão D:")
gd = grupos["D"]
for k in sorted(gd.unique()):
    print(f"  {k}: {', '.join(sorted(gd[gd == k].index))}")
