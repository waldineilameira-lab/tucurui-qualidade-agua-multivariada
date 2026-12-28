"""Passo 7 do artigo: ACP e agrupamento por campanha, para comparar com a versão anual (D).

A matriz anual tem só 20 amostras para 14 parâmetros. Aqui cada campanha é uma amostra.
Como várias campanhas não têm todos os parâmetros, há três variantes:

  E   campanhas completas em 12 parâmetros (sem pigmentos e ORP, os mais incompletos)  <- principal
  E14 campanhas completas nos 14 parâmetros (só 32 campanhas, 2005–2010)
  Ei  todas as 131 campanhas, 14 parâmetros, vazios preenchidos pela mediana do ponto
      (mais de 2/3 de alguns parâmetros de M1 seriam preenchidos: só para comparação)
  D12 versão anual D com os mesmos 12 parâmetros de E (separa o efeito do parâmetro do efeito da escala)

Para cada uma: diagnóstico completo do passo 6 (KMO, Bartlett, análise paralela, bootstrap),
grupos de Ward (3) e composição dos grupos por ponto, período (2004–2006 × 2007–2010) e estação.

Saídas: resultados/artigo/campanhas_diagnostico.csv, campanhas_cargas_*.csv, campanhas_grupos_*.csv
"""
import numpy as np
import pandas as pd

from a6_diagnostico_acp import acp, diagnosticar, padronizar, ward
from comum import PARAMETROS, RESULTADOS, campanhas, matriz_anual, versoes

P12 = [p for p in PARAMETROS if p not in ("Pig", "ORP")]

dados, _ = campanhas()
dados = dados[~dados.suspeita].copy()
dados["periodo"] = np.where(dados.ano <= 2006, "2004–2006", "2007–2010")
dados["rotulo"] = dados.ponto + "-" + dados.ano.astype(str).str[2:] + "/" + dados.mes.map("{:02d}".format)
dados = dados.set_index("rotulo")

variantes = {
    "E": (dados.dropna(subset=P12), P12),
    "E14": (dados.dropna(subset=PARAMETROS), PARAMETROS),
    "Ei": (dados.assign(**{p: dados.groupby("ponto")[p].transform(lambda s: s.fillna(s.median()))
                           for p in PARAMETROS}), PARAMETROS),
    "D12": (versoes()["D"], P12),
}

linhas = []
for nome, (tab, params) in variantes.items():
    print(f"\n=== {nome}: {len(tab)} amostras × {len(params)} parâmetros")
    r = diagnosticar(f"campanhas_{nome}", tab, params)
    r["versao"] = nome
    x = tab[params].fillna(tab[params].median()).to_numpy(float)
    val, cargas, _ = acp(padronizar(x))
    r["variancia_2cp"] = round(100 * val[:2].sum() / len(params), 1)
    linhas.append(r)

    # cargas dos 2 primeiros componentes, com sinal tal que STS seja positivo no CP1
    c = pd.DataFrame(cargas[:, :2], index=params, columns=["CP1", "CP2"])
    if c.loc["STS", "CP1"] < 0:
        c["CP1"] *= -1
    if "Fe3" in c.index and c.loc["Fe3", "CP2"] > 0:
        c["CP2"] *= -1
    c.round(2).to_csv(RESULTADOS / f"campanhas_cargas_{nome}.csv")
    print(c.round(2).to_string())

    # grupos
    g = pd.Series(ward(x), index=tab.index, name="grupo")
    if nome != "D12":
        comp = tab.assign(grupo=g.values)
        composicao = pd.concat({
            "ponto": pd.crosstab(comp.grupo, comp.ponto),
            "periodo": pd.crosstab(comp.grupo, comp.periodo),
            "estacao": pd.crosstab(comp.grupo, comp.estacao),
        }, axis=1)
        medias = comp.groupby("grupo")[params].mean().round(2)
        pd.concat([composicao, medias], axis=1).to_csv(RESULTADOS / f"campanhas_grupos_{nome}.csv")
        print(composicao.to_string())
        print(medias[["OD", "Fe3", "PO4", "P", "STS", "Turb"]].to_string())
    else:
        g.to_csv(RESULTADOS / f"campanhas_grupos_{nome}.csv")
        print(g.groupby(g).apply(lambda s: ", ".join(s.index)).to_string())

res = pd.DataFrame(linhas).set_index("versao").T
res.to_csv(RESULTADOS / "campanhas_diagnostico.csv")
chaves = ["n", "p", "n_por_parametro", "KMO", "bartlett_p", "componentes_kaiser", "componentes_paralela",
          "variancia_2cp", "tucker_boot_CP1_mediana", "tucker_boot_CP2_mediana", "tucker_boot_CP3_mediana",
          "jaccard_grupo1", "jaccard_grupo2", "jaccard_grupo3", "silhueta"]
print("\n=== Resumo")
print(res.loc[chaves].to_string())
