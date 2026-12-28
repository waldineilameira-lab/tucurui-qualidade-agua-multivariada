"""Passo 5 do artigo: indicadores de gestão por campanha (CONAMA 357/2005, água doce, classe 2).

A Resolução CONAMA 520/2026 alterou a 357 só na parte de lançamento de efluentes; as
classes e os padrões de qualidade da água continuam os mesmos.

Cada campanha (exceto as copiadas ou interpoladas) é comparada com os limites dos
parâmetros que têm padrão na resolução:
  OD                     ≥ 5 mg/L
  pH                     6 a 9
  Turbidez               ≤ 100 NTU
  Fósforo total          por tipo de ambiente (art. 15 da 357):
                           M1 e M3, corpo do reservatório (lêntico; tempo de residência ~50 dias): ≤ 30 µg/L
                           M5, entrada do rio Tocantins (tributário direto de ambiente lêntico): ≤ 50 µg/L
                         Cenários de comparação: 30 µg/L e 50 µg/L em todos os pontos.
  Nitrogênio amoniacal   3,7 / 2,0 / 1,0 / 0,5 mg/L N conforme o pH da campanha
  Nitrato                ≤ 10 mg/L N
Suposição: NH4 e NO3 estão em µg/L do íon (NH4+, NO3-) e são convertidos para N.
Sem padrão comparável: temperatura, condutividade, Fe2+/Fe3+ (a resolução limita o ferro
dissolvido), fosfato, sólidos em suspensão, pigmentos totais e ORP.

Todos os indicadores usam a mesma régua: % de campanhas fora do limite (maior = pior).
Semáforo por ponto: até 10% Adequado, até 30% Atenção, acima de 30% Crítico (critério de
triagem do sistema, não da CONAMA).

Uso:  python a5_indicadores.py              roda o cenário principal e os dois de comparação
Saídas: resultados/artigo/indicadores_principal_*.csv (M1/M3 30, M5 50 µg/L),
        indicadores_P30_*.csv e indicadores_P50_*.csv
"""
import numpy as np
import pandas as pd

from comum import RESULTADOS, campanhas
from src.generico import AMONIA_DOCE, SEMAFORO, status_semaforo

N_NH4 = 14.007 / 18.038     # µg NH4+ -> µg N
N_NO3 = 14.007 / 62.004     # µg NO3- -> µg N


def limite_amonia(ph: float) -> float:
    """Limite de nitrogênio amoniacal (mg/L N) para a classe 2, conforme o pH."""
    for ph_max, lim in AMONIA_DOCE[2]:
        if pd.isna(ph) or ph <= ph_max:
            return lim
    return AMONIA_DOCE[2][-1][1]


# Limite de fósforo total (µg/L) por ponto no cenário principal
LIMITE_P_PONTO = {"M1": 30, "M3": 30, "M5": 50}


def violacoes(df: pd.DataFrame, limite_p) -> pd.DataFrame:
    """Matriz campanha × parâmetro: True fora do limite, False dentro, NaN sem medição."""
    v = pd.DataFrame(index=df.index)

    def marca(nome, valor, fora):
        v[nome] = np.where(valor.isna(), np.nan, fora.astype(float))

    marca("OD", df.OD, df.OD < 5)
    marca("pH", df.pH, (df.pH < 6) | (df.pH > 9))
    marca("Turbidez", df.Turb, df.Turb > 100)
    lim = df.ponto.map(limite_p) if isinstance(limite_p, dict) else limite_p
    marca("Fósforo total", df.P, df.P > lim)
    n_amon = df.NH4 * N_NH4 / 1000
    marca("N amoniacal", df.NH4, n_amon > df.pH.map(limite_amonia))
    marca("Nitrato", df.NO3, df.NO3 * N_NO3 / 1000 > 10)
    return v


def pct(s: pd.Series) -> float:
    s = s.dropna()
    return round(100 * s.mean(), 1) if len(s) else np.nan


def indicadores(df: pd.DataFrame, limite_p, sufixo: str) -> None:
    v = violacoes(df, limite_p)
    # campanha fora = pelo menos um parâmetro fora (entre os medidos)
    df = df.assign(fora=v.max(axis=1, skipna=True))

    por_parametro = pd.DataFrame({
        "campanhas_medidas": v.notna().sum(),
        "pct_fora": v.apply(pct),
        **{f"pct_fora_{p}": v[df.ponto == p].apply(pct) for p in ["M1", "M3", "M5"]},
    })
    por_ponto = df.groupby("ponto").agg(campanhas=("fora", "size"), pct_fora=("fora", pct))
    por_ponto["situacao"] = por_ponto.pct_fora.map(lambda x: status_semaforo(x)[0])
    por_ano = df.pivot_table(index="ano", columns="ponto", values="fora", aggfunc=pct)
    por_estacao = df.pivot_table(index="estacao", columns="ponto", values="fora", aggfunc=pct)
    # tendência: primeira metade × segunda metade do período, por ponto
    df["periodo"] = np.where(df.ano <= 2006, "2004–2006", "2007–2010")
    tendencia = df.pivot_table(index="ponto", columns="periodo", values="fora", aggfunc=pct)

    saidas = {"parametro": por_parametro, "ponto": por_ponto, "ano": por_ano,
              "estacao": por_estacao, "tendencia": tendencia}
    for nome, tab in saidas.items():
        tab.to_csv(RESULTADOS / f"indicadores_{sufixo}_{nome}.csv")

    rotulo = (", ".join(f"{p} {v:g}" for p, v in limite_p.items()) if isinstance(limite_p, dict)
              else f"{limite_p:g} em todos os pontos")
    print(f"\n================ Fósforo total (µg/L): {rotulo} ================")
    print(f"Campanhas avaliadas: {len(df)}; fora do limite em pelo menos um parâmetro: "
          f"{pct(df.fora)}%")
    for nome, tab in saidas.items():
        print(f"\n-- por {nome}")
        print(tab.to_string())


dados, _ = campanhas()
dados = dados[~dados.suspeita].copy()
print("Semáforo:", "; ".join(f"{nome} até {lim:g}%" if lim < 100 else f"{nome} acima de 30%"
                             for lim, nome, _ in SEMAFORO))
indicadores(dados, LIMITE_P_PONTO, "principal")
indicadores(dados, 30, "P30")
indicadores(dados, 50, "P50")
