"""
Gera um conjunto de dados SIMULADO de um estuário, só para demonstrar o modo genérico
com água salobra/salina. Não representa nenhum corpo d'água real.

Desenho do cenário (gradiente rio → mar, com uma fonte de carga orgânica):
    E1 · Rio       água doce, turva, mais ferro
    E2 · Canal     recebe esgoto: menos oxigênio, mais nutrientes e coliformes
    E3 · Estuário  mistura
    E4 · Costa     salina, mais clara e oxigenada
Oito campanhas: quatro na cheia e quatro na estiagem (a cheia dilui a salinidade).

Uso:
    python scripts/gerar_exemplo_simulado.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
SAIDA = RAIZ / "data" / "exemplos" / "estuario_SIMULADO.csv"

rng = np.random.default_rng(2026)

# média de cada parâmetro por ponto (estiagem); a cheia altera alguns
BASE = {
    #            Sal    OD    pH    Turb  Ptot   NO3   NAmon  Fe    Cu(µg/L) Colif
    "E1 Rio":     (0.2, 6.8, 6.6,  70, 0.060, 0.30, 0.10, 0.60, 2.0,   400),
    "E2 Canal":   (6.0, 3.9, 6.9,  45, 0.210, 0.55, 0.95, 0.35, 4.5,  9000),
    "E3 Estuário": (14.0, 5.6, 7.4, 30, 0.095, 0.35, 0.30, 0.22, 3.0,  1200),
    "E4 Costa":   (31.0, 6.9, 8.0,  8, 0.040, 0.12, 0.08, 0.05, 1.5,   150),
}
COLUNAS = ["Salinidade", "OD (mg/L)", "pH", "Turbidez (UNT)", "P total (mg/L)",
           "Nitrato (mg/L)", "N amoniacal (mg/L)", "Ferro dissolvido (mg/L)",
           "Cobre dissolvido (µg/L)", "Coliformes (NMP/100 mL)"]
CAMPANHAS = [("2025-02", "cheia"), ("2025-03", "cheia"), ("2025-04", "cheia"),
             ("2025-05", "cheia"), ("2025-08", "estiagem"), ("2025-09", "estiagem"),
             ("2025-10", "estiagem"), ("2025-11", "estiagem")]

linhas = []
for ponto, medias in BASE.items():
    for campanha, periodo in CAMPANHAS:
        v = np.array(medias, dtype=float)
        if periodo == "cheia":
            v[0] *= 0.55          # salinidade cai com a vazão do rio
            v[3] *= 1.6           # mais sedimento
            v[7] *= 1.3           # mais ferro
        ruido = rng.normal(1.0, 0.10, size=len(v))
        v = v * ruido
        v[2] = medias[2] + rng.normal(0, 0.12) - (0.15 if periodo == "cheia" else 0)  # pH aditivo
        linhas.append([ponto, campanha, periodo] + list(v))

df = pd.DataFrame(linhas, columns=["ponto", "campanha", "periodo"] + COLUNAS)
casas = {"Salinidade": 1, "OD (mg/L)": 2, "pH": 2, "Turbidez (UNT)": 1, "P total (mg/L)": 3,
         "Nitrato (mg/L)": 3, "N amoniacal (mg/L)": 3, "Ferro dissolvido (mg/L)": 3,
         "Cobre dissolvido (µg/L)": 2, "Coliformes (NMP/100 mL)": 0}
df = df.round(casas)
SAIDA.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(SAIDA, index=False)
print(f"{len(df)} amostras simuladas em {SAIDA.relative_to(RAIZ)}")
