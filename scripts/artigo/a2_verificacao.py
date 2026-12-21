"""Passo 2 do artigo: verificação da qualidade dos dados de Tucuruí (M1, M3 e M5).

Saídas em resultados/artigo/:
  verificacao_achados.csv     um problema por linha
  verificacao_resumo.csv      quantidade por tipo de problema
  verificacao_lacunas.csv     % de campanhas sem valor, por ponto e parâmetro
  verificacao_marcadores.csv  textos encontrados no lugar de números
"""
from comum import RESULTADOS, campanhas

df, rel = campanhas()

rel.achados.to_csv(RESULTADOS / "verificacao_achados.csv", index=False)
rel.resumo().to_csv(RESULTADOS / "verificacao_resumo.csv", index=False)
rel.lacunas.to_csv(RESULTADOS / "verificacao_lacunas.csv")
rel.marcadores.to_csv(RESULTADOS / "verificacao_marcadores.csv")

print("Achados por tipo:")
print(rel.resumo().to_string(index=False))
for aviso in rel.avisos:
    print("•", aviso)
print("\nCampanhas candidatas a sair da análise:")
sel = rel.achados[rel.achados.tipo.isin(["campanha copiada", "campanha interpolada",
                                          "campanha repetida"])]
print(sel[["campanha", "tipo", "detalhe"]].to_string(index=False))
print(f"\nTotal: {df.suspeita.sum()} de {len(df)} campanhas")
