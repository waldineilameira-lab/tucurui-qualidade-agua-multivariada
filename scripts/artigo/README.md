# Análises do artigo

Scripts que geram os números do artigo sobre o reservatório de Tucuruí a partir das
campanhas de superfície de 2004 a 2010 (pontos M1, M3 e M5). Cada passo grava os
resultados em `resultados/artigo/`.

| Passo | Script | O que faz |
| --- | --- | --- |
| 1 | `a1_campanhas.py` | Lê a planilha organizada em 2015 e monta uma linha por campanha, mantendo o texto original das células |
| 2 | `a2_verificacao.py` | Verifica a qualidade dos dados com `src/qualidade_dados.py`: marcadores de texto, campanhas copiadas, interpoladas ou repetidas, lacunas e valores extremos |
| 3 | `a3_sensibilidade.py` | ACP e agrupamento de Ward em quatro versões dos dados (A a D) e concordância com a dissertação (índice de Rand ajustado) |
| 4 | `a4_correlacoes.py` | Correlações de Pearson e Spearman entre os 14 parâmetros, com correção de Holm e de Benjamini-Hochberg para as 91 comparações |
| 5 | `a5_indicadores.py` | % de campanhas fora do limite da CONAMA 357/2005 (classe 2), por parâmetro, ponto, ano, estação e período, com limite de fósforo por ponto (cenário principal) e os cenários de 30 e 50 µg/L em todos os pontos |
| 6 | `a6_diagnostico_acp.py` | Diagnóstico da ACP e dos grupos: KMO, Bartlett, análise paralela, efeito do log, bootstrap das cargas (congruência de Tucker) e dos grupos (Jaccard), silhueta |
| 7 | `a7_acp_campanhas.py` | ACP e grupos por campanha (60 campanhas completas em 12 parâmetros), com variantes de 14 parâmetros e com preenchimento, comparadas à versão anual |
| 8 | `a8_figuras.py` | Figuras 2 a 5 do artigo em PNG (300 dpi), em `figuras/artigo/` |

## Como rodar

No Windows (PowerShell), a partir da pasta do repositório:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
cd scripts\artigo
python a2_verificacao.py
python a3_sensibilidade.py
python a4_correlacoes.py
python a5_indicadores.py
python a6_diagnostico_acp.py
python a7_acp_campanhas.py
python a8_figuras.py
```

O passo 1 só precisa rodar de novo se a planilha mudar; a tabela que ele gera já está em
`data/artigo/tucurui_superficie_campanhas_bruto.csv`.

## Decisões registradas

- **Ponto JT (jusante) excluído:** fica logo abaixo das turbinas, onde a turbulência e o
  revolvimento de sedimentos distorcem a ACP.
- **Versão D é a análise principal:** sem as 9 campanhas copiadas ou interpoladas e sem
  M1-2007, ano em que só restam 4 meses medidos. A versão A é a matriz publicada na dissertação.
- **Camada:** superficial, como na dissertação ("sistema de água de superfície" do reservatório).
- **Estações:** cheia de dezembro a abril; estiagem de maio a novembro.
- **Unidades:** NH4 e NO3 estão em µg/L do íon e são convertidos para nitrogênio antes da
  comparação com a CONAMA.
- **Limite de fósforo total:** 30 µg/L em M1 e M3 (corpo do reservatório, ambiente lêntico, tempo de residência de cerca de 50 dias) e 50 µg/L em M5 (entrada do rio Tocantins, tributário direto de ambiente lêntico), conforme o art. 15 da CONAMA 357/2005.
- **Legislação:** a Resolução CONAMA 520/2026 alterou a 357/2005 só na parte de lançamento
  de efluentes; os padrões de qualidade da água continuam os mesmos.

## Origem dos dados

Monitoramento da Eletronorte no reservatório da UHE Tucuruí, organizado em planilhas na
UFPA em 2015. Os arquivos originais não estão mais disponíveis. Na organização, os valores
ausentes foram preenchidos com a média do parâmetro e os registros duplicados foram
removidos; a verificação do passo 2 aponta o que ainda é identificável desse tratamento.
