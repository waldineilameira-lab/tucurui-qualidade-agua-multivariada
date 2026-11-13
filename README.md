# Qualidade da Água do Reservatório de Tucuruí (PA) · Análise Multivariada

**Análise de Componentes Principais e Agrupamento Hierárquico em 14 parâmetros de qualidade da água · 2004 a 2010**

Reprodução em Python da minha dissertação de mestrado em Ciências e Meio Ambiente (PPGCMA/UFPA, 2016), originalmente feita no Minitab 14. O trabalho recebeu **1º lugar entre os melhores trabalhos do II Simpósio de Geotecnologia da UFPA**.

![Biplot da ACP](docs/img/03_biplot.png)

---

## Contexto

A Usina Hidrelétrica de Tucuruí é a segunda maior do Brasil, e seu reservatório alagou cerca de **2.430 km²** da Amazônia. Mudanças no entorno (ocupação humana, uso do solo, aporte de nutrientes) alteram a qualidade da água, e acompanhar 14 parâmetros ao mesmo tempo, em vários pontos e anos, é difícil de fazer olhando tabela por tabela.

**Pergunta:** existem padrões espaciais (entre pontos do reservatório) e temporais (entre anos) na qualidade da água? Quais parâmetros explicam esses padrões?

## Dados

| Item | Descrição |
|---|---|
| Fonte | Monitoramento da Eletronorte, gestora da UHE Tucuruí |
| Período | 2004 a 2010 (médias anuais) |
| Pontos | **M1** barragem (exutório) · **M3** calha central · **M5** montante (entrada do reservatório) |
| Matriz | 21 amostras (3 pontos × 7 anos) × 14 parâmetros |
| Parâmetros | Temperatura, OD, pH, condutividade, Fe²⁺, Fe³⁺, NH₄⁺, NO₃⁻, PO₄³⁻, P total, sólidos totais solúveis, pigmentação, turbidez, potencial redox |
| Referência legal | Resolução CONAMA 357/2005 |

O arquivo [`data/tucurui_autoescalado.csv`](data/tucurui_autoescalado.csv) contém a matriz **autoescalada** (média 0 e desvio 1 por parâmetro), recuperada da Tabela 03 da dissertação. Os dados brutos originais em mg/L e µg/L não estão mais disponíveis.

## Método

1. **Autoescalamento** de cada parâmetro (escore z), para que unidades diferentes tenham o mesmo peso.
2. **ACP** sobre a matriz de correlação, com número de componentes definido pelo **critério de Kaiser** (autovalor > 1).
3. **Agrupamento hierárquico** das amostras pelo **método de Ward** com distância euclidiana.
4. **Validação:** os resultados em Python foram comparados com as tabelas da dissertação (Minitab).

## Resultados

### 4 componentes explicam 79,3% da variação

![Scree plot](docs/img/01_scree_plot.png)

| Componente | Autovalor | Variância | Acumulada | Parâmetros com mais peso |
|---|---|---|---|---|
| CP1 | 4,935 | 35,2% | 35,2% | STS, P, CE (+) · NO₃⁻, T (−) |
| CP2 | 3,219 | 23,0% | 58,2% | PO₄³⁻, NH₄⁺ (+) · Fe³⁺, ORP, OD (−) |
| CP3 | 1,632 | 11,7% | 69,9% | Fe²⁺, pH |
| CP4 | 1,322 | 9,4% | 79,3% | NH₄⁺, pigmentação |

### Três grupos bem definidos

![Dendrograma](docs/img/04_dendrograma.png)

| Grupo | Amostras | O que caracteriza |
|---|---|---|
| **Grupo 1** | M1 e M3 · 2004–2007 | Fe³⁺, potencial redox e nitrato mais altos; fosfato e fósforo baixos |
| **Grupo 2** | M1 e M3 · 2008–2010 | **Fosfato mais alto** e **oxigênio dissolvido mais baixo**, temperatura acima da média |
| **Grupo 3** | M5 · todos os anos | Sólidos, turbidez, fósforo total, OD e pigmentação altos; temperatura e nitrato baixos |

![Perfil dos grupos](docs/img/05_perfil_grupos.png)

### Interpretação

- **Separação espacial:** o ponto M5, na entrada do reservatório, forma um grupo próprio em todos os anos. Ele recebe diretamente a carga de sólidos e nutrientes trazida pelo rio.
- **Mudança temporal:** nos pontos M1 e M3 há uma quebra clara a partir de **2008**. A combinação de mais fosfato e menos oxigênio dissolvido é um sinal de alerta para **eutrofização**, já que o fósforo é o principal nutriente limitante em corpos d'água.
- **Aplicação:** técnicas multivariadas resumem 14 parâmetros em poucos eixos e grupos, o que apoia a gestão da qualidade da água e a priorização do monitoramento em reservatórios hidrelétricos.

### Correlações entre parâmetros

![Correlações](docs/img/02_correlacoes.png)

Destaques: P × STS (0,72), OD × turbidez (0,71), T × OD (−0,68) e Fe³⁺ × PO₄³⁻ (−0,66).

## Validação contra a dissertação

| Resultado | Dissertação (Minitab 14) | Este repositório (Python) |
|---|---|---|
| Autovalores CP1–CP4 | 4,935 · 3,219 · 1,632 · 1,322 | 4,935 · 3,219 · 1,632 · 1,322 |
| Variância acumulada (4 CPs) | 79,3% | 79,3% |
| Loadings (Tabela 08) | — | idênticos até a 3ª casa decimal |
| 1ª fusão do agrupamento | M1-05 + M1-07 (distância 1,685) | M1-05 + M1-07 (distância 1,684) |
| Grupos formados | 3 | 3, com a mesma composição |

## Como executar

```bash
git clone https://github.com/waldineilameira-lab/tucurui-qualidade-agua-multivariada.git
cd tucurui-qualidade-agua-multivariada

python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

pip install -r requirements.txt
python src/analise.py
```

O script recria todos os gráficos em `docs/img/` e as tabelas em `docs/resultados/`.

## Estrutura

```
├── data/
│   └── tucurui_autoescalado.csv   # matriz 21 × 14 autoescalada
├── docs/
│   ├── img/                       # gráficos gerados
│   └── resultados/                # autovalores, loadings, escores e grupos, correlações
├── src/
│   └── analise.py                 # ACP + agrupamento + gráficos
└── requirements.txt
```

## Limitações

- Os dados são **médias anuais**, o que esconde a variação sazonal (cheia e estiagem).
- Apenas a matriz autoescalada foi preservada, então não é possível comparar os valores diretamente com os limites da CONAMA 357/2005 neste repositório.
- Com 21 amostras, os resultados são exploratórios e indicam padrões, não relações de causa.

## Tecnologias

Python · pandas · NumPy · SciPy · Matplotlib · Estatística multivariada (ACP, Ward)

## Referência e autoria

ROSA, Waldinei Lameira. **Aplicação de técnicas de análise multivariada em variações espaciais e temporais na qualidade da água do reservatório de Tucuruí-PA.** Dissertação (Mestrado em Ciências e Meio Ambiente) — Universidade Federal do Pará, Belém, 2016. Orientador: Prof. Dr. Ricardo J. A. Deus. Coorientador: Prof. Dr. Cláudio Nahum Alves.

Dados de monitoramento cedidos pela **Eletronorte**.

**Waldinei Lameira** · [LinkedIn](https://www.linkedin.com/in/waldineilameira) · [GitHub](https://github.com/waldineilameira-lab)
