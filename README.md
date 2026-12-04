# Qualidade da Água do Reservatório de Tucuruí (PA) · Análise Multivariada

**Análise de Componentes Principais e Agrupamento Hierárquico em 14 parâmetros de qualidade da água · 2004 a 2010**

Reprodução em Python da minha dissertação de mestrado em Ciências e Meio Ambiente (PPGCMA/UFPA, 2016), originalmente feita no Minitab 14. O trabalho recebeu **1º lugar entre os melhores trabalhos do II Simpósio de Geotecnologia da UFPA**.

![Biplot da ACP](docs/img/03_biplot.png)

[![App ao vivo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://tucurui-qualidade-agua.streamlit.app/) [![Abrir no GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/waldineilameira-lab/tucurui-qualidade-agua-multivariada)

**🚀 App ao vivo:** [tucurui-qualidade-agua.streamlit.app](https://tucurui-qualidade-agua.streamlit.app/)

## App de monitoramento (Streamlit)

O projeto inclui um app com quatro abas:

| Aba | O que faz | Dados |
|---|---|---|
| 🌐 **Qualquer corpo hídrico** | Recebe um CSV de monitoramento de qualquer rio, reservatório, estuário ou mar e entrega um **painel de indicadores para o gestor** (% de amostras fora do limite da CONAMA 357/2005, local mais crítico, tendência e perfis de qualidade), com a ACP e o agrupamento de Ward como detalhes técnicos | CSV do usuário, ou um dos exemplos |
| 📊 **Dissertação interativa** | Biplot, scree plot, correlações, dendrograma e perfil dos grupos, com filtros por ano e ponto | Eletronorte, 2004–2010 |
| 🌊 **Reservatório hoje** | Nível, volume útil e vazões diárias da UHE Tucuruí, com variação em 7 dias | ONS, atualizado 3× ao dia |
| 🧪 **Classificar nova amostra** | Recebe os valores de uma coleta nova (ou um CSV com várias) e indica a qual grupo da dissertação ela se parece, com alerta de eutrofização e comparação com a CONAMA 357/2005 | Modelo treinado nos dados da dissertação |

O classificador usa o centroide mais próximo em 8 parâmetros e acerta **18 de 21 amostras (86%)** em validação cruzada *leave-one-out*.

## Modo genérico: qualquer corpo hídrico

A aba **🌐 Qualquer corpo hídrico** aplica o método da dissertação a outros dados, sem mexer no código:

1. **Dados:** envie um CSV com uma amostra por linha e um parâmetro por coluna. O app aceita separador `,` ou `;` e decimal `.` ou `,` (formato do Excel em português).
2. **Configuração:** escolha os parâmetros, a coluna que identifica a amostra (ponto, data) e o que fazer com valores vazios.
3. **Resultado:** ACP pela matriz de correlação, componentes pelo critério de Kaiser, agrupamento de Ward com número de grupos sugerido pelo maior salto do dendrograma (ajustável), perfil e descrição automática de cada grupo. As amostras com grupo e escores podem ser baixadas em CSV.
4. **CONAMA 357/2005:** escolha água doce (classes 1 a 3), salobra ou salina (classes 1 e 2). O app reconhece pelo nome da coluna o parâmetro e a unidade (por exemplo `OD (mg/L)`, `Cobre (µg/L)`), converte µg/L e mg/L, usa o limite de fósforo conforme o ambiente (lêntico, intermediário ou lótico) e o de nitrogênio amoniacal conforme o pH, quando a coluna de pH existe.
5. **Painel do gestor:** o resultado aparece primeiro como indicadores, sem exigir conhecimento de estatística. Todos usam a mesma régua, **% de amostras fora do limite** (quanto maior, pior): **amostras fora do limite** (com pelo menos um parâmetro acima ou abaixo do permitido), **parâmetros com problema**, **local mais crítico** (com semáforo Adequado / Atenção / Crítico), **tendência** (primeira metade do período × segunda metade), **perfis de qualidade** (os grupos da análise, descritos em palavras) e uma **leitura rápida** em frases. A ACP, o dendrograma e a tabela completa da CONAMA ficam em "Detalhes técnicos".

   O semáforo usa a % de amostras com algum parâmetro fora do limite: até 10% = Adequado, até 30% = Atenção, acima de 30% = Crítico. É um critério de triagem deste sistema, ajustável em `SEMAFORO` (`src/generico.py`), e não faz parte da CONAMA.

Exemplos que já vêm no app:

| Exemplo | Para que serve |
|---|---|
| Tucuruí, 14 parâmetros | Mostra que o modo genérico **reproduz exatamente** a dissertação (mesmos autovalores e mesmos 3 grupos) |
| Tucuruí em unidades reais, 8 parâmetros | Testar a comparação com a CONAMA em água doce |
| Estuário **SIMULADO** ([`data/exemplos/estuario_SIMULADO.csv`](data/exemplos/estuario_SIMULADO.csv)) | Testar água salobra e salina. **Dados inventados** por [`scripts/gerar_exemplo_simulado.py`](scripts/gerar_exemplo_simulado.py), não representam nenhum lugar real |

![Biplot do estuário simulado](docs/img/generico/03_biplot_estuario_simulado.png)

No exemplo simulado (rio → canal com esgoto → estuário → costa), o método separa os quatro ambientes só pelos parâmetros, e o canal aparece com mais nutrientes e coliformes e menos oxigênio.

**Cuidados:** a comparação com a CONAMA é uma triagem. O enquadramento oficial é definido pelo órgão gestor, e alguns limites têm regras próprias (coliformes valem para 80% de pelo menos 6 amostras no ano; em água salina o pH também não deve variar mais de 0,2 em relação ao natural). Com poucas amostras, os resultados são exploratórios.

Os gráficos da apresentação do modo genérico ficam em [`docs/img/generico/`](docs/img/generico/) e são recriados por `python scripts/figuras_apresentacao.py`.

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
| Parâmetros | Temperatura, OD, pH, condutividade, Fe²⁺, Fe³⁺, NH₄⁺, NO₃⁻, PO₄³⁻, P total, sólidos totais em suspensão, pigmentação, turbidez, potencial redox |
| Referência legal | Resolução CONAMA 357/2005 |

| Arquivo | Conteúdo |
|---|---|
| [`data/tucurui_autoescalado.csv`](data/tucurui_autoescalado.csv) | Matriz **autoescalada** (média 0 e desvio 1 por parâmetro), recuperada da Tabela 03 da dissertação |
| [`data/parametros_escala.json`](data/parametros_escala.json) | Média e desvio padrão originais de 8 parâmetros (T, pH, CE, NH₄⁺, PO₄³⁻, P, STS, turbidez), recuperados a partir da Tabela 02 com erro < 0,01 |
| [`data/tucurui_medias_reconstruidas.csv`](data/tucurui_medias_reconstruidas.csv) | Médias anuais desses 8 parâmetros em unidades reais |

Os dados brutos originais foram perdidos; os arquivos acima foram reconstruídos a partir das tabelas publicadas na dissertação.

**Dados de operação (aba "Reservatório hoje"):** [Dados Hidrológicos de Reservatórios – base diária](https://dados.ons.org.br/dataset/dados-hidrologicos-res), Portal de Dados Abertos do ONS.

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
| **Grupo 1** | M1 2004–2007 · M3 2004–2006 | Fe³⁺, potencial redox e nitrato mais altos; fosfato e fósforo baixos |
| **Grupo 2** | M1 2008–2010 · M3 2007–2010 | **Fosfato mais alto** e **oxigênio dissolvido mais baixo**, temperatura acima da média |
| **Grupo 3** | M5 · todos os anos | Sólidos, turbidez, fósforo total, OD e pigmentação altos; temperatura e nitrato baixos |

![Perfil dos grupos](docs/img/05_perfil_grupos.png)

### Interpretação

- **Separação espacial:** o ponto M5, na entrada do reservatório, forma um grupo próprio em todos os anos. Ele recebe diretamente a carga de sólidos e nutrientes trazida pelo rio.
- **Mudança temporal:** nos pontos M1 e M3 há uma quebra clara a partir de **2007–2008** (2007 no M3, 2008 no M1). A combinação de mais fosfato e menos oxigênio dissolvido é um sinal de alerta para **eutrofização**, já que o fósforo é o principal nutriente limitante em corpos d'água.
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

### Opção 1 · No navegador, sem instalar nada (GitHub Codespaces)

Clique no botão **Open in GitHub Codespaces** acima. O ambiente cria a `.venv`, instala as dependências e abre o app automaticamente.

### Opção 2 · No seu computador (VSCode)

```bash
git clone https://github.com/waldineilameira-lab/tucurui-qualidade-agua-multivariada.git
cd tucurui-qualidade-agua-multivariada

python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py          # abre o app em http://localhost:8501
python src/analise.py         # recria os gráficos estáticos em docs/img/
```

## Estrutura

```
├── app.py                         # app Streamlit (4 abas)
├── data/
│   ├── tucurui_autoescalado.csv   # matriz 21 × 14 autoescalada
│   ├── parametros_escala.json     # média e desvio originais (8 parâmetros)
│   ├── tucurui_medias_reconstruidas.csv
│   └── exemplos/estuario_SIMULADO.csv  # dados inventados, só para demonstração
├── src/
│   ├── modelo.py                  # ACP, agrupamento de Ward, classificador
│   ├── ons.py                     # leitura dos dados diários do ONS
│   ├── analise.py                 # gera os gráficos estáticos do README
│   ├── generico.py                # modo genérico: leitura de CSV, ACP, Ward, CONAMA 357
│   └── aba_generica.py            # tela da aba "Qualquer corpo hídrico"
├── scripts/
│   ├── gerar_exemplo_simulado.py  # cria o exemplo de estuário SIMULADO
│   └── figuras_apresentacao.py    # gráficos do modo genérico (docs/img/generico/)
├── docs/
│   ├── img/                       # gráficos gerados
│   └── resultados/                # autovalores, loadings, escores e grupos, correlações
├── .devcontainer/                 # configuração do GitHub Codespaces
└── requirements.txt
```

## Limitações

- Os dados são **médias anuais**, o que esconde a variação sazonal (cheia e estiagem).
- Só 8 dos 14 parâmetros puderam ser reconstruídos em unidades reais. Entre eles, apenas o **fósforo total do ponto M5 em 2009 (56 µg/L)** ficou acima da referência de 50 µg/L.
- Com 21 amostras, os resultados são exploratórios e indicam padrões, não relações de causa. O classificador é uma indicação, não um laudo.
- A aba "Reservatório hoje" mostra dados **hidráulicos** do ONS (nível e vazões). Não há fonte pública de qualidade da água de Tucuruí em tempo real.

## Tecnologias

Python · pandas · NumPy · SciPy · Streamlit · Plotly · Matplotlib · Estatística multivariada (ACP, Ward) · Dados abertos (ONS) · GitHub Codespaces

## Referência e autoria

ROSA, Waldinei Lameira. **Aplicação de técnicas de análise multivariada em variações espaciais e temporais na qualidade da água do reservatório de Tucuruí-PA.** Dissertação (Mestrado em Ciências e Meio Ambiente) — Universidade Federal do Pará, Belém, 2016. Orientador: Prof. Dr. Ricardo J. A. Deus. Coorientador: Prof. Dr. Cláudio Nahum Alves.

Dados de monitoramento cedidos pela **Eletronorte**.

**Waldinei Lameira** · [LinkedIn](https://www.linkedin.com/in/waldineilameira) · [GitHub](https://github.com/waldineilameira-lab)
