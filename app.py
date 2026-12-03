"""
Monitoramento da Qualidade da Água · Reservatório da UHE Tucuruí (PA)

App em Streamlit com quatro abas:
  1. Qualquer corpo hídrico (modo genérico: CSV próprio + CONAMA 357/2005)
  2. Dissertação interativa (ACP e agrupamento, 2004–2010)
  3. Reservatório hoje (dados diários de operação do ONS)
  4. Classificar nova amostra (modelo da dissertação aplicado a coletas novas)

Executar:  streamlit run app.py
"""

from datetime import date

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.cluster.hierarchy import dendrogram, set_link_color_palette

from src import aba_generica, ons
from src.modelo import (CORES_GRUPO, CORES_PONTO, GRUPOS, NOMES, PARAMETROS,
                        PARAMETROS_CLASSIFICADOR, PONTOS, REFERENCIAS, UNIDADES, acp,
                        agrupar, carregar_dados, carregar_escala, checar_referencias,
                        medias_reais, perfil_grupos, treinar_classificador,
                        validacao_cruzada)

st.set_page_config(page_title="Qualidade da Água · Análise Multivariada", page_icon="💧", layout="wide")


# =========================================================================== modelo (cache)

@st.cache_resource
def preparar_modelo():
    df = carregar_dados()
    escala = carregar_escala()
    resultado = acp(df)
    Z, grupos = agrupar(df)
    reais = medias_reais(df, escala)
    clf = treinar_classificador(df, grupos, escala)
    cv = validacao_cruzada(df, grupos, escala)
    acp8 = acp(df, PARAMETROS_CLASSIFICADOR)
    return df, escala, resultado, Z, grupos, reais, clf, cv, acp8


df, escala, res, Z, grupos, reais, clf, cv, acp8 = preparar_modelo()
acerto_cv = cv["acerto"].mean() * 100


@st.cache_data(ttl=3 * 3600, show_spinner="Baixando dados do ONS…")
def dados_ons(anos: tuple[int, ...]):
    return ons.dados_tucurui(list(anos))


# =========================================================================== gráficos

def fig_biplot(cor_por: str, anos: tuple[int, int]) -> go.Figure:
    esc = pd.DataFrame(res.escores[:, :2], index=df.index, columns=["CP1", "CP2"])
    esc = esc.join(df[["ponto", "ano"]]).join(grupos)
    esc = esc[esc["ano"].between(*anos)]
    esc["Ponto"] = esc["ponto"].map(PONTOS)

    if cor_por == "Ponto de coleta":
        fig = px.scatter(esc, x="CP1", y="CP2", color="Ponto", text="ano",
                         color_discrete_map={PONTOS[k]: v for k, v in CORES_PONTO.items()},
                         hover_name=esc.index, hover_data={"grupo": True, "ano": False})
    else:
        fig = px.scatter(esc, x="CP1", y="CP2", color="grupo", text="ano",
                         color_discrete_map=CORES_GRUPO, category_orders={"grupo": list(GRUPOS)},
                         hover_name=esc.index, hover_data={"Ponto": True, "ano": False})
    fig.update_traces(marker=dict(size=13, line=dict(width=1, color="white")),
                      textposition="top center", textfont_size=10)

    cargas = res.cargas(2) * 3.2
    for p, (x, y) in cargas.iterrows():
        fig.add_annotation(x=x, y=y, ax=0, ay=0, xref="x", yref="y", axref="x", ayref="y",
                           showarrow=True, arrowhead=2, arrowsize=1, arrowwidth=1.2,
                           arrowcolor="rgba(90,90,90,0.55)", text="")
        fig.add_annotation(x=x * 1.12, y=y * 1.12, text=p, showarrow=False,
                           font=dict(size=11, color="#444"),
                           hovertext=f"{NOMES[p]}: carga CP1 {x / 3.2:.2f} · CP2 {y / 3.2:.2f}")
    v = res.variancia
    fig.add_hline(y=0, line_color="lightgrey", line_width=1)
    fig.add_vline(x=0, line_color="lightgrey", line_width=1)
    fig.update_layout(height=560, legend_title_text="",
                      xaxis_title=f"CP1 ({v[0]:.1f}% da variância)",
                      yaxis_title=f"CP2 ({v[1]:.1f}% da variância)",
                      margin=dict(t=30, l=10, r=10, b=10))
    return fig


def fig_scree() -> go.Figure:
    tab = res.tabela_variancia()
    fig = go.Figure()
    fig.add_bar(x=tab.index, y=tab["Variância (%)"], name="Variância (%)", marker_color="#9ecae1")
    fig.add_scatter(x=tab.index, y=tab["Acumulada (%)"], name="Acumulada (%)",
                    mode="lines+markers", line_color="#1f4e79")
    fig.add_hline(y=tab["Acumulada (%)"].iloc[res.n_kaiser - 1], line_dash="dot",
                  line_color="grey",
                  annotation_text=f"{res.n_kaiser} CPs = {tab['Acumulada (%)'].iloc[res.n_kaiser - 1]:.1f}%")
    fig.update_layout(height=380, yaxis_title="%", legend=dict(orientation="h", y=1.12),
                      margin=dict(t=30, l=10, r=10, b=10))
    return fig


def fig_correlacoes() -> go.Figure:
    R = pd.DataFrame(res.correlacoes, index=PARAMETROS, columns=PARAMETROS)
    R = R.where(np.tril(np.ones(R.shape, dtype=bool), k=-1))
    fig = px.imshow(R, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                    aspect="auto")
    fig.update_traces(textfont_size=9)
    fig.update_layout(height=380, coloraxis_colorbar_title="r", margin=dict(t=30, l=10, r=10, b=10))
    return fig


def fig_dendrograma() -> go.Figure:
    corte = (Z[-3, 2] + Z[-2, 2]) / 2
    set_link_color_palette([CORES_GRUPO["Grupo 3"], CORES_GRUPO["Grupo 1"], CORES_GRUPO["Grupo 2"]])
    d = dendrogram(Z, labels=df.index.tolist(), color_threshold=corte,
                   above_threshold_color="#999999", no_plot=True)
    set_link_color_palette(None)
    fig = go.Figure()
    for xs, ys, cor in zip(d["icoord"], d["dcoord"], d["color_list"]):
        fig.add_scatter(x=xs, y=ys, mode="lines", line=dict(color=cor, width=2),
                        hoverinfo="skip", showlegend=False)
    posicoes = [5 + 10 * i for i in range(len(d["ivl"]))]
    fig.add_hline(y=corte, line_dash="dash", line_color="grey",
                  annotation_text="corte em 3 grupos")
    fig.update_layout(height=420, yaxis_title="Distância (Ward)",
                      xaxis=dict(tickmode="array", tickvals=posicoes, ticktext=d["ivl"],
                                 tickangle=-90),
                      margin=dict(t=30, l=10, r=10, b=10))
    return fig


def fig_perfil() -> go.Figure:
    perfil = perfil_grupos(df, grupos).reset_index(names="Parâmetro")
    longo = perfil.melt(id_vars="Parâmetro", var_name="Grupo", value_name="Escore z médio")
    fig = px.bar(longo, x="Parâmetro", y="Escore z médio", color="Grupo", barmode="group",
                 color_discrete_map=CORES_GRUPO,
                 hover_data={"Parâmetro": True},
                 labels={"Escore z médio": "Média padronizada (z)"})
    fig.update_layout(height=400, legend_title_text="", margin=dict(t=30, l=10, r=10, b=10))
    return fig


def fig_nova_amostra(z_nova: np.ndarray, grupo_previsto: str) -> go.Figure:
    esc = pd.DataFrame(acp8.escores[:, :2], index=df.index, columns=["CP1", "CP2"]).join(grupos)
    fig = px.scatter(esc, x="CP1", y="CP2", color="grupo", color_discrete_map=CORES_GRUPO,
                     category_orders={"grupo": list(GRUPOS)}, hover_name=esc.index, opacity=0.75)
    fig.update_traces(marker=dict(size=11))
    p = acp8.projetar(z_nova)[0]
    fig.add_scatter(x=[p[0]], y=[p[1]], mode="markers+text", text=["Nova amostra"],
                    textposition="top center", name="Nova amostra",
                    marker=dict(symbol="star", size=22, color=CORES_GRUPO[grupo_previsto],
                                line=dict(width=2, color="black")))
    v = acp8.variancia
    fig.update_layout(height=430, legend_title_text="",
                      xaxis_title=f"CP1 ({v[0]:.1f}%)", yaxis_title=f"CP2 ({v[1]:.1f}%)",
                      margin=dict(t=30, l=10, r=10, b=10))
    return fig


# =========================================================================== cabeçalho

st.title("💧 Qualidade da Água · Análise Multivariada")
st.caption("Método da dissertação de mestrado de **Waldinei Lameira Rosa** (PPGCMA/UFPA, 2016), "
           "validado no reservatório da UHE Tucuruí (PA) e aplicável a qualquer corpo hídrico · "
           "[GitHub](https://github.com/waldineilameira-lab) · "
           "[LinkedIn](https://www.linkedin.com/in/waldineilameira)")

aba0, aba1, aba2, aba3 = st.tabs(["🌐 Qualquer corpo hídrico", "📊 Dissertação Tucuruí",
                                  "🌊 Reservatório hoje (ONS)", "🧪 Classificar nova amostra"])


# =========================================================================== aba 0

with aba0:
    aba_generica.renderizar()


# =========================================================================== aba 1

with aba1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Amostras", "21", "3 pontos × 7 anos", delta_color="off")
    c2.metric("Parâmetros", "14", "físico-químicos", delta_color="off")
    c3.metric("Variância explicada", f"{res.variancia[:res.n_kaiser].sum():.1f}%",
              f"{res.n_kaiser} componentes", delta_color="off")
    c4.metric("Grupos", "3", "método de Ward", delta_color="off")

    st.markdown(
        "O reservatório de Tucuruí alagou cerca de **2.430 km²** da Amazônia. Com dados de "
        "monitoramento da **Eletronorte (2004–2010)** em três pontos, a **Análise de Componentes "
        "Principais (ACP)** resume 14 parâmetros em poucos eixos e a **Análise de Agrupamento** "
        "revela quais amostras se parecem entre si."
    )

    st.subheader("Biplot: amostras e parâmetros no mesmo gráfico")
    f1, f2 = st.columns([1, 2])
    cor_por = f1.radio("Colorir por", ["Grupo", "Ponto de coleta"], horizontal=True)
    anos_sel = f2.slider("Anos", 2004, 2010, (2004, 2010))
    st.plotly_chart(fig_biplot(cor_por, anos_sel))
    st.caption("Pontos próximos têm qualidade da água parecida. A seta indica para onde aquele "
               "parâmetro aumenta. Passe o mouse para ver detalhes.")

    g1, g2 = st.columns(2)
    with g1:
        st.subheader("Quanto cada componente explica")
        st.plotly_chart(fig_scree())
    with g2:
        st.subheader("Correlação entre parâmetros")
        st.plotly_chart(fig_correlacoes())

    st.subheader("Agrupamento hierárquico")
    st.plotly_chart(fig_dendrograma())

    st.subheader("O que caracteriza cada grupo")
    st.plotly_chart(fig_perfil())
    st.markdown(
        "- **Grupo 1 · M1 2004–2007 e M3 2004–2006:** Fe³⁺, potencial redox e nitrato mais altos; "
        "fosfato e fósforo baixos.\n"
        "- **Grupo 2 · M1 2008–2010 e M3 2007–2010:** **fosfato mais alto e oxigênio dissolvido mais "
        "baixo**, sinal de alerta para eutrofização.\n"
        "- **Grupo 3 · M5, todos os anos:** a entrada do reservatório concentra sólidos, "
        "turbidez e fósforo total."
    )

    with st.expander("Médias anuais em unidades reais e comparação com a CONAMA 357/2005"):
        st.markdown("Valores reconstruídos para os 8 parâmetros cuja média e desvio originais "
                    "foram recuperados. Células em vermelho estão acima da referência.")
        tabela = reais.copy()
        tabela.columns = [c if c in ("ponto", "ano") else f"{c} ({UNIDADES[c]})".replace(" ()", "")
                          for c in tabela.columns]

        def destacar(col):
            p = col.name.split(" ")[0]
            if p not in REFERENCIAS:
                return [""] * len(col)
            minimo, maximo = REFERENCIAS[p]
            fora = ((col < minimo) if minimo is not None else False) | \
                   ((col > maximo) if maximo is not None else False)
            return ["background-color: #f8d7da" if f else "" for f in fora]

        st.dataframe(tabela.style.apply(destacar).format(precision=2, subset=tabela.columns[2:]))

    with st.expander("Validação: Python × Minitab (dissertação)"):
        st.markdown(
            "| Resultado | Dissertação (Minitab 14) | Este app (Python) |\n|---|---|---|\n"
            f"| Autovalores CP1–CP4 | 4,935 · 3,219 · 1,632 · 1,322 | "
            f"{' · '.join(f'{a:.3f}'.replace('.', ',') for a in res.autovalores[:4])} |\n"
            f"| Variância acumulada | 79,3% | {res.variancia[:4].sum():.1f}% |\n"
            "| Grupos | 3 | 3, com a mesma composição |"
        )
        st.dataframe(res.cargas().round(3))


# =========================================================================== aba 2

with aba2:
    st.markdown(
        "Dados **diários de operação** da UHE Tucuruí publicados pelo **ONS** (Operador Nacional "
        "do Sistema Elétrico), atualizados três vezes ao dia. São dados hidráulicos (nível e "
        f"vazões), não de qualidade da água. Fonte: [dados.ons.org.br]({ons.PAGINA_FONTE})."
    )
    ano_atual = date.today().year
    a1, a2 = st.columns([3, 1])
    anos = a1.multiselect("Anos", list(range(ano_atual, 1999, -1)),
                          default=[ano_atual - 1, ano_atual])
    if a2.button("🔄 Atualizar agora"):
        dados_ons.clear()

    if not anos:
        st.info("Escolha pelo menos um ano.")
    else:
        hist, avisos = dados_ons(tuple(sorted(anos)))
        for aviso in avisos:
            st.warning(f"Não foi possível baixar {aviso}")

        if hist.empty:
            st.error(
                "Nenhum dado do ONS foi carregado. Possíveis causas: sem internet, rede que "
                "bloqueia o endereço do ONS (comum em redes corporativas) ou arquivo do ano "
                "ainda não publicado. Tente novamente ou escolha outro ano."
            )
        else:
            ultimo = hist["data"].max()
            st.caption(f"Última medição disponível: **{ultimo:%d/%m/%Y}** · "
                       f"{len(hist):,} registros diários".replace(",", "."))

            resumo = ons.resumo_atual(hist).set_index("coluna")
            principais = ["val_nivelmontante", "val_volumeutilcon",
                          "val_vazaoafluente", "val_vazaodefluente"]
            cols = st.columns(4)
            for col_st, var in zip(cols, principais):
                if var in resumo.index:
                    r = resumo.loc[var]
                    casas = 2 if r["unidade"] in ("m", "%") else 0
                    delta = None if pd.isna(r["delta"]) else f"{r['delta']:+,.{casas}f} em 7 dias"
                    col_st.metric(f"{r['variavel']} ({r['unidade']})",
                                  f"{r['valor']:,.{casas}f}".replace(",", "X").replace(".", ",")
                                  .replace("X", "."), delta)

            disponiveis = [c for c in ons.VARIAVEIS if c in hist.columns]
            escolha = st.multiselect(
                "Variáveis no gráfico", disponiveis,
                default=[c for c in ["val_vazaoafluente", "val_vazaodefluente"] if c in disponiveis],
                format_func=lambda c: f"{ons.VARIAVEIS[c][0]} ({ons.VARIAVEIS[c][1]})")
            if escolha:
                # Calendário diário completo: dias sem medição (anos não selecionados)
                # viram lacunas no gráfico, em vez de uma reta ligando os períodos.
                diario = (hist.set_index("data")[escolha]
                          .resample("D").mean().reset_index())
                longo = diario.melt(id_vars="data", value_vars=escolha, var_name="coluna",
                                    value_name="valor")
                longo["variavel"] = longo["coluna"].map(lambda c: ons.VARIAVEIS[c][0])
                longo["unidade"] = longo["coluna"].map(lambda c: ons.VARIAVEIS[c][1])
                unidades = list(dict.fromkeys(ons.VARIAVEIS[c][1] for c in escolha))

                # Um painel por unidade (m³/s, m, %), cada um com sua própria escala
                fig = px.line(longo, x="data", y="valor", color="variavel",
                              facet_row="unidade", category_orders={"unidade": unidades},
                              labels={"data": "", "valor": "", "variavel": ""})
                fig.update_traces(connectgaps=False)
                fig.update_yaxes(matches=None, title_text="")
                fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
                fig.update_layout(height=260 * len(unidades) + 80,
                                  legend=dict(orientation="h", y=1.08),
                                  margin=dict(t=40, l=10, r=40, b=10))
                st.plotly_chart(fig)
                st.caption("Um painel por unidade de medida, cada um com sua própria escala.")

            with st.expander("Tabela de dados"):
                st.dataframe(hist.sort_values("data", ascending=False))
                st.download_button("Baixar CSV", hist.to_csv(index=False).encode("utf-8"),
                                   file_name="tucurui_ons_diario.csv", mime="text/csv")

    st.info(
        "**Por que isso importa para a qualidade da água?** Vazão e tempo de residência afetam "
        "diretamente a diluição de nutrientes e a sedimentação de sólidos. Na estiagem, com menos "
        "vazão, a água fica mais tempo no reservatório e o risco de eutrofização aumenta."
    )


# =========================================================================== aba 3

with aba3:
    st.markdown(
        "Digite os resultados de uma **nova coleta**. O modelo da dissertação compara a amostra "
        "com o perfil de cada grupo e indica com qual ela mais se parece. Se ela se parecer com "
        "o **Grupo 2 (a partir de 2007–2008)**, é um sinal de alerta para eutrofização."
    )
    st.caption(f"Modelo: centroide mais próximo em {len(PARAMETROS_CLASSIFICADOR)} parâmetros "
               f"autoescalados · acerto em validação cruzada (leave-one-out): "
               f"**{cv['acerto'].sum()} de {len(cv)} amostras ({acerto_cv:.0f}%)**. "
               "Treinado com médias anuais de 2004–2010: use como indicação, não como laudo.")

    exemplos = {"Média geral do período": None}
    exemplos.update({f"Amostra {c} (ponto {c[:2]}, 20{c[-2:]})": c
                     for c in ["M1-04", "M1-09", "M5-08", "M3-10"]})
    exemplo = st.selectbox("Preencher com um exemplo", list(exemplos))
    origem = exemplos[exemplo]

    with st.form("nova_amostra"):
        colunas = st.columns(4)
        valores = {}
        for i, p in enumerate(PARAMETROS_CLASSIFICADOR):
            padrao = escala[p]["media"] if origem is None else reais.loc[origem, p]
            rotulo = f"{NOMES[p]} ({UNIDADES[p]})" if UNIDADES[p] else NOMES[p]
            valores[p] = colunas[i % 4].number_input(
                rotulo, value=float(round(padrao, 2)), step=0.1, format="%.2f",
                key=f"{p}_{exemplo}")
        enviado = st.form_submit_button("Classificar amostra", type="primary")

    if enviado:
        resultado = clf.classificar(valores)
        grupo = resultado.index[0]
        semelhanca = resultado["semelhanca_%"].iloc[0]
        refs = checar_referencias(valores)
        fora = refs[refs["Situação"] == "Fora do limite"]

        texto = f"**{grupo} · {GRUPOS[grupo]}** (semelhança de {semelhanca:.0f}%)"
        if grupo == "Grupo 2":
            st.warning(f"⚠️ A amostra se parece com o {texto}: perfil de **fosfato alto e "
                       "oxigênio baixo**, associado ao risco de eutrofização.")
        elif grupo == "Grupo 3":
            st.info(f"A amostra se parece com o {texto}: perfil típico da entrada do "
                    "reservatório, com mais sólidos, turbidez e fósforo total.")
        else:
            st.success(f"A amostra se parece com o {texto}: perfil do início do monitoramento, "
                       "com fosfato e fósforo baixos.")
        if len(fora):
            st.error("Parâmetros acima da referência CONAMA 357/2005: "
                     + ", ".join(fora["Parâmetro"]))

        r1, r2 = st.columns([3, 2])
        with r1:
            st.plotly_chart(fig_nova_amostra(clf.padronizar(valores), grupo))
            st.caption(f"ACP dos {len(PARAMETROS_CLASSIFICADOR)} parâmetros do classificador. "
                       "A estrela é a nova amostra.")
        with r2:
            barras = resultado.reset_index()
            barras["descricao"] = barras["grupo"].map(GRUPOS)
            fig = px.bar(barras, x="semelhanca_%", y="grupo", orientation="h", color="grupo",
                         color_discrete_map=CORES_GRUPO, text=barras["semelhanca_%"].round(0),
                         hover_data={"descricao": True, "distancia": ":.2f"},
                         labels={"semelhanca_%": "Semelhança (%)", "grupo": ""})
            fig.update_layout(height=230, showlegend=False, margin=dict(t=10, l=10, r=10, b=10),
                              yaxis=dict(categoryorder="total ascending"))
            st.plotly_chart(fig)
            st.dataframe(refs, hide_index=True)

    st.divider()
    st.subheader("Classificar várias amostras (CSV)")
    st.markdown("Envie um CSV com uma amostra por linha e as colunas "
                f"`{', '.join(PARAMETROS_CLASSIFICADOR)}`, nas unidades acima. "
                "É o formato que uma estação automática ou uma boia de monitoramento "
                "poderia gerar.")
    modelo_csv = reais[PARAMETROS_CLASSIFICADOR].head(3).reset_index(drop=True)
    st.download_button("Baixar modelo de CSV", modelo_csv.to_csv(index=False).encode("utf-8"),
                       file_name="modelo_amostras.csv", mime="text/csv")
    arquivo = st.file_uploader("Arquivo CSV", type="csv")
    if arquivo is not None:
        try:
            lote = pd.read_csv(arquivo, sep=None, engine="python")
            faltando = [p for p in PARAMETROS_CLASSIFICADOR if p not in lote.columns]
            if faltando:
                st.error(f"Colunas faltando: {', '.join(faltando)}")
            else:
                saida = clf.classificar_lote(lote)
                st.dataframe(saida, hide_index=True)
                st.download_button("Baixar resultado", saida.to_csv(index=False).encode("utf-8"),
                                   file_name="amostras_classificadas.csv", mime="text/csv")
        except Exception as erro:
            st.error(f"Não foi possível ler o arquivo: {erro}")


st.divider()
st.caption("ROSA, W. L. *Aplicação de técnicas de análise multivariada em variações espaciais e "
           "temporais na qualidade da água do reservatório de Tucuruí-PA*. Dissertação "
           "(Mestrado em Ciências e Meio Ambiente) – UFPA, 2016. Dados de qualidade: Eletronorte. "
           "Dados de operação: ONS.")
