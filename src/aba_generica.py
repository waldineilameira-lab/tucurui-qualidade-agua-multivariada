"""
Aba "Qualquer corpo hídrico" do app: interface Streamlit do modo genérico.

A lógica estatística fica em src/generico.py; aqui só a tela.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.cluster.hierarchy import dendrogram, set_link_color_palette

from src import generico as g
from src.modelo import RAIZ

PALETA = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEM_CONAMA = "— (não comparar)"
UNIDADES_OPCOES = ["mg/L", "µg/L", "UNT", "NMP/100 mL", ""]

EXEMPLOS = {
    "Enviar meu CSV": None,
    "Exemplo 1 · Tucuruí, água doce (dados reais da dissertação, 14 parâmetros)": "tucurui",
    "Exemplo 2 · Tucuruí em unidades reais (8 parâmetros, para testar a CONAMA)": "tucurui_un",
    "Exemplo 3 · Estuário SIMULADO (rio → canal → estuário → costa)": "estuario",
}


# =========================================================================== gráficos

def _cores(grupos: list[str]) -> dict[str, str]:
    return {gr: PALETA[i % len(PALETA)] for i, gr in enumerate(sorted(grupos))}


def fig_biplot(r: g.ResultadoGenerico, cor: pd.Series, titulo_cor: str) -> go.Figure:
    esc = pd.DataFrame(r.acp.escores[:, :2], index=r.z.index, columns=["CP1", "CP2"])
    esc["amostra"] = r.rotulos
    esc[titulo_cor] = cor.astype(str).values
    mapa = _cores(r.grupos.unique()) if titulo_cor == "Grupo" else None
    fig = px.scatter(esc, x="CP1", y="CP2", color=titulo_cor, hover_name="amostra",
                     color_discrete_map=mapa,
                     category_orders={titulo_cor: sorted(esc[titulo_cor].unique())})
    fig.update_traces(marker=dict(size=12, line=dict(width=1, color="white")))

    cargas = r.cargas(2)
    escala = 0.85 * np.abs(esc[["CP1", "CP2"]].to_numpy()).max() / max(
        np.abs(cargas.to_numpy()).max(), 1e-9)
    for p, (x, y) in cargas.iterrows():
        fig.add_annotation(x=x * escala, y=y * escala, ax=0, ay=0, xref="x", yref="y",
                           axref="x", ayref="y", showarrow=True, arrowhead=2, arrowwidth=1.2,
                           arrowcolor="rgba(90,90,90,0.55)", text="")
        fig.add_annotation(x=x * escala * 1.1, y=y * escala * 1.1, text=str(p),
                           showarrow=False, font=dict(size=10, color="#444"),
                           hovertext=f"{p}: carga CP1 {x:.2f} · CP2 {y:.2f}")
    v = r.acp.variancia
    fig.add_hline(y=0, line_color="lightgrey", line_width=1)
    fig.add_vline(x=0, line_color="lightgrey", line_width=1)
    fig.update_layout(height=540, legend_title_text=titulo_cor,
                      xaxis_title=f"CP1 ({v[0]:.1f}% da variância)",
                      yaxis_title=f"CP2 ({v[1]:.1f}% da variância)",
                      margin=dict(t=30, l=10, r=10, b=10))
    return fig


def fig_scree(r: g.ResultadoGenerico) -> go.Figure:
    tab = r.acp.tabela_variancia()
    n = max(r.acp.n_kaiser, 1)
    fig = go.Figure()
    fig.add_bar(x=tab.index, y=tab["Variância (%)"], name="Variância (%)", marker_color="#9ecae1")
    fig.add_scatter(x=tab.index, y=tab["Acumulada (%)"], name="Acumulada (%)",
                    mode="lines+markers", line_color="#1f4e79")
    fig.add_hline(y=tab["Acumulada (%)"].iloc[n - 1], line_dash="dot", line_color="grey",
                  annotation_text=f"{n} CPs (Kaiser) = {tab['Acumulada (%)'].iloc[n - 1]:.1f}%")
    fig.update_layout(height=360, yaxis_title="%", legend=dict(orientation="h", y=1.12),
                      margin=dict(t=30, l=10, r=10, b=10))
    return fig


def fig_dendrograma(r: g.ResultadoGenerico) -> go.Figure:
    Z = r.ligacao
    k = r.n_grupos
    corte = (Z[-k, 2] + Z[-k + 1, 2]) / 2
    set_link_color_palette(PALETA)
    d = dendrogram(Z, labels=r.rotulos.tolist(), color_threshold=corte,
                   above_threshold_color="#999999", no_plot=True)
    set_link_color_palette(None)
    fig = go.Figure()
    for xs, ys, c in zip(d["icoord"], d["dcoord"], d["color_list"]):
        fig.add_scatter(x=xs, y=ys, mode="lines", line=dict(color=c, width=2),
                        hoverinfo="skip", showlegend=False)
    posicoes = [5 + 10 * i for i in range(len(d["ivl"]))]
    fig.add_hline(y=corte, line_dash="dash", line_color="grey",
                  annotation_text=f"corte em {k} grupos")
    fig.update_layout(height=440, yaxis_title="Distância (Ward)",
                      xaxis=dict(tickmode="array", tickvals=posicoes, ticktext=d["ivl"],
                                 tickangle=-90, tickfont=dict(size=9)),
                      margin=dict(t=30, l=10, r=10, b=10))
    return fig


def fig_perfil(r: g.ResultadoGenerico) -> go.Figure:
    perfil = r.perfil
    fig = px.imshow(perfil, text_auto=".1f", color_continuous_scale="RdBu_r",
                    zmin=-2, zmax=2, aspect="auto",
                    labels=dict(x="", y="", color="z médio"))
    fig.update_layout(height=max(300, 28 * len(perfil) + 80),
                      margin=dict(t=30, l=10, r=10, b=10))
    return fig


# =========================================================================== dados

def _carregar(origem: str | None, arquivo) -> pd.DataFrame | None:
    if origem == "tucurui":
        return g.exemplo_tucurui()
    if origem == "tucurui_un":
        return g.exemplo_tucurui_unidades()
    if origem == "estuario":
        return g.ler_csv(RAIZ / "data" / "exemplos" / "estuario_SIMULADO.csv")
    if arquivo is None:
        return None
    return g.ler_csv(arquivo)


def _modelo_csv() -> bytes:
    exemplo = pd.DataFrame({
        "ponto": ["P1", "P1", "P2", "P2"],
        "data": ["2025-03-10", "2025-09-12", "2025-03-10", "2025-09-12"],
        "OD (mg/L)": [6.8, 5.9, 4.7, 4.1],
        "pH": [7.1, 7.4, 6.9, 7.0],
        "Turbidez (UNT)": [35, 12, 60, 48],
        "P total (mg/L)": [0.04, 0.03, 0.12, 0.15],
        "Nitrato (mg/L)": [0.5, 0.4, 1.2, 1.5],
    })
    return exemplo.to_csv(index=False).encode("utf-8")


# =========================================================================== tela

def renderizar() -> None:
    st.markdown(
        "A mesma análise da dissertação, **para qualquer corpo hídrico**: rio, reservatório, "
        "estuário ou mar. Envie um CSV de monitoramento (uma amostra por linha, um parâmetro "
        "por coluna), escolha os parâmetros e a classe da **CONAMA 357/2005**. O app faz a "
        "ACP, agrupa as amostras parecidas e aponta o que está fora do limite."
    )

    c1, c2 = st.columns([3, 1])
    escolha = c1.selectbox("Dados", list(EXEMPLOS), index=1)
    c2.download_button("Baixar modelo de CSV", _modelo_csv(), file_name="modelo_monitoramento.csv",
                       mime="text/csv")
    origem = EXEMPLOS[escolha]
    arquivo = None
    if origem is None:
        arquivo = st.file_uploader(
            "Arquivo CSV (separador vírgula ou ponto e vírgula; decimal ponto ou vírgula)",
            type="csv", key="csv_generico")
    if origem == "estuario":
        st.warning("**Dados simulados.** Este exemplo não representa nenhum corpo d'água real: "
                   "serve só para mostrar o funcionamento em água salobra e salina.")
    if origem == "tucurui":
        st.info("Matriz da dissertação já autoescalada (sem unidades). Serve para mostrar que o "
                "modo genérico reproduz o resultado original. Para a CONAMA, use o exemplo 2.")

    try:
        df = _carregar(origem, arquivo)
    except Exception as erro:  # noqa: BLE001 - mostrar qualquer erro de leitura ao usuário
        st.error(f"Não foi possível ler o arquivo: {erro}")
        return
    if df is None:
        st.info("Envie um CSV ou escolha um exemplo.")
        return

    chave = f"{escolha}_{len(df)}_{'|'.join(df.columns)}"
    with st.expander(f"Ver dados ({len(df)} linhas × {len(df.columns)} colunas)"):
        st.dataframe(df, hide_index=True)

    # ------------------------------------------------------------------ configuração
    st.subheader("1 · Configurar a análise")
    numericas = g.colunas_numericas(df)
    sugeridos = g.sugerir_parametros(df)
    rotulos_sug = g.sugerir_rotulo(df)
    a1, a2 = st.columns(2)
    parametros = a1.multiselect("Parâmetros da análise", numericas, default=sugeridos,
                                key=f"par_{chave}")
    padrao_rotulo = (rotulos_sug[:1] if rotulos_sug and df[rotulos_sug[0]].is_unique
                     else rotulos_sug[:2])
    rotulo = a2.multiselect("Identificação da amostra (nome nos gráficos)", list(df.columns),
                            default=padrao_rotulo, key=f"rot_{chave}")
    b1, b2 = st.columns(2)
    opcoes_cor = ["Grupo"] + [c for c in rotulos_sug if df[c].nunique() <= 20]
    cor_por = b1.selectbox("Colorir o biplot por", opcoes_cor, key=f"cor_{chave}")
    faltantes = b2.radio("Valores vazios", ["remover", "mediana"], horizontal=True,
                         format_func=lambda x: {"remover": "retirar a amostra",
                                                "mediana": "preencher com a mediana"}[x],
                         key=f"falt_{chave}")

    if len(parametros) < 2:
        st.info("Escolha pelo menos 2 parâmetros.")
        return
    try:
        previa = g.analisar(df, parametros, rotulo=rotulo, faltantes=faltantes)
        maximo = int(min(8, len(previa.z) - 1))
        k = st.slider("Número de perfis de qualidade (grupos)", 2, maximo, int(min(previa.n_sugerido, maximo)),
                      key=f"k_{chave}",
                      help="Valor inicial = maior salto de distância no dendrograma. "
                           "Ajuste conforme o conhecimento do local.")
        r = g.analisar(df, parametros, rotulo=rotulo, faltantes=faltantes, n_grupos=k)
    except ValueError as erro:
        st.error(str(erro))
        return
    for aviso in r.removidas:
        st.warning(aviso)

    # ------------------------------------------------------------------ CONAMA (configuração)
    st.subheader("2 · Legislação de referência")
    e1, e2, e3 = st.columns(3)
    ambiente = e1.selectbox("Tipo de água", list(g.AMBIENTES), format_func=g.AMBIENTES.get,
                            index=1 if origem == "estuario" else 0, key=f"amb_{chave}")
    classe = e2.selectbox("Classe (CONAMA 357/2005)", g.CLASSES[ambiente],
                          index=0 if ambiente != "doce" else 1,
                          format_func=lambda c: f"Classe {c}", key=f"cla_{chave}_{ambiente}")
    tipo_p = "lentico"
    if ambiente == "doce":
        tipo_p = e3.selectbox("Ambiente (para fósforo total)", list(g.TIPOS_FOSFORO),
                              format_func=g.TIPOS_FOSFORO.get, key=f"tp_{chave}")

    nomes_param = {k_: f"{k_} · {v['nome']}" for k_, v in g.PARAMETROS_CONAMA.items()}
    inverso = {v: k_ for k_, v in nomes_param.items()}
    linhas = []
    for c in numericas:
        p = g.sugerir_conama(c)
        linhas.append({"Coluna": c, "Parâmetro CONAMA": nomes_param[p] if p else SEM_CONAMA,
                       "Unidade dos dados": g.sugerir_unidade(c, p)})
    with st.expander("Conferir como cada coluna foi reconhecida", expanded=origem is None):
        st.markdown("O sistema reconhece o parâmetro e a unidade pelo nome da coluna. "
                    "Corrija se precisar; µg/L e mg/L são convertidos automaticamente.")
        mapa_tab = st.data_editor(
            pd.DataFrame(linhas), hide_index=True, key=f"map_{chave}", disabled=["Coluna"],
            column_config={
                "Parâmetro CONAMA": st.column_config.SelectboxColumn(
                    options=[SEM_CONAMA] + list(nomes_param.values()), required=True),
                "Unidade dos dados": st.column_config.SelectboxColumn(options=UNIDADES_OPCOES),
            })
    mapeamento = {lin["Coluna"]: (inverso.get(lin["Parâmetro CONAMA"]),
                                  lin["Unidade dos dados"] or "")
                  for _, lin in mapa_tab.iterrows() if lin["Parâmetro CONAMA"] != SEM_CONAMA}
    if origem == "tucurui":
        mapeamento = {}  # dados autoescalados: não há unidade para comparar com a lei
    coluna_ph = next((c for c, (p_, _) in mapeamento.items() if p_ == "pH"), None)

    # ------------------------------------------------------------------ painel do gestor
    ind = g.indicadores(r, mapeamento, ambiente, classe, tipo_fosforo=tipo_p, coluna_ph=coluna_ph)
    st.subheader("3 · Painel do gestor")
    st.caption(f"{g.AMBIENTES[ambiente]} · Classe {classe} · {ind.n_amostras} amostras · "
               f"{ind.n_parametros} parâmetros analisados")
    if origem == "tucurui":
        st.info("Este exemplo está autoescalado (sem unidades), então não há comparação com a "
                "CONAMA. Para ver o painel completo, use o exemplo 2 ou 3.")

    kpi = st.columns(4)
    if ind.pct_fora is not None:
        kpi[0].metric("Amostras fora do limite", f"{ind.pct_fora:.0f}%",
                    help="% de amostras com pelo menos um parâmetro fora do limite. "
                         "Em todo o painel, quanto maior a porcentagem, pior.")
        kpi[1].metric("Parâmetros com problema", f"{ind.n_parametros_fora} de {ind.n_comparados}",
                    help="Parâmetros com ao menos uma amostra fora do limite")
    else:
        kpi[0].metric("Amostras fora do limite", "—")
        kpi[1].metric("Parâmetros com problema", "—")
    if ind.por_local is not None and len(ind.por_local) and ind.pct_fora is not None:
        pior = ind.por_local.iloc[0]
        kpi[2].metric("Local mais crítico", str(pior["Local"]),
                    f"{pior['% não conforme']:.0f}% fora do limite", delta_color="inverse")
    else:
        kpi[2].metric("Local mais crítico", "—")
    if ind.tendencia:
        t = ind.tendencia
        kpi[3].metric("Tendência", t["direcao"].capitalize(),
                    f"fora do limite: {t['fora_antes']:.0f}% → {t['fora_depois']:.0f}% "
                    f"({t['antes']} → {t['depois']})", delta_color="off")
    else:
        kpi[3].metric("Tendência", "—")

    st.markdown("**Leitura rápida**")
    for frase in g.frases_gestor(ind):
        st.markdown(f"- {frase}")

    c1, c2 = st.columns(2)
    with c1:
        if ind.por_local is not None and ind.pct_fora is not None:
            st.markdown("**Situação por local**")
            cores = {nome: cor for _, nome, cor in g.SEMAFORO}
            st.dataframe(ind.por_local.style.map(
                lambda v: f"color: {cores.get(v, 'inherit')}; font-weight: 600"
                if v in cores else "", subset=["Situação"]), hide_index=True)
    with c2:
        if len(ind.criticos):
            st.markdown("**Parâmetros que mais saem do limite**")
            fig = px.bar(ind.criticos.sort_values("% fora"), x="% fora", y="Parâmetro",
                         orientation="h", text="% fora", range_x=[0, 100])
            fig.update_traces(marker_color=PALETA[1], texttemplate="%{text:.0f}%")
            fig.update_layout(height=60 + 42 * len(ind.criticos), yaxis_title="",
                              xaxis_title="% das amostras", margin=dict(t=10, l=10, r=10, b=10))
            st.plotly_chart(fig)

    st.markdown("**Perfis de qualidade encontrados** (amostras parecidas entre si)")
    st.dataframe(ind.perfis, hide_index=True)
    st.caption("Semáforo: até 10% das amostras fora do limite = Adequado; até 30% = Atenção; "
               "acima de 30% = Crítico. É um critério de triagem deste sistema, ajustável; "
               "não faz parte da CONAMA.")

    # ------------------------------------------------------------------ detalhes técnicos
    st.subheader("4 · Detalhes técnicos")
    with st.expander("ACP, agrupamento e gráficos estatísticos"):
        n_k = max(r.acp.n_kaiser, 1)
        m = st.columns(3)
        m[0].metric("Variância explicada", f"{r.acp.variancia[:n_k].sum():.1f}%",
                    f"{n_k} componente(s) · Kaiser", delta_color="off")
        m[1].metric("Grupos", r.n_grupos, f"sugerido: {r.n_sugerido}", delta_color="off")
        m[2].metric("Amostras usadas", len(r.z))

        cor = r.grupos if cor_por == "Grupo" else r.dados[cor_por]
        st.plotly_chart(fig_biplot(r, cor, cor_por))
        st.caption("Cada ponto é uma amostra; amostras próximas têm qualidade da água parecida. "
                   "As setas mostram para onde cada parâmetro aumenta.")
        d1, d2 = st.columns(2)
        with d1:
            st.markdown("**Quanto cada componente explica**")
            st.plotly_chart(fig_scree(r))
        with d2:
            st.markdown("**O que cada componente representa** (cargas ≥ 0,6 em módulo)")
            st.dataframe(g.resumo_componentes(r), hide_index=True)
        st.markdown("**Agrupamento hierárquico (Ward)**")
        st.plotly_chart(fig_dendrograma(r))
        st.markdown("**Perfil padronizado de cada grupo**")
        st.plotly_chart(fig_perfil(r))

    with st.expander("Comparação completa com a CONAMA 357/2005"):
        if mapeamento:
            resumo, fora = g.checar_conama(r.dados, mapeamento, ambiente, classe,
                                           tipo_fosforo=tipo_p, coluna_ph=coluna_ph,
                                           rotulos=r.rotulos)
            st.dataframe(resumo.astype({"Fora do limite": "Int64"}), hide_index=True)
            if len(fora):
                st.dataframe(fora, hide_index=True)
                st.download_button("Baixar amostras fora do limite (CSV)",
                                   fora.to_csv(index=False).encode("utf-8"),
                                   file_name="fora_do_limite_conama.csv", mime="text/csv")
            if ambiente == "doce" and "NAmon" in [p_ for p_, _ in mapeamento.values()] \
                    and not coluna_ph:
                st.caption("Sem coluna de pH: o nitrogênio amoniacal foi comparado com o "
                           "limite para pH ≤ 7,5.")
        else:
            st.info("Nenhuma coluna associada a um parâmetro da CONAMA.")
        for nota in g.NOTAS_CONAMA:
            st.caption(nota)

    saida = r.dados.copy()
    saida.insert(0, "perfil", r.grupos)
    for i in range(min(max(r.acp.n_kaiser, 1), r.acp.escores.shape[1])):
        saida[f"CP{i + 1}"] = r.acp.escores[:, i].round(3)
    st.download_button("Baixar amostras com perfil e escores (CSV)",
                       saida.to_csv(index=False).encode("utf-8"),
                       file_name="resultado_analise.csv", mime="text/csv")
