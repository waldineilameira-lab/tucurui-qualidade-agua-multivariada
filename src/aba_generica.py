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
        k = st.slider("Número de grupos", 2, maximo, int(min(previa.n_sugerido, maximo)),
                      key=f"k_{chave}",
                      help="Valor inicial = maior salto de distância no dendrograma. "
                           "Ajuste conforme o conhecimento do local.")
        r = g.analisar(df, parametros, rotulo=rotulo, faltantes=faltantes, n_grupos=k)
    except ValueError as erro:
        st.error(str(erro))
        return
    for aviso in r.removidas:
        st.warning(aviso)

    # ------------------------------------------------------------------ resultados
    st.subheader("2 · Resultado")
    n_k = max(r.acp.n_kaiser, 1)
    m = st.columns(4)
    m[0].metric("Amostras", len(r.z))
    m[1].metric("Parâmetros", len(r.parametros))
    m[2].metric("Variância explicada", f"{r.acp.variancia[:n_k].sum():.1f}%",
                f"{n_k} componente(s) · Kaiser", delta_color="off")
    m[3].metric("Grupos", r.n_grupos, f"sugerido: {r.n_sugerido}", delta_color="off")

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

    st.markdown("**O que caracteriza cada grupo** (média padronizada: azul = abaixo da média "
                "geral, vermelho = acima)")
    st.plotly_chart(fig_perfil(r))
    descricoes = g.descrever_grupos(r)
    tabela_grupos = pd.DataFrame({"Grupo": r.grupos, "Amostra": r.rotulos})
    for grupo, frase in descricoes.items():
        membros = tabela_grupos.loc[tabela_grupos["Grupo"] == grupo, "Amostra"].tolist()
        lista = ", ".join(membros[:8]) + (f" e mais {len(membros) - 8}" if len(membros) > 8 else "")
        st.markdown(f"- **{grupo}** · {frase}  \n  <small>{lista}</small>",
                    unsafe_allow_html=True)

    saida = r.dados.copy()
    saida.insert(0, "grupo", r.grupos)
    for i in range(min(n_k, r.acp.escores.shape[1])):
        saida[f"CP{i + 1}"] = r.acp.escores[:, i].round(3)
    st.download_button("Baixar amostras com grupo e escores (CSV)",
                       saida.to_csv(index=False).encode("utf-8"),
                       file_name="resultado_analise.csv", mime="text/csv")

    # ------------------------------------------------------------------ CONAMA
    st.subheader("3 · Comparar com a CONAMA 357/2005")
    e1, e2, e3 = st.columns(3)
    ambiente = e1.selectbox("Tipo de água", list(g.AMBIENTES), format_func=g.AMBIENTES.get,
                            index=1 if origem == "estuario" else 0, key=f"amb_{chave}")
    classe = e2.selectbox("Classe", g.CLASSES[ambiente], index=0 if ambiente != "doce" else 1,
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
    st.markdown("Confira a qual parâmetro da resolução cada coluna corresponde e em que "
                "unidade ela está. O app converte µg/L ↔ mg/L.")
    mapa_tab = st.data_editor(
        pd.DataFrame(linhas), hide_index=True, key=f"map_{chave}",
        disabled=["Coluna"],
        column_config={
            "Parâmetro CONAMA": st.column_config.SelectboxColumn(
                options=[SEM_CONAMA] + list(nomes_param.values()), required=True),
            "Unidade dos dados": st.column_config.SelectboxColumn(options=UNIDADES_OPCOES),
        })
    mapeamento = {lin["Coluna"]: (inverso.get(lin["Parâmetro CONAMA"]),
                                  lin["Unidade dos dados"] or "")
                  for _, lin in mapa_tab.iterrows() if lin["Parâmetro CONAMA"] != SEM_CONAMA}
    coluna_ph = next((c for c, (p, _) in mapeamento.items() if p == "pH"), None)

    if not mapeamento:
        st.info("Nenhuma coluna associada a um parâmetro da CONAMA.")
        return
    if origem == "tucurui":
        st.info("Os dados deste exemplo estão autoescalados (sem unidade): a comparação com a "
                "CONAMA não faz sentido aqui. Use o exemplo 2.")
        return

    resumo, fora = g.checar_conama(r.dados, mapeamento, ambiente, classe,
                                   tipo_fosforo=tipo_p, coluna_ph=coluna_ph, rotulos=r.rotulos)
    n_fora = int(pd.to_numeric(resumo["Fora do limite"], errors="coerce").fillna(0).gt(0).sum())
    titulo = f"{g.AMBIENTES[ambiente]} · Classe {classe}"
    if n_fora:
        st.error(f"**{titulo}:** {n_fora} parâmetro(s) com amostras fora do limite.")
    else:
        st.success(f"**{titulo}:** nenhuma amostra fora dos limites nos parâmetros comparados.")
    if ambiente == "doce" and "NAmon" in [p for p, _ in mapeamento.values()] and not coluna_ph:
        st.caption("Sem coluna de pH: o nitrogênio amoniacal foi comparado com o limite "
                   "para pH ≤ 7,5.")

    st.dataframe(resumo.astype({"Fora do limite": "Int64"}), hide_index=True)
    if len(fora):
        with st.expander(f"Amostras fora do limite ({len(fora)})"):
            st.dataframe(fora, hide_index=True)
            st.download_button("Baixar lista (CSV)", fora.to_csv(index=False).encode("utf-8"),
                               file_name="fora_do_limite_conama.csv", mime="text/csv")
    for nota in g.NOTAS_CONAMA:
        st.caption(nota)
