"""Passo 6 do artigo: diagnóstico da ACP e do agrupamento (versão D; versão A para comparar).

  1. Adequação da amostra: KMO (Kaiser-Meyer-Olkin) geral e por parâmetro; teste de esfericidade de Bartlett.
  2. Número de componentes: critério de Kaiser × análise paralela de Horn (5000 matrizes aleatórias).
  3. Transformação: ACP com log10 dos parâmetros assimétricos; congruência de Tucker com a ACP original.
  4. Estabilidade por bootstrap (2000 reamostragens das linhas):
       - intervalo de 95% dos autovalores e das cargas (sinal alinhado à solução original);
       - congruência de Tucker de cada componente com a solução original;
       - estabilidade dos grupos de Ward: Jaccard médio de cada grupo (Hennig, 2007) e ARI.
  5. Silhueta média dos 3 grupos.

Saídas em resultados/artigo/diagnostico_*.csv
"""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import fcluster, linkage

from comum import PARAMETROS, RESULTADOS, rand_ajustado, versoes

RNG = np.random.default_rng(2026)
N_BOOT = 2000
K = 4  # componentes retidos


def preparar(m: pd.DataFrame, parametros=None) -> pd.DataFrame:
    parametros = parametros or PARAMETROS
    return m[parametros].fillna(m[parametros].median())


def padronizar(x: np.ndarray) -> np.ndarray:
    return (x - x.mean(0)) / x.std(0, ddof=1)


def acp(x: np.ndarray):
    r = np.corrcoef(x, rowvar=False)
    val, vet = np.linalg.eigh(r)
    ordem = np.argsort(val)[::-1]
    val, vet = val[ordem], vet[:, ordem]
    cargas = vet * np.sqrt(np.clip(val, 0, None))
    return val, cargas, r


def kmo(r: np.ndarray):
    inv = np.linalg.inv(r)
    parcial = -inv / np.sqrt(np.outer(np.diag(inv), np.diag(inv)))
    np.fill_diagonal(parcial, 0)
    r0 = r.copy()
    np.fill_diagonal(r0, 0)
    r2, p2 = (r0 ** 2), (parcial ** 2)
    geral = r2.sum() / (r2.sum() + p2.sum())
    por_var = r2.sum(0) / (r2.sum(0) + p2.sum(0))
    return geral, por_var


def bartlett(r: np.ndarray, n: int):
    p = r.shape[0]
    estat = -(n - 1 - (2 * p + 5) / 6) * np.log(np.linalg.det(r))
    gl = p * (p - 1) / 2
    return estat, gl, stats.chi2.sf(estat, gl)


def paralela(n: int, p: int, reps: int = 5000):
    sims = np.empty((reps, p))
    for i in range(reps):
        sims[i] = np.sort(np.linalg.eigvalsh(np.corrcoef(RNG.standard_normal((n, p)), rowvar=False)))[::-1]
    return sims.mean(0), np.percentile(sims, 95, axis=0)


def tucker(a: np.ndarray, b: np.ndarray) -> float:
    return float(abs(a @ b) / np.sqrt((a @ a) * (b @ b)))


def alinhar(ref: np.ndarray, nova: np.ndarray) -> np.ndarray:
    """Ordena e ajusta o sinal dos componentes de 'nova' para casar com 'ref' (máxima congruência)."""
    saida = np.empty_like(ref)
    livres = list(range(nova.shape[1]))
    for j in range(ref.shape[1]):
        cong = [tucker(ref[:, j], nova[:, c]) for c in livres]
        c = livres.pop(int(np.argmax(cong)))
        v = nova[:, c]
        saida[:, j] = v if ref[:, j] @ v >= 0 else -v
    return saida


def ward(x: np.ndarray, k: int = 3) -> np.ndarray:
    return fcluster(linkage(padronizar(x), method="ward", metric="euclidean"), k, "maxclust")


def silhueta(x: np.ndarray, g: np.ndarray) -> float:
    z = padronizar(x)
    d = np.sqrt(((z[:, None, :] - z[None, :, :]) ** 2).sum(-1))
    s = []
    for i in range(len(z)):
        mesmo = (g == g[i]) & (np.arange(len(z)) != i)
        a = d[i, mesmo].mean() if mesmo.any() else 0
        b = min(d[i, g == h].mean() for h in set(g) if h != g[i])
        s.append((b - a) / max(a, b))
    return float(np.mean(s))


def diagnosticar(nome: str, m: pd.DataFrame, parametros=None) -> dict:
    parametros = parametros or PARAMETROS
    x = preparar(m, parametros).to_numpy(float)
    n, p = x.shape
    z = padronizar(x)
    val, cargas, r = acp(z)
    k_geral, k_var = kmo(r)
    b_est, b_gl, b_p = bartlett(r, n)
    media_par, p95_par = paralela(n, p)
    n_paralela = int(np.argmax(val <= p95_par)) if (val <= p95_par).any() else p

    # transformação log10 nos parâmetros com assimetria > 1 (todos positivos)
    assim = stats.skew(x, axis=0)
    xl = x.copy()
    for j in np.where(np.abs(assim) > 1)[0]:
        xl[:, j] = np.log10(x[:, j] - min(0, x[:, j].min()) + 1e-6 + (x[:, j] <= 0).any())
    val_l, cargas_l, _ = acp(padronizar(xl))
    cargas_l = alinhar(cargas[:, :K], cargas_l[:, :K])
    tucker_log = [tucker(cargas[:, j], cargas_l[:, j]) for j in range(K)]

    # bootstrap
    grupos = ward(x)
    vals_b, cargas_b, cong_b, ari_b = [], [], [], []
    jacc = {g: [] for g in np.unique(grupos)}
    for _ in range(N_BOOT):
        idx = RNG.integers(0, n, n)
        if len(np.unique(idx)) < 6:
            continue
        xb = x[idx]
        if (xb.std(0, ddof=1) == 0).any():
            continue
        vb, cb, _ = acp(padronizar(xb))
        cb = alinhar(cargas[:, :K], cb[:, :K])
        vals_b.append(vb[:K])
        cargas_b.append(cb)
        cong_b.append([tucker(cargas[:, j], cb[:, j]) for j in range(K)])
        gb = ward(xb)
        unicos = np.unique(idx)
        # rótulos da reamostra para cada amostra original presente (primeira ocorrência)
        prim = {i: gb[np.where(idx == i)[0][0]] for i in unicos}
        orig = grupos[unicos]
        boot = np.array([prim[i] for i in unicos])
        ari_b.append(rand_ajustado(orig, boot))
        for g in jacc:
            a = set(unicos[orig == g])
            if not a:
                continue
            jacc[g].append(max(len(a & set(unicos[boot == h])) / len(a | set(unicos[boot == h]))
                               for h in np.unique(boot)))
    vals_b, cargas_b, cong_b = map(np.array, (vals_b, cargas_b, cong_b))

    # tabelas
    tab_carga = pd.DataFrame(index=parametros)
    for j in range(K):
        tab_carga[f"CP{j + 1}"] = cargas[:, j].round(2)
        lo, hi = np.percentile(cargas_b[:, :, j], [2.5, 97.5], axis=0)
        tab_carga[f"CP{j + 1}_IC95"] = [f"[{a:.2f}; {b:.2f}]" for a, b in zip(lo, hi)]
    tab_carga["KMO_parametro"] = k_var.round(2)
    tab_carga["assimetria"] = assim.round(2)
    tab_carga.to_csv(RESULTADOS / f"diagnostico_cargas_{nome}.csv")

    resumo = {
        "versao": nome, "n": n, "p": p, "n_por_parametro": round(n / p, 2),
        "KMO": round(k_geral, 2), "bartlett_qui2": round(b_est, 1), "bartlett_gl": int(b_gl),
        "bartlett_p": f"{b_p:.1e}",
        "componentes_kaiser": int((val > 1).sum()), "componentes_paralela": n_paralela,
        **{f"autovalor_{j + 1}": round(val[j], 2) for j in range(K)},
        **{f"limiar_paralela_{j + 1}": round(p95_par[j], 2) for j in range(K)},
        **{f"autovalor_{j + 1}_IC95": "[{:.2f}; {:.2f}]".format(*np.percentile(vals_b[:, j], [2.5, 97.5]))
           for j in range(K)},
        **{f"tucker_boot_CP{j + 1}_mediana": round(float(np.median(cong_b[:, j])), 2) for j in range(K)},
        **{f"tucker_boot_CP{j + 1}_pct_ge_085": round(100 * float((cong_b[:, j] >= 0.85).mean()), 1)
           for j in range(K)},
        **{f"tucker_log_CP{j + 1}": round(tucker_log[j], 2) for j in range(K)},
        "componentes_kaiser_log": int((val_l > 1).sum()),
        "ari_boot_mediana": round(float(np.median(ari_b)), 2),
        **{f"jaccard_grupo{g}": round(float(np.mean(v)), 2) for g, v in jacc.items()},
        "silhueta": round(silhueta(x, grupos), 2),
        "reamostras_validas": len(vals_b),
    }
    return resumo


def main() -> None:
    v = versoes()
    linhas = [diagnosticar(nome, v[nome]) for nome in ["D", "A"]]
    tab = pd.DataFrame(linhas).set_index("versao").T
    tab.to_csv(RESULTADOS / "diagnostico_acp.csv")
    print(tab.to_string())
    print("\nCargas da versão D com IC de 95% (bootstrap):")
    print(pd.read_csv(RESULTADOS / "diagnostico_cargas_D.csv", index_col=0).to_string())


if __name__ == "__main__":
    main()
