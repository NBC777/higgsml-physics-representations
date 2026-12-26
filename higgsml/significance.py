"""Significância com a forma inteira da saída do classificador e probabilidades na
escala física (mudança de prior). Funções puras: dependem só de predições e pesos.

Significância binada (Asimov)

Para cada bin i da saída: Z_i = sqrt(2[(s_i + b_i) ln(1 + s_i/b_i) - s_i]), e
Z = sqrt(sum_i Z_i^2) (bins independentes; sem sistemáticas). É a mesma aproximação
assintótica que dá origem ao AMS (Cowan et al. 2011), aplicada a um ajuste da forma
em vez de um único corte. Os limites dos bins são fixados em VALIDAÇÃO (iguais
rendimentos de sinal esperados por bin) e só depois aplicados à prova; bins com poucos
eventos de fundo simulados são fundidos para evitar significâncias espúrias.

Mudança de prior

Um classificador treinado com prevalência pi_tr estima p_tr(s|x). Pelo teorema de
Bayes, com a prevalência física pi_f (razão das somas de pesos):
    logit p_f(s|x) = logit p_tr(s|x) + logit(pi_f) - logit(pi_tr).
Não requer retreino. A razão de densidades estimada é
    Lambda(x) = p_s(x)/p_b(x) = odds_tr(x) * (1 - pi_tr)/pi_tr,
de modo que um corte no score é um corte em Lambda (Neyman–Pearson).
"""
from __future__ import annotations

import numpy as np

EPS = 1e-12


def asimov_z(s, b):
    s = np.asarray(s, float)
    b = np.asarray(b, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        z2 = 2.0 * ((s + b) * np.log1p(s / np.maximum(b, EPS)) - s)
    return np.sqrt(np.clip(np.where(b > 0, z2, 0.0), 0, None))


def binned_edges(score_val, y_val, w_val, n_bins=20, min_bkg_events=20):
    """Limites com rendimento de sinal igual por bin (em validação), fundindo bins
    adjacentes até que cada um contenha >= min_bkg_events eventos de fundo simulados."""
    sig = y_val == 1
    order = np.argsort(score_val[sig])
    cs = np.cumsum(w_val[sig][order]); cs /= cs[-1]
    qs = np.linspace(0, 1, n_bins + 1)[1:-1]
    inner = score_val[sig][order][np.searchsorted(cs, qs)]
    edges = np.unique(np.concatenate([[-np.inf], inner, [np.inf]]))
    # fusão a partir do bin mais alto (onde o fundo é escasso)
    bkg = score_val[~sig]
    while len(edges) > 2:
        counts = np.histogram(bkg, bins=edges)[0]
        bad = np.where(counts < min_bkg_events)[0]
        if len(bad) == 0:
            break
        k = bad[-1]
        drop = k if k > 0 else 1          # remove o limite inferior do bin ruim
        edges = np.delete(edges, drop)
    return edges


def best_constrained_cut(score_val, y_val, w_val, n_grid=400, min_bkg_events=20):
    """Melhor corte único pela significância de Asimov em validação, restrito a cortes
    com >= min_bkg_events eventos de fundo simulados acima do limiar (mesma proteção
    usada nos bins). Comparação justa com a significância binada."""
    from .metrics import selected_yields, threshold_grid
    grid = threshold_grid(score_val, n_grid)
    s, b = selected_yields(score_val, y_val, w_val, grid)
    nb = np.searchsorted(np.sort(score_val[y_val == 0]), grid, side="right")
    n_above = (y_val == 0).sum() - nb
    z = np.where(n_above >= min_bkg_events, asimov_z(s, b), -1.0)
    return float(grid[int(np.argmax(z))])


def add_cut_edge(edges, thr, score_val, y_val, min_bkg_events=20):
    """Inclui o limiar do corte ótimo como limite de bin. Bins vizinhos que fiquem com
    menos fundo que o mínimo são fundidos, sem nunca remover o limiar. Com bins
    aninhados, Z_binada >= Z_Asimov(corte) >= AMS(corte): dividir um bin nunca reduz
    a divergência de Kullback–Leibler de Poisson (Z^2/2)."""
    e = np.unique(np.concatenate([edges, [thr]]))
    bkg = score_val[y_val == 0]
    if (bkg > thr).sum() < min_bkg_events or (bkg <= thr).sum() < min_bkg_events:
        return edges
    while True:
        counts = np.histogram(bkg, bins=e)[0]
        bad = np.where(counts < min_bkg_events)[0]
        if len(bad) == 0:
            return e
        k = bad[0]
        lo, hi = k, k + 1                     # índices dos limites do bin ruim
        # remove o limite que não é o limiar nem +-inf; prefere o lado mais distante do corte
        cand = [i for i in (lo, hi) if np.isfinite(e[i]) and e[i] != thr]
        if not cand:
            return edges
        drop = max(cand, key=lambda i: abs(e[i] - thr))
        e = np.delete(e, drop)


def cut_significance(thr, score, y, w):
    """Significância de Asimov de um único corte (contagem acima do limiar): só a região
    selecionada entra, como num experimento de contagem. Z_binada (com o limiar entre
    os limites) >= este valor, porque os bins refinam {abaixo, acima} e o bin de baixo
    só soma termos não negativos. Usa score >= thr, a mesma convenção dos bins de
    np.histogram ([a, b)), para que o aninhamento seja exato mesmo com empates no limiar."""
    sel = score >= thr
    return float(asimov_z(w[sel & (y == 1)].sum(), w[sel & (y == 0)].sum()))


def binned_significance(edges, score, y, w, protect=None):
    """Z = sqrt(sum_i Z_i^2). Um bin sem fundo no conjunto avaliado (possível na prova ou
    num remuestreo, embora os bins tenham fundo suficiente em validação) teria Z_i
    indefinido; ele é fundido com um vizinho, sem nunca remover `protect` (o limiar do
    corte único) nem +-inf. Assim os bins continuam a refinar {abaixo, acima do corte} e
    Z_binada >= Z_corte vale também nesses casos."""
    e = np.asarray(edges, float)
    while True:
        s = np.histogram(score[y == 1], bins=e, weights=w[y == 1])[0]
        b = np.histogram(score[y == 0], bins=e, weights=w[y == 0])[0]
        empty = np.where(b <= 0)[0]
        if len(empty) == 0 or len(e) <= 2:
            break
        k = empty[0]
        cand = [i for i in (k, k + 1) if np.isfinite(e[i]) and (protect is None or e[i] != protect)]
        if not cand:
            break
        e = np.delete(e, cand[0])
    z = asimov_z(s, b)
    return float(np.sqrt(np.sum(z ** 2))), s, b


#  mudança de prior
def logit(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p) - np.log1p(-p)


def prior_shift(p_train, pi_train, pi_phys):
    z = logit(p_train) + logit(pi_phys) - logit(pi_train)
    return 1.0 / (1.0 + np.exp(-z))


def density_ratio(p_train, pi_train):
    """Lambda(x) = p_s(x)/p_b(x) estimada a partir do score."""
    p = np.clip(p_train, 1e-12, 1 - 1e-12)
    return p / (1 - p) * (1 - pi_train) / pi_train


def yield_closure(p_phys, y, w, selected=None):
    """Razão entre o rendimento de sinal previsto (sum w*p) e o observado (sum w*y).
    ~1 indica probabilidades físicas corretas; é mais informativa que um ECE quando a
    prevalência física é ~1e-3."""
    m = np.ones(len(y), bool) if selected is None else selected
    return float((w[m] * p_phys[m]).sum() / max((w[m] * (y[m] == 1)).sum(), EPS))


def weighted_reliability(p, y, w, n_bins=20, pmin=1e-6):
    """Confiabilidade com pesos, em bins logarítmicos de p (as probabilidades físicas
    são ~1e-3). Devolve linhas (p_médio, fração de sinal ponderada, peso do bin) e ECE_w."""
    edges = np.concatenate([[0], np.logspace(np.log10(pmin), 0, n_bins)])
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, len(edges) - 2)
    rows, ece, W = [], 0.0, w.sum()
    for k in range(len(edges) - 1):
        m = idx == k
        if m.sum() < 5:
            continue
        wk = w[m].sum()
        pk = np.average(p[m], weights=w[m])
        fk = w[m & (y == 1)].sum() / wk
        rows.append((pk, fk, wk / W, int(m.sum())))
        ece += wk / W * abs(pk - fk)
    return np.array(rows), float(ece)
