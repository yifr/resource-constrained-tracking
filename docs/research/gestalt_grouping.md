# Other Gestalt grouping principles: human data and how they fit a facility-location model

Research notes for the final project (written 2026-12-06). The project's model is uncapacitated
facility location (UFL): min sum_ij c_ij x_ij + lambda sum_j y_j, where each object is explained by
a representative and lambda is a price per group.

**How sure I am of each claim.** Bibliographic facts and the main findings below were checked
against the sources listed at the end. The most useful one is the Wagemans et al. (2012)
*Psychological Bulletin* review, which is free on PMC. Facts I could **not** check against a
primary source are marked (unverified). Before quoting a number in the write-up, read it off the
original paper's figure or table. In particular, I could not get the slope of the
Kubovy–Holcombe–Wagemans (1998) attraction function as a number. The 1998 PDF on LIRIAS is a scan
with no text layer.

---

## 1. Per-principle summary

| Principle | Best quantitative human data | Form of data / availability | How it enters an optimization model |
|---|---|---|---|
| **Proximity (static dot lattices)** | Kubovy & Wagemans 1995; Kubovy, Holcombe & Wagemans 1998 (KHW98). Lattices shown for 300 ms; observers report one of 4 orientations. ln[p(v)/p(a)] is linear in the distance ratio \|v\|/\|a\| (the "attraction function"). The odds do not depend on lattice angle γ (the **pure distance law**). A power law fits as well as the exponential, and grouping is about scale-invariant. Organizations with ratio > ~1.5 are almost never seen. Oyama 1961: ratio of viewing times t_h/t_v = (d_h/d_v)^-α with **α ≈ 2.89**. Elder & Goldberg 2002 measured the same law in natural-image contour statistics: **α = 2.92**. | Data are in figures. The slope is per observer. I know of no public raw data (unverified). The Oyama and Elder–Goldberg exponents are printed in the Wagemans 2012 text. | UFL with c_ij = Euclidean distance or minimax-path ("largest hop") distance, **in units of the nearest-neighbour distance \|a\|**. Probabilities need a soft-min or Gibbs read-out (see §3). |
| **Proximity in random dot clusters** | Compton & Logan 1993 tested the CODE model (van Oeffelen & Vos 1982/83) against human judgments of how random dot patterns group. Froyen et al. (talk/2015): the model's estimates of the number of Gaussian dot clusters match human estimates. | Figures and tables. | CODE: each dot spreads activation, and the summed field is thresholded into groups. This is a kernel-density relative of clustering, not an optimization. The threshold plays a role like lambda. UFL or k-medoids fits directly here. |
| **Similarity (luminance/colour, shape, size)** | Kubovy & van den Berg 2008: rectangular lattices crossing aspect ratio with contrast difference, 300 ms, 4-alternative report. Indifference curves are **parallel in log-odds**, so proximity and similarity are **additive**. Hochberg & Silverstein 1956 equated brightness difference with distance; an additive model fit best on reanalysis. Rush 1937: "similarity ≈ 1.5 cm of proximity". Quinlan & Wilton 1998 put proximity and similarity in competition (mostly categorical outcomes). Elder & Goldberg 2002: in natural contours, proximity removes ~75% of the uncertainty in grouping decisions, and good continuation and similarity ~10% each. | Figures. Kubovy & van den Berg 2008 has a model fit. | c_ij = w_d·d_ij/\|a\| + Σ_f w_f·\|Δf_ij\|. A weighted sum gives about additive log-odds (checked below). For categorical features such as shape identity, correlation clustering (signed same/different affinities) or a large constant mismatch fits better than a metric. |
| **Good continuation / contour integration** | Field, Hayes & Hess 1993: Gabor paths among distractors (association field). Geisler et al. 2001: edge co-occurrence statistics in natural images predict contour detection. Elder & Goldberg 2002: ecological likelihoods. Feldman 1997/2001 ("Bayesian contour integration"): dot chains, probability of seeing one contour falls with turning angle (von Mises prior on turning angle). Claessens & Wagemans 2005 (P&P) and 2008 (JoV 8(7):33): Gabor and zigzag lattices. **Proximity and collinearity add to the prior log-odds of orientation**, which is the same additive log-odds structure as KHW98. | Figures. Claessens & Wagemans use the same lattice-odds paradigm, so this is the most directly modelable dataset. | Representatives are the wrong structure because contours are chains, not stars. Better fits: shortest path, minimum spanning tree (Zahn 1971), the Sha'ashua & Ullman 1988 saliency network (dynamic programming), or a TSP-like chain. Within our model, use the minimax-path cost over a graph whose edge weights add distance and turning angle (association-field weights). |
| **Closure** | Kovács & Julesz 1993: closed contours are much easier to detect than open ones. Tversky, Geisler & Perry 2004: the advantage is small once good continuation is controlled. Elder & Zucker 1993/94: shape discrimination depends strongly on closure. | Detection thresholds, in figures. | Cycle problems: Elder & Zucker 1996 compute closure as a shortest path; Wang et al. 2005 use ratio contour (minimum-ratio cycle). One UFL-style option: a group that forms a closed cycle gets a cheaper group price lambda. |
| **Symmetry** | Barlow & Reeves 1979: efficiency of detecting symmetry in noise. Machilsen, Pauwels & Wagemans 2009: symmetric closed shapes are easier to detect. van der Helm & Leeuwenberg 1996: goodness of a regularity W = E/n (holographic model) predicts detectability. | Thresholds and d'. | Symmetry is a matching problem (an assignment between mirror pairs). In facility location it can enter as a **transformation-aware cost**: c_ij = distance from i to the mirror image of j, so one half "explains" the other. Structural information theory (SIT) codes symmetry explicitly (minimum description length, MDL). |
| **Common region** | Palmer 1992. Beck & Palmer 2002 and Palmer & Beck 2007 used the repetition-discrimination task (RDT): RTs are faster when the target pair is grouped. | Reaction times, mostly comparing conditions, not parametric. | Change the metric: shrink c_ij within a region (or add a cannot-link across a boundary). Graph cuts or normalized cuts handle region boundaries naturally. |
| **Connectedness** | Palmer & Rock 1994: uniform connectedness, the limiting case of proximity. RDT data from Palmer & Beck 2007. Han, Humphreys & Chen 1999 (unverified detail). | Reaction times, condition comparisons. | Fits **minimax path** very naturally. A connecting line is a chain of ~0-length hops, so the largest hop is ~0. Elements joined by a line cost almost nothing to group. |

### Models that are literally optimization, clustering or MDL formulations
- **MDL / simplicity:** Leeuwenberg's structural information theory (SIT, 1971 onward); van der Helm 2000 (Psych. Bull., "Simplicity versus likelihood"); van Lier, van der Helm & Leeuwenberg 1994, which picks the interpretation with the lowest total complexity; Chater 1996 (Psych. Rev.), which shows MDL and Bayesian likelihood are equivalent. **Our UFL objective is a two-part code**: lambda = bits to declare a group and its representative, c_ij = bits to encode member i given representative j. That is a strong framing for the write-up.
- **Bayesian mixture estimation:** Froyen, Feldman & Singh 2015 (Psych. Rev.), Bayesian hierarchical grouping. It uses agglomerative Bayesian hierarchical clustering over dot clusters, contours and skeletons, and is the closest published relative of our two-level model. The Dirichlet-process or mixture prior on the number of groups plays the role of lambda.
- **Graph partitioning:** Zahn 1971, "Graph-theoretical methods for detecting and describing Gestalt clusters" (MST, single linkage, the same as our minimax-path cost). Shi & Malik 2000 (normalized cuts). Hofmann & Buhmann 1997 (pairwise clustering). Bansal, Blum & Chawla 2004 (correlation clustering).
- **Contours:** Sha'ashua & Ullman 1988 (saliency by dynamic programming); Elder & Zucker 1996 (shortest-path closure); Feldman & Singh 2006 (skeletons, MAP with a simplicity prior).
- **Cue combination as additive log-odds:** Kubovy & van den Berg 2008; Claessens & Wagemans 2008; Geisler et al. 2001; Elder & Goldberg 2002.

---

## 2. What our model predicts (question 3)

**Deterministic UFL predicts all-or-none grouping.** It always picks the lowest-cost organization,
so on a lattice it always picks the shortest vector a. To predict probabilities we need a read-out:

P(solution) ∝ exp(−Cost/T)

This can be a Gibbs (soft-min) distribution, or equivalently random-utility noise on costs, which
gives a logit. Under this read-out, ln odds = −ΔCost/T. For two strip organizations, ΔCost ≈
(number of non-representative members) × (|b| − |a|). So:

1. **The exponential attraction function comes out directly.** Log-odds are linear in the distance
   difference.
2. **The pure distance law (dependence on the ratio, not the difference) needs costs measured in
   units of |a|.** Equivalently, T and lambda scale with the nearest-neighbour distance (a
   scale-invariance assumption). This is one extra assumption, and KHW98 report about
   scale-invariant grouping.
3. **Minimax-path cost satisfies γ-invariance exactly.** Largest-hop distances on a lattice only
   take the values |a| and |b|. **Euclidean cost satisfies it approximately.** The diagonal vectors
   c and d leak in.
4. **A weighted-sum cost for proximity plus similarity gives roughly additive log-odds.** It is not
   exact, because the Gibbs normalizer couples the two. A max/minimax combination would not be
   additive, so Kubovy & van den Berg's additivity favours summing feature costs.

### Numerical check
Script: `/private/tmp/claude-501/s/554251773613/scratchpad/lattice_ufl.py`, copied in the appendix.
It computes the exact Gibbs distribution over **all** UFL solutions (2^16 facility sets ×
marginalized assignments) on a 4×4 lattice. Settings: T = 0.3, lambda = 1.5, |a| = 1. The
statistic is L = ln[P(b-neighbours co-grouped) / P(a-neighbours co-grouped)].

| \|b\|/\|a\| | 1.0 | 1.1 | 1.2 | 1.3 | 1.4 | 1.5 |
|---|---|---|---|---|---|---|
| Euclid, γ=90° | 0 | −0.20 | −0.43 | −0.68 | −0.94 | −1.22 |
| Euclid, γ=75° | 0 | −0.19 | −0.40 | −0.64 | −0.89 | −1.16 |
| Minimax, γ=75° and 90° (identical) | 0 | −0.15 | −0.35 | −0.61 | −0.90 | −1.23 |

- **Angle:** Euclidean cost depends on γ by only ~5%; minimax cost does not depend on it at all.
- **Shape:** L is nearly linear in |b|/|a| (fitted slope −2.36, RMSE 0.03). The fit is slightly
  better than a power law (RMSE 0.06). The slope is set by T and lambda, so its size is not a
  prediction; the shape of the curve is.
- **Scale:** With raw distances, L changes when the lattice is doubled (−0.43 → −1.34), which
  violates scale invariance. With costs in units of |a|, L does not change.
- **lambda:** lambda changes the slope (ratio 1.2: −0.63, −0.56, −0.43, −0.16 for
  lambda = 0.5, 1, 1.5, 3). It changes how strong grouping is, not the form of the law.
- **Additivity:** In this test, luminance alternates across columns, so similarity favours b. Adding
  similarity weight w shifts L by a nearly constant amount at every distance ratio (w = 0.4: +0.99
  at ratio 1.0, +0.89 at 1.5). That is about 10% interaction, so the result is near-additive.

**Caveats:** the 4×4 lattice has large edge effects. The co-grouping statistic is not KHW98's
4-alternative orientation report. T is a free parameter.

---

## 3. Recommended extension and future directions (question 4)

**One figure: a dot-lattice attraction function, model against humans.**
- **x-axis:** |b|/|a|. **y-axis:** ln[p(b)/p(a)].
- **Lines:** Gibbs-UFL on rectangular and oblique lattices (several γ), with costs in units of |a|.
  Fit only T to the human slope.
- **Human reference:** the KHW98 attraction function, read off their p. 89 figure (reproduced in
  Wagemans et al. 2012, Fig. 4). If time is short, use the Oyama power law with α = 2.89, plotting
  ln(p_b/p_a) = −2.89·ln(|b|/|a|) and noting that it comes from a viewing-time measure.
- **Predictions to show, not fit:** collapse across γ (the pure distance law) and parallel lines
  when similarity is added (Kubovy & van den Berg 2008).
- **Cost:** a few hours, since it reuses the existing UFL code. Use a 5×5 or larger lattice with a
  soft-min over strip organizations, or Gibbs sampling, instead of brute force.
- **Labeling:** let the axes and direct labels on each line carry the figure, with no title.

**Future directions paragraph (draft).** Proximity and similarity enter facility location directly
as a weighted sum of feature mismatches. Read out through a soft-min, that cost reproduces the
additive log-odds structure found in dot lattices. Other principles call for related but different
optimizations:
- **Good continuation and closure:** path and cycle problems (shortest path, MST, ratio contour),
  or a minimax-path cost whose edges include turning angle. Claessens & Wagemans's lattices would
  test these directly.
- **Connectedness and common region:** a change of metric. Connecting lines create zero-cost hops,
  and region boundaries create cannot-links.
- **Symmetry:** a transformation-aware cost in which one half of a figure explains the other.

The facility-location objective is a two-part MDL code (lambda for each group, c_ij for each
member), which links it to Leeuwenberg and van der Helm's simplicity principle. Its hierarchical
version is a deterministic relative of Froyen, Feldman & Singh's Bayesian hierarchical grouping.

---

## Sources (checked online 2026-12-06)
- Wagemans et al. 2012, Psych. Bull. 138:1172 — https://pmc.ncbi.nlm.nih.gov/articles/PMC3482144 (main source for the Oyama α, Elder & Goldberg, Kubovy & van den Berg, RDT)
- Kubovy, Holcombe & Wagemans 1998, Cog. Psych. 35:71 — https://uva.theopenscholar.com/michael-kubovy/publications/lawfulness-grouping-proximity-0
- Kubovy & van den Berg 2008, Psych. Rev. 115:131 — https://uva.theopenscholar.com/michael-kubovy/publications/whole-equal-sum-its-parts-probabilistic-model-grouping-proximity-and
- Froyen, Feldman & Singh 2015, Psych. Rev. — https://pmc.ncbi.nlm.nih.gov/articles/PMC4593740
- Compton & Logan 1993, P&P 53:403 — https://www.bohrium.com/paper-details/evaluating-a-computational-model-of-perceptual-grouping-by-proximity/811681970265260033-20603
- Claessens & Wagemans 2008, JoV 8(7):33 — https://data.zhenzhi.com/details/1/859934503
- Quinlan & Wilton 1998, Perception 27:417 — https://journals.sagepub.com/doi/10.1068/p270417

Cited from memory (check before citing): Oyama 1961 (Am. J. Psych.); Hochberg & Silverstein 1956;
Field, Hayes & Hess 1993; Geisler et al. 2001; Feldman 1997/2001; Kovács & Julesz 1993; Barlow &
Reeves 1979; Palmer 1992; Palmer & Rock 1994; Zahn 1971; Shi & Malik 2000; Sha'ashua & Ullman 1988;
Elder & Zucker 1996; Chater 1996; van der Helm 2000; van der Helm & Leeuwenberg 1996.

---

## Appendix: sanity-check script
```python
"""Exact Gibbs distribution over UFL solutions (facility set S + assignments) on a small dot lattice.
Z = sum_S exp(-lam|S|/T) prod_i sum_{j in S} exp(-c_ij/T).  Co-grouping P(i~k) = E_S[sum_j p_ij p_kj].
Reports L = ln(P_cogroup along b / P_cogroup along a)."""
import numpy as np, itertools, sys
from scipy.sparse.csgraph import minimum_spanning_tree

def lattice(nr, nc, ratio, gamma_deg):
    a = np.array([1.0, 0.0]); g = np.deg2rad(gamma_deg)
    b = ratio*np.array([np.cos(g), np.sin(g)])
    P = np.array([i*a + j*b for j in range(nr) for i in range(nc)])
    idx = lambda i, j: j*nc + i
    pa = [(idx(i,j), idx(i+1,j)) for j in range(nr) for i in range(nc-1)]
    pb = [(idx(i,j), idx(i,j+1)) for j in range(nr-1) for i in range(nc)]
    return P, pa, pb

def minimax(D):
    """minimax-path (largest hop) distance = max edge on MST path."""
    n = len(D); T = minimum_spanning_tree(D).toarray(); T = np.maximum(T, T.T)
    M = np.zeros_like(D)
    for s in range(n):
        seen = {s: 0.0}; stack = [s]
        while stack:
            u = stack.pop()
            for v in np.nonzero(T[u])[0]:
                if v not in seen:
                    seen[v] = max(seen[u], T[u, v]); stack.append(v)
        for v, m in seen.items(): M[s, v] = m
    return M

def gibbs_cogroup(C, lam, T, pairs_list):
    n = len(C); K = np.exp(-C/T)              # K[i,j]
    masks = np.array(list(itertools.product([0,1], repeat=n)), dtype=float)[1:]  # nonempty S
    out = [0.0]*len(pairs_list); Z = 0.0
    for chunk in np.array_split(masks, max(1, len(masks)//8192)):
        W = K[None,:,:]*chunk[:,None,:]        # (S, i, j)
        rowsum = W.sum(2)                      # (S, i)
        logw = -lam*chunk.sum(1)/T + np.log(rowsum).sum(1)
        w = np.exp(logw - 0.0); Z += w.sum()
        Pij = W/rowsum[:,:,None]
        for q, pairs in enumerate(pairs_list):
            co = np.mean([(Pij[:,i,:]*Pij[:,k,:]).sum(1) for i,k in pairs], axis=0)
            out[q] += (w*co).sum()
    return [o/Z for o in out]

def run(ratio, gamma, metric='euclid', scale=1.0, lam=1.5, T=0.3, nr=4, nc=4, lum=None, wsim=0.0):
    P, pa, pb = lattice(nr, nc, ratio, gamma); P = P*scale
    D = np.linalg.norm(P[:,None]-P[None], axis=2)
    if metric == 'minimax': D = minimax(D)
    C = D.copy()
    if lum is not None: C = C + wsim*np.abs(lum[:,None]-lum[None])
    Pa, Pb = gibbs_cogroup(C, lam, T, [pa, pb])
    return np.log(Pb/Pa)

if __name__ == '__main__':
    ratios = [1.0, 1.1, 1.2, 1.3, 1.4, 1.5]
    for metric in ['euclid', 'minimax']:
        print(f'\n== metric={metric}: L=ln(P_b/P_a) vs |b|/|a|, rows=gamma')
        for g in [60, 75, 90]:
            row = []
            for r in ratios:
                # skip lattices where c=b-a is shorter than b (not valid a<=b<=c ordering)
                c = np.linalg.norm(r*np.array([np.cos(np.deg2rad(g)), np.sin(np.deg2rad(g))]) - [1,0])
                row.append(run(r, g, metric) if c >= r - 1e-9 else np.nan)
            print(f'gamma={g:3d}', ' '.join(f'{x:7.3f}' for x in row))
    print('\n== scale invariance (raw distances, rect lattice, ratio 1.2): scale 1 vs 2:',
          run(1.2, 90), run(1.2, 90, scale=2.0))
    print('   with costs normalized by |a| (equivalently T,lam scaled with |a|):',
          run(1.2, 90), run(1.2, 90, scale=2.0, lam=3.0, T=0.6))
    print('\n== lambda dependence (rect, euclid), ratio 1.2:',
          [round(run(1.2, 90, lam=l), 3) for l in [0.5, 1.0, 1.5, 3.0]])
    # additivity: luminance alternates across columns -> a-rows heterogeneous, b-columns homogeneous
    nr, nc = 4, 4
    lum = np.array([i % 2 for j in range(nr) for i in range(nc)], float)
    print('\n== proximity x similarity (rect, euclid). rows: similarity weight; cols: |b|/|a|')
    tab = np.array([[run(r, 90, lum=lum, wsim=w) for r in ratios] for w in [0.0, 0.2, 0.4, 0.6]])
    print(np.round(tab, 3))
    print('row minus row0 (constant across columns => additive):'); print(np.round(tab - tab[0], 3))
```
