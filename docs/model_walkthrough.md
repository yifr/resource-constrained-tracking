# Motion-structure perception as sparse covariance decomposition: a walkthrough

For the 15.C57 final project. It covers the human data (Yang, Bill, Drugowitsch & Gershman 2021, *Sci. Rep.* 11:3714), our optimization model, and the results so far. Paths are relative to the project root. `ext/` is short for `external/motion-structure-identification/`.

Every number below was checked against code or data. The data were read from `data/yang2021/*.json` and `output/`, never from the `.dat` pickles. Statements marked **[unverified]** or **[interpretation]** are not settled by code or data.

---

## 1. Stimuli: three dots and five hidden motion sources

**What the viewer sees.** Three colored dots move on one circle of radius 1. Only their angles $\varphi_i(t)$ change. Each trial shows 0.5 s of stationary dots and then 4 s of motion at 50 fps, which gives 201 recorded frames (`config.py`: `delay`, `duration`; `stimuli/motion.py` l.72–88). Start angles are uniform at random (`stimuli/simulation.py` l.45).

**Dynamics.** There are five latent *motion sources*, each with velocity $\omega_m$. Each source velocity is an independent Ornstein–Uhlenbeck (OU) process:
$$d\omega_m = -\tfrac{1}{\tau}\,\omega_m\,dt + dW_m,\qquad \tau = 1.5\text{ s}$$
($\tau = 2/\text{volatility\_factor}$, volatility factor $4/3$). The dot velocities are a fixed linear mix of the sources, $\dot\varphi = L\,\omega$, with $L = C\,\mathrm{diag}(\lambda)$ (`stimuli/motion_structure.py` l.17–30, `build_F_φ`):

$$
C=\begin{pmatrix}1&1&1&0&0\\1&1&0&1&0\\1&0&0&0&1\end{pmatrix},\qquad
\lambda = \sqrt{4/3}\,(\lambda_G,\ \lambda_C,\ \lambda_I,\ \lambda_I,\ \lambda_M).
$$

The columns are the sources: global (all dots), cluster (dots 1 and 2), the individual sources of dots 1 and 2, and the "maverick" source of dot 3. The stationary velocity covariance is $\Sigma = \tfrac{\tau}{2} L L^\top = C\,\mathrm{diag}(\lambda_G^2,\lambda_C^2,\lambda_I^2,\lambda_I^2,\lambda_M^2)\,C^\top$, because the factor 4/3 cancels against $\tau/2 = 3/4$.

**Two knobs set the strengths.** The total is fixed at $\lambda_T = 2$. Two parameters control how it is split. The individual strength is $\lambda_I$. The global share of the shared motion is $\text{glo} = \lambda_G^2/(\lambda_G^2+\lambda_C^2)$. Then
$\lambda_G = \sqrt{\text{glo}\,(\lambda_T^2-\lambda_I^2)}$, $\lambda_C = \sqrt{\lambda_T^2-\lambda_G^2-\lambda_I^2}$ and $\lambda_M = \sqrt{\lambda_T^2-\lambda_G^2}$.
Every dot has velocity variance $\lambda_T^2 = 4$ in every condition, so speed alone carries no information. Only the correlations differ.

| Condition (`exp1.py`) | glo | $\lambda_I$ | $(\lambda_G,\lambda_C,\lambda_I,\lambda_M)$ | What it looks like |
|---|---|---|---|---|
| **I** independent | 1 | 2 | (0, 0, 2, 2) | Each dot wanders on its own |
| **G** global | 1 | 1/4 | (1.98, 0, 0.25, 0.25) | All three move almost rigidly together |
| **C** clustered | 0 | 1/4 | (0, 1.98, 0.25, 2) | Two dots move as a pair; the third is independent |
| **H** hierarchical | 3/4 | 1/4 | (1.72, 0.99, 0.25, 1.02) | All drift together, with the pair more tightly locked |

The stationary velocity correlation matrices below were computed with numpy from the formulas above. Dots 1 and 2 are the cluster pair.

| | I | G | C | H |
|---|---|---|---|---|
| $\rho_{12}$ (cluster pair) | 0 | 0.984 | 0.984 | 0.984 |
| $\rho_{13}=\rho_{23}$ | 0 | 0.984 | 0 | 0.738 |

C and H share the same tight pair. They differ only in whether the third dot is loosely coupled to it (0.74) or not coupled at all (0). G and H share a global component and differ only in whether one pair is *tighter* than the rest (0.984 vs 0.738 for the third dot).

**Exp 2 morph (C to H).** Here $\lambda_I = 1/4$ and glo takes the values 0, 0.20, 0.35, 0.55 and 0.75 (`config.py` `glo_exp2`; `exp2.py`). As glo rises, global variance replaces cluster variance one for one, so the pair correlation stays at 0.984. Meanwhile $\lambda_M$ shrinks so that the third dot keeps variance 4. The net effect is that only the third dot's coupling to the pair grows: $\rho_{13} = 0.984\cdot\text{glo}$, giving 0, 0.20, 0.35, 0.54 and 0.74. glo = 0 is exactly C and glo = 0.75 is exactly H.

**Dot permutations.** Each trial draws one of three cyclic permutations, `[[0,1,2],[1,2,0],[2,0,1]]` (`experiment.py` l.128). In the code the permutation recolors the dots (`motion.py` l.51: `color_permutation`). The simulated structure is always built with the default permutation (`Exp1.presets`), so in the recorded `phi` columns the cluster is always dots 1 and 2. I checked this on all 578 Exp 1 C trials: the most correlated innovation pair was always columns (0, 1), whatever the permutation. *For the viewer*, the cluster is a different color pair from trial to trial, and start positions are random. Our model searches all three pairs, so it does not exploit the fixed columns.

## 2. The task and the responses

- **Participants and trials.** There were 12 participants. Exp 1 had 200 trials per person: 100 unique seeds, each shown twice in shuffled order (`exp1.py` `n_repetitions=2`; `experiment.py` l.98–101). The data confirm that every (pid, seed) pair appears exactly twice. The structure is drawn per seed with probability 1/4 each, so the counts are not exactly balanced (I 642, G 576, C 578, H 604). Exp 2 had 100 trials per person, 20 per morph level, all with unique seeds (`exp2.py` l.24–27; data). Training is a 35-trial script (`exp_training.py`) that announces the upcoming structure before each trial. **[unverified]** Whether every participant ran exactly this script is not settled; the paper says only "brief training".
- **Response: a structure category only, never which dots.** After the motion stops, a grid of buttons appears with structures as columns and confidence (low/high) as rows (`response/choice.py` l.26–44). The participant clicks one button with the mouse (pick event, l.54, 60–61). That single click records both the structure and the confidence. Each button shows a generic tree icon (`response/visual.py` l.25–57). The three dot circles in the icon are not colored or tied to the scene's dots, and the C and H icons always draw the pair on the left. The logged response is `{'ground_truth','choice','confidence','result','rt'}` (`choice.py` l.78–84). In `data/yang2021/exp1.json`, `choice` is one of the letters `I/G/C/H` (counts C 673, G 633, H 562, I 532). No field records which pair was meant.
- **How C and H are told apart.** They are told apart only by picking the C icon or the H icon. C's icon is a pair node plus a separate node for the third dot. H's icon joins the pair node and the third dot under a top (global) node (`visual.py` l.33–41, 50–56). Perceptually, the question is whether the odd dot shares motion with the pair.
- **Exp 2 grid.** Only the C and H columns are shown (`exp2.py` `structures = ['C','H']`), so Exp 2 is a two-alternative forced choice (2AFC) with confidence.
- **Feedback.** In Exp 1 the correct column turns green and a wrong choice turns red (`choice.py` l.62–71). Points: correct-high +2, correct-low +1, wrong-low 0, wrong-high −1 (`exp1.py` `confidence_score`). The running score is shown after each trial (`stimuli/text.py`). In Exp 2 the chosen column turns blue and every score is 0, so there is no correctness feedback (`choice.py` l.72–76; `exp2.py`). The paper states the same.
- **Timing of the response.** There is no deadline. The median RT in Exp 1 is 1.54 s after the motion stops. The next trial starts on a click or a space press.

## 3. Our model

### Evidence
From each trial we compute frame velocities $v_t = \Delta\varphi_t/\Delta t$ in $\mathbb{R}^3$ and form a 3×3 second-moment matrix $S = \frac1T\sum_t x_t x_t^\top$, normalized to mean diagonal 1 (`structure_model.jl` l.77–93). There are two choices for the rows $x_t$:

- **Velocities**, $x_t = v_t$. These are highly autocorrelated: the measured lag-1 autocorrelation is 0.97. For an OU process the effective sample size for a variance is about $T/\tau = 4/1.5 \approx 3$, so $S$ is very noisy.
- **Innovations**, $x_t = e_t = v_{t+1} - (1-\Delta t/\tau)\,v_t$. This removes the predictable OU decay and leaves the per-frame random kick $L\,\Delta W$. Its covariance is proportional to $LL^\top$, the *same* structure as $\Sigma$, but successive kicks are nearly independent. The measured lag-1 autocorrelation is 0.13 on I trials. So the same 4 s yields about 200 usable samples instead of about 3.

### The optimization problem
Candidate sources are membership vectors $b_k\in\{0,1\}^3$: one global $(1,1,1)$, three pairs and three singles. The model explains $S$ as a nonnegative combination $\Sigma(w)=\sum_k w_k b_k b_k^\top$, which matches the generative form above with $w_k = $ variance of source $k$. Each *shared* source (global or pair) costs a price $\lambda$:
$$
\begin{aligned}
\min_{w,z}\quad & \|R(w)\|_F^2 + \lambda\textstyle\sum_{k\in\text{shared}} z_k\\
\text{s.t.}\quad & 0\le w_k\le M z_k \quad (k\text{ shared, big-}M=10),\\
& z_{\text{pair}_1}+z_{\text{pair}_2}+z_{\text{pair}_3}\le 1 \quad (\text{at most one pair}),\\
& z\in\{0,1\}^4,\ \ w_{\text{single}}\ge 0 .
\end{aligned}
$$
The binary $z_k$ says whether source $k$ is in use. Big-$M$ forces $w_k = 0$ when $z_k = 0$. The pair constraint encodes nesting: with three dots, two pairs would overlap. Singles are free, because every dot has its own noise. This is a mixed-integer QP (MIQP), solved with Gurobi (`solve_miqp`, l.132–144). The read-out is: no shared source gives I, global only gives G, one pair gives C, and global plus a pair gives H.

### Plain vs generalized least squares
- **LS:** $R = S-\Sigma(w)$.
- **GLS** (Browne 1974): $R = S^{-1/2}(S-\Sigma(w))S^{-1/2}$. Then $\|R\|_F^2=\mathrm{tr}[(S^{-1}(S-\Sigma))^2]$, which is a second-order approximation to the Gaussian likelihood ratio. It is still a convex quadratic in $w$, because $S$ is data and not a variable.

Why it matters here: in G, C and H the pair's *difference* $v_1-v_2$ has tiny variance (only $2\lambda_I^2 = 0.125$ out of 8). A misfit in that direction is a small absolute error, so LS barely notices it. Statistically, though, it is a large and easily detected error, and GLS weights it by $S^{-1}$ accordingly. GLS is also invariant to the normalization of $S$; LS is not. The flip side **[interpretation]** is that $S^{-1/2}$ amplifies noise in low-variance directions. With about 3 effective samples (velocities) GLS did *worse* than LS. With about 200 (innovations) it did better (§4).

### Eight QPs give the optimum for every $\lambda$
Fix the support (which $z_k=1$). The inner problem in $w$ is a small convex QP with optimal value $F(s)$. Only 8 supports are feasible: ∅, {g}, three single pairs, and {g, pair} three ways. So
$$\text{MIQP}(\lambda)=\min_{s}\ \big[F(s)+\lambda|s|\big].$$
That is the lower envelope of 8 lines in $\lambda$. We solve the 8 QPs once per trial (`fit_table`, l.114–129) and then sweep $\lambda$ at no cost. This is the penalty (Lagrangian) form of the cardinality-constrained problem $\min F(s)$ s.t. $|s|\le K$, with $\lambda$ acting as the multiplier on the cardinality constraint. As with any Lagrangian relaxation of a nonconvex problem, sweeping $\lambda$ reaches only supports on the lower convex hull of the points $(|s|, F)$. If the best one-source fit is worse than the average of the I and H fits, then no $\lambda$ ever makes G or C the argmin. Gurobi's full MIQP matched the table's argmin on 2400/2400 Exp 1 trials at the fitted $\lambda$ (`fit.json`: `miqp_agree`).

### Choice rule and fitting
Let $F_c$ be the best cost within class $c$ and $n_c\in\{0,1,1,2\}$ the number of shared sources. The choice rule is a softmax:
$$P(c)\propto\exp\!\big(-(F_c+\lambda n_c)/T\big).$$
The temperature $T$ is needed because people disagree with themselves: they give the same report on only 65% of repeated scenes. $(\lambda,T)$ are fit by grid-search maximum likelihood on the Exp 1 choices only (l.184–190). Exp 2 is then predicted with the same $(\lambda,T)$ and the softmax restricted to {C, H}, with **no refitting** (l.216–217).

**[interpretation]** A rough scale: $n\cdot\mathrm{tr}[(S^{-1}(S-\Sigma))^2]/2$ is approximately a $\chi^2$ statistic. With $n\approx198$ innovations, the fitted $\lambda=0.3$ is about 30 $\chi^2$ units per shared source, far more than a BIC-style penalty ($\ln n\approx5$). That suggests a strong preference for fewer groups, but treat it as approximate.

## 4. Results so far

Exp 1 chance is $2400\ln\frac14=-3327.1$; Exp 2 chance is $1200\ln\frac12=-831.8$. Higher log-likelihood is better.

| Variant | $\lambda$ | $T$ | Exp 1 LL | Exp 1 LL at $\lambda=0$ | Exp 2 transfer LL |
|---|---|---|---|---|---|
| `velocity_ls` | 1.10 | 1.13 | −2562.3 | −2858.6 | **−679.0** |
| `velocity_gls` | 0.24 | 0.26 | −2862.5 | −3083.6 | −786.8 |
| `innovation_ls`† | 1.00 | 1.13 | −2601.1 | −2852.4 | −742.9 |
| **`innovation_gls`** (main) | 0.30 | 0.26 | **−2455.0** | −2833.9 | −757.4 |
| two-level facility location (`structure_fl.jl`, innovations; $\lambda_1=0.50$, $\lambda_2=0.40$, $r=0.5$) | – | 0.43 | **−2329.7** | – | −761.0 |

† `innovation_ls` is not in `output/`. I computed it for this document with a Python reimplementation (NNLS per support) in a scratch directory. The same code reproduces `innovation_gls` exactly (costs within 2e-6, same $\lambda$, $T$ and LL). The Exp 2 LLs were computed from `exp2_costs.json` with the fitted parameters. A limited-sample variant (no temperature; the observer solves the MIQP on a few random frames) fit worse on both experiments (Exp 1 −2643, Exp 2 −812) and was removed.

Takeaways:
- The price on groups matters in every variant: setting $\lambda=0$ costs 220–380 log-likelihood units.
- Innovations with GLS fit Exp 1 best.
- **Caution:** on Exp 2 transfer, the order changes. `velocity_ls` transfers best, and `innovation_gls` is third. The Exp 1 ranking does not carry over to Exp 2.

**Confusion matrices, Exp 1.** Entries are P(report | truth). Rows are the true structure; columns are I, G, C, H.

| truth | human I | G | C | H | | model I | G | C | H |
|---|---|---|---|---|---|---|---|---|---|
| I | **.71** | .01 | .17 | .12 | | **.55** | .19 | .20 | .07 |
| G | .01 | **.83** | .04 | .13 | | .06 | **.68** | .02 | .24 |
| C | .06 | .03 | **.64** | .27 | | .06 | .06 | **.66** | .22 |
| H | .06 | .22 | .29 | **.43** | | .09 | .48 | .08 | **.35** |

Human accuracy is 0.65; the model's expected accuracy is 0.56. Figures: `output/figs/human_exp1_confusion.png` and `output/figs/softmax_innovation_gls_exp1_confusion.png`.

**Exp 2, P(report H) at glo = 0, .20, .35, .55, .75.** Humans: .32, .32, .35, .52, .70 (`output/human_targets.json`). Model (`innovation_gls`, no refit): .25, .31, .41, .62, .81. The model predicts the rising curve with the right midpoint, but its curve is steeper than the human one and it sits below the human values at glo = 0. Figures: `output/figs/human_exp2_psychometric.png`, `output/figs/softmax_innovation_gls_exp2_psychometric.png`, and `output/figs/innovation_gls_lambda_sweep.png` (shows how $\lambda$ shifts the boundary).

**Confidence** (no refit; `output/figs/innovation_gls_confidence.png`). Trials are binned by the model's probability for the structure the person reported. P(high confidence) rises from 0.42 in the lowest decile to 0.88 in the highest. The trial-level correlation is 0.30.

**Consistency on repeated scenes.** Humans give the same report on 0.65 of the 1200 repeated pairs. The model gives $\sum_c p_c^2 = 0.44$. The model is too random: its scene-to-scene variability comes from the softmax, while human variability appears to be partly scene-driven.

**Known failures.**
- **H reported as G:** model 0.48, humans 0.22. The model often decides that the H pair is not tight enough relative to the third dot to be worth a second source.
- **I reported as G:** model 0.19, humans 0.01. **[interpretation]** Supports are nested (I ⊂ G ⊂ H), so G always fits at least as well as I. Under a softmax, any chance shared correlation in 4 s gives G noticeable probability, but humans almost never say G for an independent scene.

The model reproduces the human I→C confusions (0.20 vs 0.17) and C→H confusions (0.22 vs 0.27).

**Animations** (`output/anim/`). `summary.mp4` shows all four interpretations of the same dots side by side, with the evolving model probabilities. `reel.mp4` concatenates the per-trial clips, named `trial<k>_<truth>_person<X>_model<Y>.mp4`. Examples are `trial465_H_personH_modelG.mp4` (the H→G failure) and `trial1602_I_personC_modelI.mp4`. These clips are generated from `output/model/innovation_gls/timecourse.json` (`percept_timecourse.jl`), which re-solves the 8 QPs on the evidence seen so far, every 0.25 s.

## 5. Exercise: when does a source stay off? (KKT)

Drop the binaries and use the continuous relaxation with an $\ell_1$ price $\mu$ on the shared strengths (LS version):
$$\min_{w\ge0}\ \Big\|S-\sum_k w_k b_k b_k^\top\Big\|_F^2+\mu\sum_{k\in\text{shared}} w_k .$$
**Task:** using the KKT conditions, find the condition under which a shared source with $w_k=0$ at the optimum stays off. Also say what that condition means for the residual.

*Hints.*
1. Write the Lagrangian with multipliers $\nu_k\ge0$ for $w_k\ge0$.
2. Differentiate the Frobenius term with respect to $w_k$. Use $\langle A, b b^\top\rangle_F = b^\top A b$, and let $R = S-\Sigma(w)$ be the residual.
3. Use complementary slackness at $w_k=0$.

You should get a statement of the form *"source $k$ turns on only when $b_k^\top R\, b_k$, the residual covariance summed over the source's members, exceeds a threshold set by the price $\mu$."* Then work out two extensions:
- How does the condition change under GLS?
- How does this $\ell_1$ threshold differ from the fixed per-source price $\lambda$ in the MIQP?

## 6. Explain-back checklist

1. Write $\Sigma$ for condition H in terms of $C$ and $(\lambda_G,\lambda_C,\lambda_I,\lambda_M)$. Why do all dots have the same speed variance, and why is the cluster correlation 0.984 in G, C and H alike?
2. What physically changes along the Exp 2 morph, and what stays fixed?
3. What exactly did a participant click, and why can't our data tell us *which* pair they saw as grouped?
4. Why do innovations give about 200 samples per trial while velocities give about 3? What assumption about the stimulus does the innovation formula use?
5. Write the MIQP and explain each constraint. Why does solving 8 QPs give the MIQP solution for every $\lambda$, and which supports can never be optimal?
6. Why can GLS distinguish H from G better than LS, and why might it hurt when $S$ is estimated from few samples?
7. What do $\lambda$ and $T$ each control? Why does fitting on Exp 1 and predicting Exp 2 count as a real test, and which variant actually transfers best?
