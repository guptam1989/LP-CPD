# LP-CPD: theory (draft, 2026-12-24)

This note states what can be proved about LP-CPD, gives the proofs, and records how each claim was checked numerically.
Status labels: **[proved]** means a complete proof is given here.
**[sketch]** means the main steps are given but constants are not tracked; these need a full appendix proof before submission.

## 0. Setting and notation

| Symbol | Meaning |
|---|---|
| $X_1, X_2, \dots \in \mathbb{R}^d$ | the data stream |
| $w = 2h$ | window length; $h$ is the half-window |
| $\mathcal{W}_t = (X_{t-w+1},\dots,X_t)$ | the window at step $t$ |
| $A_t$, $B_t$ | the first and second halves of $\mathcal{W}_t$ ($h$ points each) |
| $c \in \{1,\dots,K\}$ | channel index; channels are `sw`, `mean`, `scale`, `dep` (Section 5 of `RESULTS_REPORT.md`) |
| $\Theta$ | directions and lifted pairs, drawn once, independent of the data |
| $S^{(c)}_t = \varphi_c(\mathcal{W}_t;\Theta)$ | raw statistic of channel $c$; a measurable function of the window only |
| $Z^{(c)}_t = (S^{(c)}_t-\mu_c)/\tau_c$ | normalised statistic; $\mu_c,\tau_c$ are fitted on a *scaling set* disjoint from calibration and test data |
| $I=\{t_0,\dots,t_0+B-1\}$ | a block of $B$ consecutive steps |
| $V(I) = \big(\max_{t\in I} Z^{(c)}_t\big)_{c\le K} \in \mathbb{R}^K$ | block statistic; it depends on $X_{t_0-w+1},\dots,X_{t_0+B-1}$ |
| $V_1,\dots,V_m$ | statistics of the $m$ calibration blocks (change-free data) |
| $V_{m+1}$ | statistic of the test block |
| $k=\lceil (m+1)(1-\alpha/K)\rceil$, $r = m+1-k = \lfloor (m+1)\alpha/K\rfloor$ | order-statistic index and its complement |
| $\hat h_c = V^{(c)}_{(k)}$ | threshold: the $k$-th smallest of $V^{(c)}_1,\dots,V^{(c)}_m$ |
| $q$ | refractory period after an alarm (re-arm) |

**Decision rule.** Raise an alarm at step $t$ if $\max_c Z^{(c)}_t/\hat h_c > 1$, that is, if some channel exceeds its own threshold.
The detector is then silent for $q$ steps.
Hence block $I$ contains an alarm only if $V^{(c)}(I) > \hat h_c$ for some $c$.

**Implementation.** This is exactly `lpcpd2.LPCPD2`:
- `_conformal_threshold` returns the $k$-th order statistic;
- `_set_threshold` refuses to run with fewer than $\lceil K/\alpha\rceil - 1$ blocks, which is the condition $r\ge 1$ below;
- the scale constants come from separate segments (`fit_segments`, `n_scale`) or from the first 20% of a single stream, followed by a gap of $w$ steps (`fit`).

**Null hypothesis for a block.** $H_0(I)$: the observations feeding $I$, namely $X_{t_0-w+1},\dots,X_{t_0+B-1}$, contain no change point.

---

## 1. What SWCPD actually tests

**Proposition 1 [proved].** Let $D_i(\theta)$ be SWCPD's distance along direction $\theta$ at step $i$.
It is the average over 100 quantile levels of $|\hat F^{-1}_{\mathrm{ref}}(u)-\hat F^{-1}_{\mathrm{cur}}(u)|^p$ for the projected reference and current halves.
Let $\ell_i = L^{-1}\sum_{l\le L} D_i(\theta_l)$ and $C_i = \sum_{j\le i}\ell_j$.
SWCPD (`src/swcpd.py`) flags step $i$ when $C_i \ge U_{i-1}$, where
$$
U_{i-1} = C_{i-1} + G_{1-q}\big(\bar a_{i-1}, \bar b_{i-1}\big).
$$
Here $G_{1-q}(a,b)$ is the $(1-q)$ quantile of a Gamma distribution with shape $a$ and scale $1/b$.
$\bar a$ and $\bar b$ are the means, over the last $K_{\max}$ steps, of method-of-moments Gamma estimates.
Each estimate is fitted to the $L$ values $\{D_j(\theta_l)\}_{l\le L}$ of step $j$, that is, to the spread across directions.

Two facts follow.

**(a) The cumulative sum plays no role.** The test is a one-step test:
$$
C_i \ge U_{i-1} \iff \ell_i \ge G_{1-q}(\bar a_{i-1},\bar b_{i-1}).
$$

**(b) The test compares two different quantities.** Its threshold is a quantile of the distribution of *single-direction* distances across directions, while the tested quantity $\ell_i$ is their *average* over $L$ directions.
Nothing ties $\Pr_{H_0}(\text{alarm})$ to $q$.

*Proof.* For (a), subtract $C_{i-1}$ from both sides. For (b), the claim is read directly from `mom_estimates(loss)` in `src/utils.py` and from `CI_Calibration`. ∎

**Remark (heuristic for the realised level) [sketch].** Under $H_0$, suppose the projections onto different random directions behave like $L_{\mathrm{eff}}$ independent samples.
The across-direction coefficient of variation of $D$ is then $\mathrm{CV}_\theta$, while $\ell_i$ fluctuates over time with CV about $\mathrm{CV}_\theta/\sqrt{L_{\mathrm{eff}}}$.
For a Gamma fit with large shape, $G_{1-q}\approx \bar\ell(1+z_{q}\mathrm{CV}_\theta)$. Hence
$$
\Pr_{H_0}(\text{alarm at } i) \approx \Pr\big(N(0,1) \ge z_q\sqrt{L_{\mathrm{eff}}}\big).
$$
$L_{\mathrm{eff}}$ grows with $d$ (random directions in $\mathbb{R}^d$ are close to orthogonal), so the level vanishes as $d$ grows, and heavy tails inflate it.
This matches Stage 1: realised false-alarm rates at nominal $q = 0.05$ were

| noise | $d=5$ | $d=20$ | $d=100$ |
|---|---|---|---|
| Gaussian | 0.011 | 0.000 | 0.000 |
| $t_3$ | 0.071 | 0.024 | 0.010 |

The parameter $q$ is therefore a sensitivity knob, not an error rate.

---

## 2. Finite-sample false-alarm control

**Assumption E (block exchangeability).** Conditional on $(\Theta,\mu,\tau)$, the vectors $V_1,\dots,V_m,V_{m+1}$ are exchangeable.
A sufficient condition: the $m+1$ blocks are drawn independently from the same change-free law.
For example, the calibration blocks come from independent change-free segments generated like the test stream, and are independent of it.
Dependence *among test blocks* is never needed.

**Theorem 1 (block false-alarm control) [proved].** Under Assumption E and $H_0$ for the test block, if $m \ge \lceil K/\alpha\rceil - 1$ (equivalently $r\ge 1$), then
$$
\Pr(\text{alarm in the test block}) \;\le\; \sum_{c=1}^K \Pr\big(V^{(c)}_{m+1} > \hat h_c\big) \;\le\; K\,\frac{r}{m+1} \;\le\; \alpha .
$$
If in addition each $V^{(c)}$ has a continuous distribution, then $\Pr(V^{(c)}_{m+1}>\hat h_c)= r/(m+1)$ exactly.
Consequently
$$
\Pr(\text{alarm}) \;\ge\; \frac{r}{m+1} \;\ge\; \frac{\alpha}{K}-\frac{1}{m+1}.
$$
The level is lost only through the union over channels.

*Proof.* Fix $c$ and write $v_i = V^{(c)}_i$.

1. Let $E_i$ be the event that $v_i$ is strictly larger than at least $k$ of the other $m$ values.
2. The event $\{v_{m+1} > v_{(k)}\}$, where $v_{(k)}$ is the $k$-th smallest of $v_1,\dots,v_m$, implies $E_{m+1}$.
3. At most $m+1-k = r$ indices can satisfy $E_i$ at once. In the ascending order of all $m+1$ values, an index with $E_i$ has at least $k$ strictly smaller values before it, so it occupies a position $\ge k+1$. Distinct indices occupy distinct positions, and only $r$ positions exceed $k$.
4. Hence $\sum_i \mathbf 1(E_i)\le r$.
5. By exchangeability, $\Pr(E_i)$ does not depend on $i$. So $(m+1)\Pr(E_{m+1}) = \mathbb{E}\sum_i\mathbf 1(E_i) \le r$.
6. In the continuous case there are almost surely no ties, so the rank of $v_{m+1}$ is uniform on $\{1,\dots,m+1\}$. Then $\{v_{m+1}>v_{(k)}\}$ is the event that this rank is at least $k+1$, which has probability $r/(m+1)$.
7. Finally, $r=\lfloor (m+1)\alpha/K\rfloor$ because $m+1-\lceil x\rceil = \lfloor m+1-x\rfloor$ for integer $m+1$. Apply the union bound over $c$. ∎

**Corollary 1 (stream-level guarantees) [proved].** Consider a change-free test stream cut into consecutive blocks $I^1,\dots,I^N$.
Suppose each $(V_1,\dots,V_m,V(I^j))$ satisfies Assumption E. This holds, for instance, if the calibration blocks are i.i.d. with the same law as each test block, and are independent of the stream; the stream itself may be arbitrarily dependent.
Let the refractory period be $q\ge B-1$, so that each block holds at most one alarm. Then:

1. $\mathbb{E}[\#\text{false alarms in } N \text{ blocks}] \le \alpha N$.
2. $\Pr(\text{a false alarm within the first } n \text{ blocks}) \le n\alpha$.
3. The run length to the first false alarm satisfies
$$
\mathbb{E}[T_{\mathrm{FA}}] \;\ge\; B\sum_{n\ge1}(1-n\alpha)_+ \;\ge\; \frac{B(1-\alpha)^2}{2\alpha}.
$$

*Proof.*
- Item 1 follows by linearity of expectation and Theorem 1. Item 2 is the union bound.
- For item 3, $\{T_{\mathrm{FA}} > nB-1\}$ is the event that blocks $1,\dots,n$ are alarm-free, which has probability at least $1-n\alpha$. Therefore $\sum_{t=(n-1)B}^{nB-1}\Pr(T_{\mathrm{FA}}>t) \ge B(1-n\alpha)$.
- Summing over $n$ with $N_0=\lfloor 1/\alpha\rfloor$ gives $N_0(1-\alpha(N_0+1)/2) \ge (1/\alpha-1)(1-\alpha)/2 = (1-\alpha)^2/(2\alpha)$. ∎

**Discussion.** The average run length bound of item 3 is distribution-free and uses no independence between blocks.
- For the HASC setting ($B=250$, $\alpha = 0.05$), it guarantees an expected 2,256 or more samples before the first false alarm.
- If test blocks were independent, the run length would be about $B/\alpha$.

SWCPD offers no such guarantee (Proposition 1).

### 2.1 Local false-alarm control

Ramdas (2026, arXiv 2612.19498) shows that an ARL bound alone can coexist with frequent early false alarms. He recommends also reporting the fixed-horizon inequality, $\Pr(T\le n)\le n/b$ (FHI), or its local version conditional on survival (LHI).
Corollary 1, item 2 is already FHI at the block level with $b=1/\alpha$, and it needs no independence. The next result gives the local version.

**Proposition 6 (local false-alarm control of the union detector) [proved].** Let $\mathcal D$ be the calibration data, and suppose the change-free test blocks $I^1,I^2,\dots$ are conditionally i.i.d. given $\mathcal D$. This holds, for instance, if they are independent change-free segments, or gapped blocks of an independent stream.
Let $\theta(\mathcal D)$ be the conditional probability that a test block contains an alarm, and let $T$ be the index of the first block with an alarm. Then, for every $s\ge0$ and $n\ge1$,
$$
\Pr(T = t \mid T\ge t)\;\le\;\bar\alpha:=\mathbb E\,\theta(\mathcal D)\;\le\;\alpha,
\qquad
\Pr(T\le s+n\mid T>s)\;\le\;1-(1-\alpha)^n\;\le\;n\alpha .
$$
Consequently $T$ stochastically dominates a geometric variable of mean $1/\alpha$, and the first false alarm in samples satisfies $\mathbb E[T_{\mathrm{FA}}]\ge B(1-\alpha)/\alpha$. This is about twice the distribution-free bound of Corollary 1.
For a single channel ($K=1$) with continuous statistics the hazard is exact:
$$
\Pr(T=t\mid T\ge t)=\frac{r}{m+t}.
$$

*Proof.* Given $\mathcal D$, the alarm indicators of the test blocks are i.i.d. Bernoulli$(\theta)$. Hence $\Pr(T\ge t\mid\mathcal D)=(1-\theta)^{t-1}$ and $\Pr(T=t\mid\mathcal D)=\theta(1-\theta)^{t-1}$, and the hazard is
$$
\Pr(T=t\mid T\ge t)=\frac{\mathbb E[\theta(1-\theta)^{t-1}]}{\mathbb E[(1-\theta)^{t-1}]}.
$$
The map $\theta\mapsto\theta$ is increasing and $\theta\mapsto(1-\theta)^{t-1}$ is non-increasing. Two oppositely monotone functions of one random variable are negatively correlated (Chebyshev's association inequality), so the numerator is at most $\mathbb E\theta\cdot\mathbb E(1-\theta)^{t-1}$, and the hazard is at most $\bar\alpha$. By Theorem 1, $\bar\alpha\le\alpha$.
Iterating $\Pr(T>j\mid T>j-1)\ge1-\alpha$ over $j=s+1,\dots,s+n$ gives the window bound. Summing survival probabilities gives $\mathbb E T\ge1/\alpha$, and $T_{\mathrm{FA}}\ge (T-1)B$.
For the exact single-channel hazard, Theorem 2 gives $\theta\sim\mathrm{Beta}(r,k)$, and $\mathbb E[\theta(1-\theta)^{t-1}]/\mathbb E[(1-\theta)^{t-1}]$ is the mean of $\mathrm{Beta}(r,k+t-1)$, namely $r/(m+t)$. ∎

**Remarks.**
- The proposition never uses the structure of the union. It holds for any threshold rule computed from $\mathcal D$, provided the test blocks are conditionally i.i.d. So the $K$-channel union inherits local control without any analysis of the dependence between channels.
- With $B=1$ and $K=1$ the exact hazard is Ramdas's (2026, App. A.4) result for split-conformal p-values from a shared calibration sample, where the per-look scores are i.i.d. Proposition 6 transfers it to *block maxima of overlapping-window statistics*, which are strongly dependent within a block and therefore cannot be treated as i.i.d. looks.
- **Contiguous blocks of one stream** are not conditionally i.i.d.: neighbouring windows overlap by $w-1$ samples. Two consequences:
  - FHI (Corollary 1) still holds exactly.
  - LHI holds up to the coupling cost of Theorem 3, case 2, applied to the test blocks: an additive $n\beta(g)$ over $n$ blocks with gaps $g$.

### 2.2 Relation to recent calibration work

| Work | Data assumption | Statistic | Threshold source | Guarantee |
|---|---|---|---|---|
| Vovk (2021); Bhattacharyya & Ramdas (2026, arXiv 2609.27179) | independent observations | one (learned) conformal score per observation | sequential ranks; no calibration set | PFA or ARL; asymptotically optimal delay $\log T/\mathrm{KL}$ |
| Cobb, Van Looveren & Klaise (AISTATS 2022, CALM) | independent stream, i.i.d. reference set | MMD / LSDD against a fixed reference window | time-varying thresholds from trajectories subsampled without replacement from the reference set | memoryless (geometric) run length, shown empirically (about 1% ERT error); no finite-sample bound |
| Martin et al. (2026, arXiv 2607.15423) | parametric null fitted to the data | minimum of dependent sequential p-values over a window | simulation from the fitted null | approximate window FWER |
| Ramdas (2026, arXiv 2612.19498, App. A.4) | i.i.d. per-look scores | any fixed score | shared split-conformal calibration sample | exact hazard $r/(m+t)$; LHI |
| **This work** | block exchangeability, or β-mixing with gaps (Thm 3) | **maxima over blocks of overlapping-window statistics, $K$ channels** | **real change-free calibration blocks** | finite-sample block level (Thm 1), exact Beta law and PAC (Thm 2), TV robustness (Thm 3), FHI and LHI (Cor. 1, Prop. 6), union adaptivity (Thm 4) |

Two ingredients are new relative to these works:
- calibration on **block maxima**, which absorbs the within-block dependence of overlapping-window statistics into a single exchangeable unit;
- the **union over heterogeneous channels**, whose delay guarantee costs only a $\log K$ term (Theorem 4).

The conformal-martingale line is complementary rather than competing. It needs no calibration data, but it requires independent observations and one score per observation.

---

## 3. Calibration-conditional guarantee and its numerical check

Theorem 1 holds *on average over the calibration draw*. A user calibrates once and then lives with one threshold, so the relevant quantity is the conditional false-alarm probability
$$
\pi_c(\mathcal D) = \Pr\big(V^{(c)}_{m+1}>\hat h_c \mid \mathcal D\big),
$$
where $\mathcal D$ denotes the calibration data.

**Theorem 2 (exact conditional law; PAC calibration) [proved].** Suppose $V_1,\dots,V_{m+1}$ are i.i.d. and $V^{(c)}$ is continuous. Then:

1. $\pi_c(\mathcal D) \sim \mathrm{Beta}(r,\,k)$, so $\mathbb{E}\,\pi_c = r/(m+1)$.
2. **PAC variant.** Fix $\delta\in(0,1)$ and choose $k$ as the smallest index with $\mathrm{Beta}^{-1}_{1-\delta/K}(m+1-k,k) \le \alpha/K$. Then, with probability at least $1-\delta$ over the calibration draw, the conditional block false-alarm probability $\pi(\mathcal D)\le \sum_c\pi_c(\mathcal D)$ is at most $\alpha$. This requires roughly $m \gtrsim (K/\alpha)\log(K/\delta)$.

*Proof.* Let $F$ be the CDF of $V^{(c)}$, and set $U_i = F(V^{(c)}_i)$; these are i.i.d. uniform.
Then $\pi_c = 1-F(\hat h_c) = 1-U_{(k)}$. Since $U_{(k)} \sim \mathrm{Beta}(k,m+1-k)$, it follows that $1-U_{(k)}\sim\mathrm{Beta}(m+1-k,k)$.
The PAC statement follows by a union bound over channels.
For the condition on $m$: with $k=m$, $\mathrm{Beta}(1,m)$ has upper $\delta/K$ quantile $1-(\delta/K)^{1/m}$. ∎

**Numerical check** (`theory_checks.py v1`, using the 2,400 calibrations of ablation A3):
- Setting: $m=50$, $k=49$, so the prediction is $\pi\sim\mathrm{Beta}(2,49)$.
- Each calibration's rate was measured on 200 test blocks, so the observed rate should follow a Beta-Binomial(200; 2, 49) distribution, divided by 200.

| | prediction | observed (12 settings: $d\in\{5,20,100\}$ × Gaussian, $t_3$, AR(0.3), AR(0.7)) |
|---|---|---|
| mean | 0.039 | 0.038–0.045 |
| 90th percentile | 0.080 | 0.075–0.100 |
| 99th percentile | 0.135 | 0.12–0.17 |
| $\Pr(\text{rate}>\alpha)$ | 0.268 | 0.255–0.340 |

A $\chi^2$ goodness-of-fit test rejects at 0.05 in 2 of 12 settings, and in 0 of 12 after Holm correction.

The law holds even though the A3 calibration blocks were *contiguous* blocks of a single dependent stream (AR(0.7)), not i.i.d. blocks.

**Consequence for the method.** About 27% of calibrations at $m=50$ give a conditional rate above $\alpha$. The PAC variant is the principled fix when the operator needs the rate to hold for *their* threshold, and it is a one-line change in `_conformal_threshold`.

---

## 4. Beyond exchangeability: cross-subject calibration and dependence

**Theorem 3 (robustness) [proved].** Let $\mathbf V^{(c)}=(V^{(c)}_1,\dots,V^{(c)}_{m+1})$, and let $\mathbf V^{(c),i}$ be the same vector with entries $i$ and $m+1$ swapped. Without any exchangeability assumption,
$$
\Pr\big(V^{(c)}_{m+1}>\hat h_c\big) \;\le\; \frac{r}{m+1} + \frac{1}{m+1}\sum_{i=1}^{m} d_{\mathrm{TV}}\big(\mathbf V^{(c)},\mathbf V^{(c),i}\big).
$$
Two cases follow.

1. **Independent, heterogeneous blocks** (cross-subject calibration). Suppose $V_i\sim P_i$ independently and $V_{m+1}\sim Q$. Then
$$
\Pr(\text{alarm}) \le \alpha + \frac{2}{m+1}\sum_{c}\sum_{i\le m} d_{\mathrm{TV}}\big(P^{(c)}_i,Q^{(c)}\big).
$$
Here $P^{(c)}$ and $Q^{(c)}$ are the laws of the scalar block maxima of channel $c$. By the data-processing inequality these distances are at most the TV distances between the raw input stretches.
2. **One stationary β-mixing stream with gaps.** Suppose the input stretches (length $w+B-1$) of the $m+1$ blocks are separated by at least $g$ steps. Then
$$
\Pr(\text{alarm}) \le \alpha + m\,\beta(g).
$$
For geometrically mixing processes (stable ARMA, ergodic Markov chains), $\beta(g)\le C\rho^g$, so gaps of $O(\log m)$ suffice.

*Proof.* With $E_i$ as in Theorem 1, $E_i(\mathbf V) = E_{m+1}(\mathbf V^{i})$. Hence
$$
\Pr E_{m+1}(\mathbf V) \le \Pr E_{m+1}(\mathbf V^i) + d_{\mathrm{TV}}(\mathbf V,\mathbf V^i) = \Pr E_i(\mathbf V) + d_{\mathrm{TV}}(\mathbf V,\mathbf V^i).
$$
Averaging over $i\le m+1$ and using $\sum_i\Pr E_i \le r$ gives the bound. This is the argument of Barber, Candès, Ramdas & Tibshirani (Ann. Statist. 2023, Thm 2), specialised to block maxima.

- For case 1, the laws of $\mathbf V$ and $\mathbf V^i$ are product measures that differ in two coordinates, so their TV distance is at most $2\,d_{\mathrm{TV}}(P_i,Q)$.
- For case 2, Berbee's coupling lemma gives independent copies $\tilde V_1,\dots,\tilde V_{m+1}$ with $\Pr(\exists i:\tilde V_i\ne V_i)\le m\beta(g)$, built sequentially at cost $\beta(g)$ per block. Stationarity makes the copies identically distributed, so Theorem 1 applies to them. ∎

**Reading.**
- *Leave-one-subject-out.* Case 1 bounds the false-alarm inflation by twice the average TV distance between other subjects' and the test subject's *block-maximum laws*. These are one-dimensional per channel, and the subject effects are partly removed by the per-window IQR scaling.
- *Contiguous blocks.* The implementation uses contiguous calibration blocks ($g$ less than 0). Case 2 does not cover this, but the A3 / Theorem 2 check shows the law holding anyway at AR(0.7).
- *Pending stress test.* An AR(0.95) experiment comparing contiguous and gapped blocks is the direct test of where this breaks.

---

## 5. Detection delay and adaptivity of the union

Consider a change at $\tau$: $X_t\sim P$ for $t<\tau$ and $X_t\sim Q$ for $t\ge\tau$, independent.
At $t^\star=\tau+h-1$ the window halves are exactly pre-change ($A$) and post-change ($B$).
For each channel $c$, assume two things:

- **(N$_c$) Null tail.** For a window drawn entirely from $P$, $\Pr(Z^{(c)}>u)\le\psi_c(u)$, with $\psi_c$ decreasing.
- **(A$_c$) Signal.** For the window at $t^\star$, $\Pr\big(Z^{(c)}_{t^\star}\le\Delta_c-\varepsilon_c(\delta)\big)\le\delta$. Here $\Delta_c$ is the channel's population separation between $P$ and $Q$.

**Theorem 4 (delay of the union detector) [proved].** Let $r=\lfloor (m+1)\alpha/K\rfloor\ge 1$, and suppose the calibration blocks are change-free (no independence is needed). Suppose that for **some** channel $c$,
$$
\Delta_c \;\ge\; \psi_c^{-1}\!\Big(\frac{\delta\,r}{mB}\Big)+\varepsilon_c(\delta).
$$
Then, with probability at least $1-2\delta$, an alarm is raised at or before $t^\star=\tau+h-1$; that is, the detection delay is at most $h$.
This assumes the detector is armed at $t^\star$, meaning no alarm in $[t^\star-q,t^\star)$.

*Proof.* Let $u=\psi_c^{-1}(\delta r/(mB))$.

1. **The threshold is not too large.** The event $\hat h_c>u$ means fewer than $k$ calibration maxima are $\le u$, that is, at least $r$ of them exceed $u$.
2. By a union bound over the $B$ steps of a block, each calibration maximum exceeds $u$ with probability at most $B\psi_c(u)$.
3. By Markov's inequality, $\Pr(\hat h_c>u)\le mB\psi_c(u)/r=\delta$.
4. **The statistic is large.** $\Pr(Z^{(c)}_{t^\star}\le u)\le\Pr\big(Z^{(c)}_{t^\star}\le\Delta_c-\varepsilon_c(\delta)\big)\le\delta$.
5. An alarm occurs at $t^\star$ unless one of these two events fails. ∎

**Adaptivity.** Since $r\approx (m+1)\alpha/K$, the term $\psi_c^{-1}(\delta r/(mB))$ is roughly $\psi_c^{-1}(\delta\alpha/(KB))$.
For sub-Gaussian tails, $\psi_c(u)=C e^{-u^2/(2s_c^2)}$, this equals $s_c\sqrt{2\log(CKB/(\alpha\delta))}$.
The union therefore detects whenever **the best single channel** would have detected at level $\alpha$, after inflating its boundary by a $\sqrt{\log K}$ term inside the square root.
This is the formal reason for running dense and sparse channels side by side rather than choosing one in advance.

### Channel corollaries [sketch]

Throughout, $P$ has sub-Gaussian coordinates with variance proxy $\sigma^2$, and the per-window scaling is treated as fixed (it concentrates at rate $h^{-1/2}$).

**(C1) `sw`: dense or distributional changes.**
- *Population separation.* Let $\Delta_{\mathrm{sw}} = \frac1L\sum_l\int_\beta^{1-\beta}\big(F^{-1}_{\theta_l^\top P}-F^{-1}_{\theta_l^\top Q}\big)^2$.
- *Null tail.* The DKW inequality plus a lower bound $f_{\min}$ on the projected densities over the trimmed range gives $\sup_{u\in[\beta,1-\beta]}|\hat F^{-1}-F^{-1}|\lesssim f_{\min}^{-1}\sqrt{\log(L/\eta)/h}$, uniformly over the $L$ directions. This yields $\psi_{\mathrm{sw}}^{-1}(\eta)\asymp \log(L/\eta)/(f_{\min}^2h)$, and the triangle inequality in $L^2$ gives $\varepsilon$.
- *Mean shift.* For a mean shift $\delta_\mu$ under isotropic $P$, the projected quantile functions shift by $\theta^\top\delta_\mu$, so $\Delta_{\mathrm{sw}}\approx(1-2\beta)\,\|\delta_\mu\|_2^2\,\mathbb{E}(\theta_1^2)=(1-2\beta)\|\delta_\mu\|_2^2/d$.
- *Detection condition:*
$$
\|\delta_\mu\|_2 \gtrsim \sigma\sqrt{d\,\log(LKB/(\alpha\delta))/h}.
$$

**(C2) `mean`: sparse location changes** (split-sample selection of $k$ coordinates).
- *Null.* Conditional on the selection halves, the direction is fixed and independent of the test halves, so the cross-fitted Welch statistic has a self-normalised sub-Gaussian tail and $\psi^{-1}(\eta)\asymp\sqrt{\log(1/\eta)}$. This is the role of sample splitting: the null law does not depend on $d$ or on the selection.
- *Signal.* Let $\delta_\mu$ be $s$-sparse with $s\le k$ and $\min_{j\in S}|\delta_{\mu,j}|\gtrsim\sigma\sqrt{\log(d/\delta)/h}$. Then the support is selected. The $k-s$ wrongly selected coordinates dilute the direction by a factor $\big(1+k\sigma^2\log d/(h\|\delta_\mu\|^2)\big)^{-1/2}$.
- *Detection condition:*
$$
\|\delta_\mu\|_2 \gtrsim \sigma\sqrt{\big(k\log(d/\delta)+\log(KB/(\alpha\delta))\big)/h}.
$$
- *Comparison with C1.* The `sw` boundary carries a factor $d$ where this one carries $k$; the implementation uses $k=\lceil 0.1d\rceil$. With $k=s$, the gain over `sw` would be $\sqrt{d/s}$ up to logarithms. That would match the known minimax order $\|\delta_\mu\|^2\asymp s\log(ed/s^2)/h$ for $s\lesssim\sqrt d$ (Liu, Gao & Samworth, Ann. Statist. 2021). **Design implication:** take the channel statistic as the maximum over a dyadic grid of $k$. Block-max conformal calibrates that maximum automatically, with no Bonferroni correction over $k$. Testing this is pending (Section 6).

**(C3) `scale`: variance changes are location changes after lifting.**
- For $x=\mu+\sigma\xi$, $\log|x-\mu| = \log\sigma+\log|\xi|$.
- A change $\sigma_j\to\sigma'_j$ in coordinate $j$ is therefore a *mean shift* of size $|\log(\sigma'_j/\sigma_j)|$ in the lifted coordinate.
- The noise $\log|\xi|$ has finite variance ($\pi^2/8$ for Gaussian $\xi$). The offset $\varepsilon=0.1$ in `lpcpd2` truncates its left tail, making it sub-exponential.
- C2 then applies to the lifted data, with $\delta_\mu$ replaced by the vector of log-scale ratios.

**(C4) `dep`: correlation changes are location changes after lifting.**
- For standardised coordinates with correlation $\rho_{ij}$, the combinations $(z_i\pm z_j)/\sqrt2$ have variances $1\pm\rho_{ij}$.
- After the log-abs lift, a change $\rho_{ij}\to\rho'_{ij}$ is a mean shift of $\tfrac12\log\frac{1\pm\rho'}{1\pm\rho}$ in two lifted coordinates. For example, $\rho: 0\to0.7$ gives shifts $+0.27$ and $-0.60$.
- C2 applies with $d$ replaced by the number of lifted coordinates, which costs only a logarithmic factor.

**Proposition 5 (why `sw` misses correlation changes) [proved, elementary].** Under $P=N(0,\Sigma)$, change $\rho_{ij}$ to $\rho'_{ij}$.
The projected variance along $\theta$ changes by $2\theta_i\theta_j(\rho'_{ij}-\rho_{ij})$, and for Gaussians $W_2^2$ between centred laws equals $(s-s')^2$. Hence
$$
\mathbb{E}_\theta W_2^2 \;\approx\; \mathbb{E}\big[\theta_i^2\theta_j^2\big](\Delta\rho)^2 \;=\; \frac{(\Delta\rho)^2}{d(d+2)}.
$$
This signal must be compared with the null statistic. Its mean is of order $1/h$, and its standard deviation is of order $1/(h\sqrt{L_{\mathrm{eff}}})$ with $L_{\mathrm{eff}}\lesssim d$.
Even in the most favourable case, `sw` therefore needs $h\gtrsim z\,d^{3/2}/(\Delta\rho)^2$, where $z$ is the threshold's standard-normal quantile.
- For $d=20$, $\Delta\rho=0.7$ and $z\approx3$, that is $h$ of several hundred, while the experiments used $h=50$.
- This is the mechanism behind Stage 5b: `sw` stayed near chance on correlation-only changes, while `dep` raised detection to 0.15–0.35.

---

## 6. Numerical checks (done) and what remains

**Done (2026-12-24; `theory_checks.py`, results in `results/theory_v*.json`, tables `tab_v1`–`tab_v4`):**

- **V1, Beta law (Theorem 2).** On the 12 cells of ablation A3 ($m=50$, 200 draws each), per-draw rates match the Beta-Binomial$(200,2,49)$ prediction: 26–34 % of draws exceed $\alpha$ vs 26.8 % predicted; $\chi^2$ rejects 2/12 at 0.05 and 0/12 after Holm. The mean (0.041 vs 0.039) is slightly high because adjacent calibration blocks of one stream are not exactly exchangeable.
- **V2, adaptivity (Theorem 4).** Union of four channels vs single channels vs oracle on four change types × four sizes ($d=20$, $w=100$): the union detects ≥ 81 % of every type at the largest size (single channels ≤ 0.10 on their blind type), averages 0.44 vs 0.34 (`sw`) and 0.52 (oracle), and loses at most 0.22 to the oracle at intermediate sizes.
- **V3, exact hazard (Proposition 2).** 1000 calibration draws, $m=200$: single-channel hazard inside the 95 % interval of $r/(m+t)$ in every bin (largest $|z|=1.57$); $\Pr(T\le20)$ 0.616 vs 0.623 exact; the three-channel union stays below $\alpha$; contiguous test blocks behave the same.
- **V4, dependence (Theorem 3(ii)).** AR(0.7/0.95/0.99), contiguous vs gapped calibration blocks, 300 seeds: single-channel rates 0.048–0.0515 (exchangeable value 0.050), union 0.026–0.0305 (bound 0.030). Gaps change nothing, so $m\beta(g)$ is very conservative for these processes.

**Remaining:**

1. **Full proofs of the channel corollaries with explicit constants.** For `sw`, the per-window IQR scaling has to be handled properly: condition on the scale estimates and use their concentration, or analyse the scale-invariant statistic directly.
2. **Localisation.** The in-window CUSUM split error bound, of order $\sigma^2\log(1/\delta)/\|\delta_\mu\|^2$, is standard for a single change inside a window; it still has to be stated for the alarming window, which is selected by the data.
3. **Simulated-null comparison (stage 7b, done).** Thresholds from block maxima simulated under a fitted Gaussian i.i.d. or AR(1) model, same order statistic, 200 seeds per cell. Calibrated only when the fitted model is right: the i.i.d. fit gives 0.041 (mean over $d$) on Gaussian data but 0.78 under $t_3$ or AR(0.3) and 0.999 under AR(0.7); the AR(1) fit gives 0.040 under AR noise but 0.78 under $t_3$. The conformal rule on real blocks gives 0.039–0.043 in the same run. This is the empirical case for real calibration blocks over simulation from a fitted null (Martin et al. 2026).
