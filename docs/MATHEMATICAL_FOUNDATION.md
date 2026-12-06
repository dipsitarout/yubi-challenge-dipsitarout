# Mathematical foundation

## 1. Pricing from a spread
*`pricing/cashflows.py`, `pricing/pricer.py`*

$$P_{\text{dirty}}(s) = \sum_{i} CF_i \; e^{-\left(z(t_i) + s\right)\, t_i}, \qquad P_{\text{clean}} = P_{\text{dirty}} - AI$$

| Symbol | Meaning |
|---|---|
| $CF_i$ | Coupon and principal cash flow *i*, from the bond's schedule and day-count convention |
| $t_i$ | Time to cash flow *i* in years |
| $z(t)$ | Risk-free zero rate from the daily Nelson–Siegel–Svensson fit (continuously compounded) |
| $s$ | Z-spread: the constant extra yield for credit and liquidity risk |
| $AI$ | Accrued interest (zero for zero-coupon and cumulative bonds, which trade on a dirty basis) |

$P$ is strictly decreasing and convex in $s$, so the inverse $s(P)$ is unique. A safeguarded Newton method finds it, and round trips are accurate to 1e-8 bp (property-tested).

**Nelson–Siegel–Svensson:**

$$z(t) = \beta_0 + \beta_1 \frac{1-e^{-t/\tau_1}}{t/\tau_1} + \beta_2\left(\frac{1-e^{-t/\tau_1}}{t/\tau_1} - e^{-t/\tau_1}\right) + \beta_3\left(\frac{1-e^{-t/\tau_2}}{t/\tau_2} - e^{-t/\tau_2}\right)$$

$\tau_1, \tau_2$ are found by a deterministic grid search, and $\beta$ by linear least squares, so the fit is exactly reproducible.

## 2. Spread decomposition

$$s_{\text{fair}} = \underbrace{m(\text{rating}, \text{sector}, \text{tenor})}_{\text{peer credit level}} + \underbrace{r_{\text{bond or issuer}}}_{\text{premium}} + \underbrace{\hat q_{50}(x) }_{\text{model adjustment}}$$

$m$ is a Huber-IRLS ridge regression refitted daily. $r$ is the bond's exponentially weighted residual against $m$, falling back to its issuer's. $\hat q_{50}$ is the median quantile model applied to liquidity and staleness features $x$. The three columns in `valuations_asof.csv` add up to `fair_spread_bps` (tested).

## 3. Quantile regression

Each model minimises the pinball loss for its level $\tau \in \{0.05, 0.5, 0.95\}$:

$$L_\tau(y, \hat q) = \max\left(\tau (y - \hat q),\; (\tau - 1)(y - \hat q)\right)$$

## 4. Conformalised quantile regression (CQR)
*`uncertainty/conformal.py`*

On calibration trades $i = 1..n$ in group $g$, the conformity score is

$$E_i = \max\left(\hat q_{05}(x_i) - y_i,\; y_i - \hat q_{95}(x_i)\right)$$

Let $Q_g$ be the $\lceil (n_g+1)(1-\alpha) \rceil$-th smallest $E_i$ in the group. The interval is $[\hat q_{05} - Q_g,\; \hat q_{95} + Q_g]$, and

$$\Pr\left(y_{\text{new}} \in C(x_{\text{new}})\right) \ge 1 - \alpha$$

**Assumptions and scope:**
- The guarantee requires calibration and test trades in the group to be **exchangeable**.
- It is **marginal** over trades in the group, not conditional on any single bond.
- Groups (Mondrian) are liquidity tier × rating band. A group with fewer than 40 scores falls back to its tier, then to pooled scores.

## 5. Online quantile tracking

Exchangeability fails in a crash. Each group's threshold is therefore updated once per day $d$ from the observed miss rate:

$$Q_{g,d+1} = Q_{g,d} + \eta_g\left(\text{miss}_{g,d} - \alpha\right), \qquad \eta_g = 2 \times (P_{90} - P_{10} \text{ of the group's calibration scores})$$

For scores bounded by $B$, after $T$ days

$$\left|\frac{1}{T}\sum_d \text{miss}_{g,d} - \alpha\right| \le \frac{B + \eta_g}{\eta_g\, T}$$

for **any** sequence of outcomes, with no distributional assumption (Angelopoulos, Candès & Tibshirani, 2023). This is a *long-run average* guarantee, not a daily one. Stepping once per day rather than once per trade makes the controller independent of trading volume.

## 6. Spread interval to price interval

$P(s)$ is strictly decreasing, so

$$y \in [s_{lo}, s_{hi}] \iff P(y) \in [P(s_{hi}), P(s_{lo})]$$

The price interval has exactly the coverage of the spread interval. The clean price is floored at 0.

## 7. Evaluation statistics

- **Wilson interval** for an observed coverage $\hat p$ over $n$ trades: the reported "95% range of estimate".
- **Interval score** (Gneiting & Raftery, 2007): $(\text{hi} - \text{lo}) + \frac{2}{\alpha}(\text{lo} - y)_+ + \frac{2}{\alpha}(y - \text{hi})_+$. It rewards narrow intervals and penalises misses.
- **Effective duration and convexity** from ±25 bp full revaluations: $D = \frac{P_- - P_+}{2P_0\,\Delta}$, $C = \frac{P_+ + P_- - 2P_0}{P_0\,\Delta^2}$.
