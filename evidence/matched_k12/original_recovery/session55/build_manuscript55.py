"""Assemble an expanded internal manuscript using archived empirical output.
No external data collection or numerical optimization."""
from pathlib import Path
import csv
R=Path(__file__).resolve().parents[1];O=Path(__file__).parent
s=(R/'session54/manuscript54.tex').read_text()
s=s.replace('Our narrower question is how a fixed vehicle horizon',r'Renewal as a real option and finite project life have already been studied \cite{reindorp,gryglewicz}; disconnected investment regions are also known for alternative projects \cite{decamps}. Our narrower question is how a fixed vehicle horizon')
start=s.index(r'\subsection{Energy and discount inputs}'); end=s.index(r'\subsection{Economic parameters}',start)
section=r'''\subsection{Data and observation model}
The raw MASE files \cite{mase} contain both gross and net retail prices, excises and VAT. The private research archive includes the original weekly all-data and net-of-tax files and monthly all-data file. The matched cleaned panel comprises 1,107 weekly observations (January 2005--7 December 2026) and 354 monthly observations (June 1997--November 2026). The weekly net series was checked against the separate net file. The data-audit replication recovered the twelve cleaned accounting columns to within $4.5\times10^{-16}$ EUR/litre or their corresponding numerical units. The recent selection exercises exclude pre-2000 observations and use Italian all-items HICP \cite{hicp}, with the available deflator ending in October 2026. A calendar-day-weighted adjustment of excises in 2026 is used in the recent baseline, not a reconstruction of actual transaction weights. Missing adjacent weeks are skipped rather than interpolated.

For week length $h=7/365.25$, form differences of log deflated net price averages over two adjacent weeks. Use disjoint pairs within each of two offset phases; the phases overlap and are not independent samples. Under the approximation of a log arithmetic mean by a mean log price, the difference equals $\int_0^{2h} w(s)\,dX_s$ (and analogously for $Y$), with $w(s)=s/h$ for $0\le s\le h$ and $w(s)=(2h-s)/h$ for $h<s\le2h$. Thus $\int w^2=2h/3$; treating the observation as an instantaneous weekly increment would misrepresent its variance. Exact marginal CIR bin transition probabilities are computed from representative stationary gamma quantiles. The approximate likelihood integrates Gaussian price increments along a piecewise-linear variance bridge through the endpoints and midpoint. For leverage alternatives it additionally uses a Gaussian-rank coupling between the Brownian and CIR increments. The filter propagates across elapsed pair gaps. This is a surrogate likelihood for the actual arithmetic-average observation law, not exact continuous-time maximum likelihood. The stationary variance mean is normalized to one, and log drifts are set to zero for the selection comparisons.

\subsection{Selection of the energy law}
Earlier archived Gaussian comparisons examined cointegration, slow mean reversion, deterministic trends and correlated log random walks. Their conclusions depend on the fitting window: a zero-log-drift random walk had the lowest approximate BIC in seven of nine fixed-length monthly comparisons and five of six weekly start-date comparisons; a no-change prediction was competitive for retail fuel margins. This is not a proof of unit roots or evidence for a unique long-run law. The subsequent paired-observation comparisons included constant volatility, common and separate stochastic variances, jump alternatives, and Brownian leverage. Over the full weekly sample the directional Bates alternative was preferred to common SV in the early screen, whereas over the recent 2023--October 2026 window common SV was more competitive. Neither result identifies a permanent regime. Model selection and drift sensitivity are separate from the decision solver.

Table~\ref{tab:bic24} compares the selected asymmetric model P (constant idiosyncratic petrol diffusion in addition to the common variance) against more restrictive or more general correlations, using the same approximate likelihood with 24 variance representatives and 99 paired differences per phase. SV denotes the common stochastic variance without the constant petrol component. PL allows two common leverage coefficients, IL allows the specific petrol Brownian to correlate with the CIR Brownian, AllL allows all three leverage coefficients, and Full allows all six Brownian correlations. This last specification also allows nonzero correlations between the idiosyncratic petrol driver and common price drivers. The P model has the lowest BIC within these comparisons, not within every possible energy law. Some estimates of the general alternatives are on numerical bounds. The BIC comparisons are descriptive, not rigorous Bayes factors under an exact observation likelihood.
\begin{table}[ht]\centering\caption{Archived recent-window energy-model comparison; $\Delta$BIC relative to P within each phase, fitting resolution $K=24$.}\label{tab:bic24}
\begin{tabular}{lrrr}\toprule
Model&Parameters&Phase 0&Phase 1\\\midrule
SV&5&12.03&7.77\\
P&6&0&0\\
PL&8&6.23&6.96\\
IL&7&3.81&3.69\\
AllL&9&10.76&11.46\\
Full&11&15.33&19.75\\\bottomrule
\end{tabular}\end{table}

Frozen-parameter retrospective prediction also favours P over SV in four matched comparisons. Training on 2015--21 and predicting 2022--26 gives mean negative log-score improvements (SV minus P) of .01327 and .02299; training on 2020--22 and predicting 2023--26 gives .12293 and .06579. Only the .12293 improvement has a nominal paired block-bootstrap interval excluding zero, [.03919,.20821]. PL slightly outperforms P for one training window and phase. There is no independent holdout; the windows were inspected during development. A particle-based likelihood check at fixed fitted coefficients supports P in the completed comparisons, but is not a new maximization or independent data validation.

The selected annual coefficients, obtained by reversing the observation normalizations, are
\begin{center}\begin{tabular}{lrrrrrr}\toprule
Phase&$a$&$b$&$c$&$\rho$&$\kappa$&$\xi$\\\midrule
0&.17284&.09903&.12371&.16451&6.5591&6.4990\\
1&.15011&.12375&.12657&.19768&8.4807&7.0255\\\bottomrule\end{tabular}\end{center}
Both fits violate the strict Feller positivity condition: the stationary gamma shape $2\kappa/\xi^2$ is .31059 and .34365. The numerical method must therefore handle an attainable zero. These are scenario calibrations with $\mu_X=\mu_Y=0$, not zero expected growth of price levels. The fitting resolution is distinct from the numerical valuation mesh.

The observed LPG excess kurtosis is 27.68 and 42.82 in the two phases, compared with central 95\% plug-in simulation ranges [1.40,17.35] and [1.31,15.70]. These diagnostics reuse fitted data and are not formal significance tests. Excluding 2026 gives observations within the simulated ranges, but we retain 2026. A separate, already fitted $K=12$ comparison of SV/P and their LPG-specific centred compound-Poisson jump variants SVJ/PJ gives the following adverse evidence against a definitive diffusion-only selection.
\begin{table}[ht]\centering\caption{Archived matched jump-model comparison ($K=12$), relative BIC within each phase; not comparable directly to Table~\ref{tab:bic24}.}\label{tab:bic12}
\begin{tabular}{lrr}\toprule Model&Phase 0&Phase 1\\\midrule
SV&11.25&8.16\\ P&0&0\\ SVJ&9.26&-3.11\\ PJ&6.10&-0.18\\\bottomrule\end{tabular}\end{table}
The phase-1 SVJ fit has jump intensity .997 per year and mark standard deviation .0970; PJ has 1.001 and .09585 respectively. Phase-0 PJ reaches the intensity bound with small marks. The diffusion-only P law is a tractable reference, not a uniformly preferred fit. Matched valuation sensitivities based on these archived estimates are reported below.

\subsection{Discounting and valuation state}
The private OIS input snapshot is dated 4 December 2026. The archived bootstrap uses 21 quotes, zero-start swaps, annual coupons with approximate ACT/360 accrual, log-linear discount interpolation between quote maturities, and no payment or settlement lag. It reprices the stipulated simplified par equations, not the vendor's exact convention. The solver interpolates the log-discount curve using PCHIP and fits the tree discount shifts to it. The preliminary one-factor rate estimate uses a scalar OU process observed through Hull--White loadings and diagonal Gaussian yield measurement errors. The common-speed Kalman estimates are $\kappa_r=0.01567625$ and $\sigma_r=0.00761003$; the numerical inputs are the rounded values .01568 and .00761. The rate fit is a historical pseudo-likelihood, not a swaption calibration or an identification of the rate risk premium. Earlier archived PCA/OU alternatives and separate physical/pricing-speed fits provide potential sensitivity inputs without new estimation. The preliminary historical correlations of petrol and projected rate increments are nonzero (around .16--.17 under the fixed-fiscal proxy); these are not structural Brownian correlations for P, and independence of the energy and rate blocks is a modelling restriction rather than an empirical finding.

The reference energy state remains the October 2026 monthly net price proxy, .98211 and .49563 EUR/litre, rebased to the valuation index. With fixed nominal excises .67290 and .14727, and VAT .22, the gross prices are 2.01911 and .78434 EUR/litre. The curve snapshot and monthly energy proxy are not contemporaneous observations; no simultaneous spot-price claim is made. The later weekly and monthly nominal prices are already archived; a release-date-consistent valuation-state sensitivity is required before submission. The data-use rights for the Bloomberg workbook and derived rate outputs must be verified before public release. The main economic cost index and industrial price index use $\pi=.02$; neither the tax regime nor the inflation assumption is a forecast.

'''
s=s[:start]+section+s[end:]
# Add previously computed maintenance comparison on identical grids.
needle=r'\section{Limitations and work remaining before submission}'
sens=r'''\subsection{Previously computed cost and boundary sensitivities}
Table~\ref{tab:maint} uses the archived annual-calendar, 25-point price grid with phase 0 and 7,500 km/year. Holding installation and replacement costs fixed at EUR 1,800 and 700, increasing maintenance has a material effect. A change from constant EUR 100/year to EUR 50 plus .01 per kilometre shifts the estimated petrol-price installation boundary at LPG EUR .80/litre from 1.665 to 1.724 (ten years) and from 1.624 to 1.696 (twenty years). These are pilot boundary estimates from the same spatial mesh, not exact frontiers. The analogous phase-1 boundaries under the new model are 1.725 and 1.697. The previously calculated deterministic age-profile sensitivity (Istat cross-sectional mileage by vehicle age, not individual trajectories) gives twenty-year grid value EUR 7,355.89 versus EUR 6,067.08 at constant 7,500 km; independent variable-mileage validation remains outstanding.
\begin{table}[ht]\centering\caption{Maintenance-only sensitivity with installation and renewal costs fixed; prior session 53 pilot grid.}\label{tab:maint}
\begin{tabular}{lrrr}\toprule Maintenance & Initial EUR/year & $T=10$ & $T=20$\\\midrule
Favourable & 62.50 & 2889.92 & 7087.76\\
Central & 125.00 & 2309.00 & 6067.08\\
Adverse & 212.50 & 1515.21 & 4708.97\\\bottomrule\end{tabular}\end{table}

'''
# Collect only completed new results. Script fails rather than silently fabricate absent rows.
models=['SV','P','SVJ','PJ']; new={}
for m in models:
 for T in (10,20):
  p=O/f'meta_matched_p1_{m}_t{T}.csv'; assert p.exists(),p
  assert (O/f'matched_p1_{m}_t{T}.exit').read_text().strip()=='0'
  new[m,T]=next(csv.DictReader(p.open()))
matched=r'''\subsection{Matched valuation sensitivity using archived fits}
To separate the addition of a jump mechanism from a recalibration of its diffusion component, we use the already estimated four phase-1 $K=12$ parameter vectors from Table~\ref{tab:bic12}. We do not optimize the likelihood again. All valuations use the same annual decision and propagation dates, 25 by 25 price points over log half-width 2.4, 12 variance intervals, 24 integrated-variance groups, the same initial variance one, October price proxy, rate curve and central cost scenario. Jump transitions use the positive symmetric rule. Table~\ref{tab:matched} reports the new pilot computations, including P at the same fitting resolution, not the K24 reference. Thus differences reflect changes in the fitted law, including changes in the volatility coefficients. They do not isolate a causal jump effect or establish convergence of the alternative models.
\begin{table}[ht]\centering\caption{Phase-1 matched K12 calibration sensitivity: hybrid value and immediate-minus-wait action gap in EUR.}\label{tab:matched}
\begin{tabular}{lrrrr}\toprule & \multicolumn{2}{c}{10 years}&\multicolumn{2}{c}{20 years}\\\cmidrule(lr){2-3}\cmidrule(lr){4-5} Model&Value&Gap&Value&Gap\\\midrule
'''
for m in models:
 matched+=m+' & '+' & '.join(f'{float(new[m,T][k]):.2f}' for T in (10,20) for k in ('value','gap'))+r'\\'+'\n'
matched+=r'''\bottomrule\end{tabular}\end{table}
All four grid policies select immediate installation at the reference state. However, the alternative fitted laws produce substantially different valuations, especially at twenty years. The comparison is a pilot sensitivity with no independent simulation bounds for these particular refitted alternatives, no common production-grid check and no new K24 jump calibration. It supplements rather than replaces the separate fixed-coefficient stress test.

'''
s=s.replace(needle,sens+matched+needle)
s=s.replace('a public reproducible discount curve and a refitted matched jump-model sensitivity remain outstanding','public reproducibility of the discount input, and independent validation and finer estimation-resolution checks for the matched jump alternatives remain outstanding')
s=s.replace(r'\begin{thebibliography}{99}',r'''\section*{Reproducibility and data availability (internal draft)}
The private cumulative archive preserves raw MASE files, cleaned price panels, archived estimation and numerical code, parameters, logs and previous versions of the theoretical development. In the current archive, the data preparation and earlier rate calibration are in sessions 13--15 and 17--21, the selected model and alternative fits in session 26, the independent benchmark and hybrid validation in sessions 27--46, and the current economic inputs and stopping results in sessions 50--55. The submission package must expose a legally redistributable subset, record the exact input/parameter versions, and provide executable commands for the published tables. The current archive is not intended for public redistribution, because it contains privately licensed market data. The internal evidence register identifies individual sources and distinguishes historical exploratory from current reference runs.

\begin{thebibliography}{99}
\bibitem{reindorp} Reindorp, M., Fu, M. C. (2011). Capital renewal as a real option. \emph{European Journal of Operational Research}, 214(1), 109--117. \url{https://doi.org/10.1016/j.ejor.2011.03.042}.
\bibitem{decamps} D\'ecamps, J.-P., Mariotti, T., Villeneuve, S. (2006). Irreversible investment in alternative projects. \emph{Economic Theory}, 28(2), 425--448. \url{https://doi.org/10.1007/s00199-005-0629-2}.
\bibitem{gryglewicz} Gryglewicz et al. (2008). Finite project life and uncertainty effects on investment. \emph{Journal of Economic Dynamics and Control}. \url{https://doi.org/10.1016/j.jedc.2007.10.003}. Bibliographic details to be checked against the original before submission.
\bibitem{mase} Ministero dell'Ambiente e della Sicurezza Energetica. Prezzi dei carburanti, open data. \url{https://sisen.mase.gov.it/dgsaie/open-data}.
\bibitem{hicp} Eurostat, via FRED. Harmonized Index of Consumer Prices: All Items for Italy, CP0000ITM086NEST. \url{https://fred.stlouisfed.org/data/CP0000ITM086NEST}. Archived transcription through October 2026.
''')
(O/'manuscript55.tex').write_text(s)
print('wrote',O/'manuscript55.tex')
