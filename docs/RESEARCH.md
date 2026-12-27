# Research basis and implementation boundaries

The scanner translates published research into measurable features, not universal trading rules. Most cited studies examine coordinated pump events or equity-market microstructure, not Kraken Futures gradual plus/minus 10 percent paths. Every threshold and combination therefore requires venue-specific chronological validation.

## Pattern A — order-flow toxicity and VPIN
Easley, Lopez de Prado and O'Hara introduced VPIN as a volume-time order-flow-toxicity measure using buy/sell classified volume. The implementation uses Kraken taker-side trade classification and equal-volume buckets. VPIN is a context feature, never a direction vote by itself.

Important counter-evidence: Andersen and Bondarenko report that VPIN's apparent forecasting value can be mechanically related to trading intensity and that it may not predict volatility robustly. The scanner must compare VPIN against simpler volume and imbalance baselines and test incremental out-of-sample value before assigning it weight. The user's target is not pump-origin classification or a fixed pre-announcement lead: rank all qualifying long/short candidates and flag the ten strongest pre-move anomaly leaders in each direction for a further >10% move over the next 12 hours. A candidate must be detected before material expansion; only a small initial price move is tolerated by the current pre-move gate.

## Pattern B — high-frequency pump/dump early detection
Fantazzini and Xiao (2023) study high-frequency pump/dump detection with 30-second chunks and a 1-hour moving window, reporting an experimental setup that flags events up to about 60 minutes before public announcement. This is not a guaranteed lead time and was not a Kraken Futures gradual-move study. It motivates short-interval trade intensity, volume acceleration and early-warning labels; the scanner now aggregates live trades into completed 30-second bars and compares them with the contract's own 1-hour and up-to-7-hour rolling history.

## Pattern C — high-frequency price jumps and liquidity
Market-microstructure research motivates measuring discontinuous price changes together with spread, depth, trade intensity and signed order flow. The scanner records largest-bar contribution, realized volatility, retracement, top-of-book OFI and depth/spread risk. A static book snapshot is not treated as OFI.

## Pattern D — small and less-liquid asset susceptibility
Charfeddine and Mahrous (2024) report associations between pump-event likelihood and lower market capitalization/volume, social attention, developer activity, exchange count and market volatility. Kraken Futures alone does not provide all those variables. The first implementation uses within-universe 24h quote-volume percentile, spread and depth as liquidity proxies. Market capitalization and social/developer attention remain unavailable until a separately validated source is integrated; they are not fabricated.

## Additional evidence: post-pump reversals
Li, Shin and Wang document short-lived price/volume/volatility episodes followed by rapid reversals. This motivates separate suspected-pump/dump and exhaustion-watch event classes instead of mixing them with gradual sustained candidates.

## Primary references
1. Easley, D., Lopez de Prado, M., and O'Hara, M. (2012). Flow Toxicity and Liquidity in a High Frequency World. Review of Financial Studies. https://www.stern.nyu.edu/sites/default/files/assets/documents/con_035928.pdf
2. Andersen, T. G., and Bondarenko, O. (2014). VPIN and the Flash Crash. Journal of Financial Markets, 17, 1–46. https://doi.org/10.1016/j.finmar.2013.05.005
3. Fantazzini, D., and Xiao, Y. (2023). Detecting Pump-and-Dumps with Crypto-Assets: Dealing with Imbalanced Datasets and Insiders' Anticipated Purchases. Econometrics, 11(3), 22. https://doi.org/10.3390/econometrics11030022
4. Charfeddine, L., and Mahrous, A. (2024). What drives cryptocurrency pump and dump schemes: Coin versus market factors? Finance Research Letters, 67, 105861. https://doi.org/10.1016/j.frl.2024.105861
5. Li, T., Shin, D., and Wang, B. (2025 online publication). Cryptocurrency Pump-and-Dump Schemes. Journal of Financial and Quantitative Analysis. https://www.cambridge.org/core/journals/journal-of-financial-and-quantitative-analysis/article/abs/cryptocurrency-pumpanddump-schemes/97149DCD519BAF838F269F98DC76D682

## Implementation cautions
- VPIN is a candidate toxicity feature and must be benchmarked against volume, trade count and signed imbalance.
- Social/media and market-cap factors are intentionally absent from the live scanner until reliable data sources and timestamped historical archives are available.
- Pump/dump labels and gradual plus/minus 10 percent labels are distinct tasks. Do not train on coordinated pump labels and claim that the model predicts organic gradual moves.
- A 30–60 minute lead time is not a selection requirement. Evaluate it as a descriptive metric only; primary evaluation is the 12-hour forward continuation outcome, including candidates detected after an initial 5% move.
- Use chronological splits with an embargo at least as long as the forward label horizon. Random splits leak overlapping future paths.


## Candidate-selection objective and current validation boundary

The research target is the first +10% or -10% barrier within 3–12 hours after a decision timestamp. Pump-announcement classification, scheduled target-coin prediction and this continuation task are different labels; results from one must not be reported as performance on another. Pump and dump outcomes are evaluated separately.

The live implementation now includes the published 30-second/1-hour participation feature geometry and its 3-sigma abnormal-volume screen. The study's fitted Random Forest is not transferred to Kraken. Directional flow cutoffs, feature weights, family scores and final alert ranking remain experimental until trained and evaluated with chronological Kraken Futures labels and an untouched holdout. The earlier weighted ten-indicator score is not a validated detector and must not be treated as one.

## Research-to-implementation protocol (operational specification)

### 1. Collection cadence and retention

The literature supports event-level/high-frequency features rather than relying only on hourly OHLCV. The scanner therefore separates capture cadence from decision cadence:

- **Continuous capture (event-driven):** subscribe to Kraken Futures trade and checksum-validated L2 book streams for every eligible contract. Preserve exchange timestamps, trade IDs, aggressor side, price, quantity, book best bid/ask, depth and update validity. Do not sample away individual trades before aggregation.
- **30-second feature bars:** aggregate trades into 30-second OHLCV bars plus buy/sell volume, buy/sell trade counts, large/rush-trade count, median trade size and inter-trade-time statistics. The 30-second interval is motivated by Fantazzini & Xiao (2023), who used 30-second chunks with a one-hour moving window; La Morgia features summarized in Rajaei & Mahmoud (2023) use short chunks and moving windows, with 25-second chunks and a 7-hour window performing well in one experiment. These settings are research starting points, not Kraken-specific optimums.
- **Decision cycles:** recompute fast anomaly features every 1 minute; refresh the consolidated candidate ranking every 5 minutes. Keep daily leaders as a rolling daily cohort, and publish changes only when rank/eligibility materially changes or at the daily report. Continuous stream capture must not wait for the next scan.
- **Rolling feature windows:** calculate 30-second chunk features over 1-hour, 3-hour and 7-hour windows; maintain 1-minute and 5-minute rollups for short confirmation; use 15-minute context to distinguish sustained pressure from isolated bursts. Compare each contract with its own rolling baseline and, after sufficient history, same-time-of-day baselines. Do not use a single global volume threshold across coins.
- **REST refresh:** refresh instrument metadata and 24-hour ticker/funding/OI snapshots on a slower 5-minute cadence. Use the live stream as the primary source for trades and L2. REST order-book/candle calls are recovery or validation paths, not a per-minute bulk polling loop. Record freshness and missingness for every field.
- **Retention:** persist raw trades (or lossless compact trade records), book-derived feature events, 30-second bars and all rollups with exchange timestamps. Keep enough history for at least 7-day same-time-of-day baselines and walk-forward research; 30 days is preferred for initial regime coverage. If raw book updates cannot be retained economically, persist per-30-second OFI, depth imbalance, spread, depth depletion/replenishment and update counts.

### 2. Feature families to collect

**A. Abnormal participation (short chunks + rolling baseline)**
- Relative traded volume and robust z-score / median-MAD score.
- Relative number of trades and buy/sell trade counts.
- Acceleration and dispersion of volume/trade counts across consecutive 30-second chunks.
- Rush/aggressive trade count and notional share; median and upper-quantile trade size.
- Inter-trade-time contraction and burstiness.
- Price range/return dispersion within each chunk.
These map directly to the short-chunk features summarized in the 2023 survey: moving mean/standard deviation of rush orders, trade counts, volume and price statistics. Volume, trade count and rush-order count are correlated; combine them as one participation family rather than adding them as independent votes.

**B. Signed order flow and toxicity**
- Taker buy/sell volume and notional imbalance.
- CVD slope and change-of-slope over 1m/5m/15m.
- Trade-flow imbalance over multiple windows.
- VPIN from stable equal-volume buckets, with bucket size and number of completed buckets recorded.
- L2 OFI, bid/ask depth imbalance, spread change and depth depletion/replenishment.
Trade-flow imbalance deserves priority over a single aggregate book imbalance: Silantyev (2019) found trade-flow imbalance explained contemporaneous crypto price changes better than aggregate order-flow imbalance in the studied perpetual contract. VPIN is a toxicity/context feature, not a directional vote; compare its incremental value against simple signed flow and volume baselines.

**C. Derivatives and squeeze context**
- Open-interest change over 5m/15m/1h and its interaction with price direction.
- Funding level and change relative to the contract's own history.
- Liquidation buy/sell notional and burst rate when the public feed exposes it.
OI expansion alone is not bullish or bearish. Interpret it with signed flow and price response; falling OI during a directional move may indicate position closure rather than new participation.

**D. Price response and pre-move state**
- Realized volatility, high-low range, short-horizon returns and jump contribution.
- Price response per unit of signed flow (impact/absorption proxy).
- Path persistence, path efficiency, retracement and failed-breakout frequency.
- Relative strength versus BTC and versus the Futures universe.
The key pre-move pattern to test is **participation/flow abnormality rising while price has not yet expanded materially** (possible absorption), followed by sustained signed flow, derivatives confirmation and then price response. Treat this as a testable sequence, not a universal rule.

**E. Liquidity and data quality**
- Spread, executable depth at multiple levels, depth imbalance and rapid depletion.
- Book checksum validity, stream lag, trade-feed lag, missing intervals and ticker age.
- Thin liquidity is a risk/context feature, not automatic evidence of a pump. A stale or invalid feed blocks ranking rather than being interpreted as quiet activity.

### 3. Candidate patterns to test (long and short symmetrically)

1. **Quiet accumulation/distribution:** price range remains compressed while trade count, rush-order activity and signed flow rise above the coin's baseline.
2. **Flow divergence / absorption:** persistent buy (or sell) imbalance with muted price response and stable/replenishing opposite-side depth. This may indicate absorption; verify with subsequent price response rather than assuming direction.
3. **Participation acceleration:** consecutive 30-second chunks show increasing activity, with positive persistence rather than one isolated spike.
4. **Derivatives confirmation:** OI expansion accompanies the aligned signed flow; funding/crowding and liquidation context are used as risk modifiers.
5. **Early price confirmation:** price begins to respond in the same direction, but the path is not yet dominated by one extreme bar and retracement remains controlled.
6. **Exhaustion / false positive:** activity spikes but signed flow flips, price impact decays, depth disappears, spread widens sharply, or retracement accelerates. Penalize or suppress such candidates.

### 4. Selection model and research discipline

- Generate separate long and short feature vectors for every eligible contract, then rank the complete Futures universe. The top-ten cohort is a market-wide leader flag, not an output cap.
- Start with interpretable per-family anomaly scores and sequential pattern rules. Then compare regularized logistic regression, Random Forest and gradient-boosted trees (e.g. XGBoost/LightGBM) against simple baselines. Do not jump directly to a deep model.
- Pump labels are not interchangeable with future +10% continuation labels. Train/evaluate the primary task on whether the first +10% or -10% barrier is reached within 12 hours from each decision timestamp, with competing-direction and adverse-excursion labels. Record first-touch time and maximum adverse excursion.
- Severe events are rare. Preserve the natural class prevalence in validation; use class weights or carefully controlled training-only resampling if needed. Do not balance the test set. Tune the alert threshold on validation data, not on the final test period.
- Use chronological walk-forward splits with at least a 12-hour purge/embargo. Evaluate precision, recall, F1, balanced accuracy, false-alert rate, coverage, lead time, adverse excursion and calibration. Compare feature-family ablations to prove each family adds out-of-sample value.
- Use no future-derived labels/features in live ranking. Until a model is trained and calibrated on Kraken Futures data, display a transparent evidence rank, not a probability.

### 5. Evidence and limits

- Fantazzini & Xiao (2023), *Econometrics*: 30-second chunks, a one-hour moving window and a Random Forest were effective in their Binance/Pumpolymp sample of 351 pump signals; they report detection as early as 60 minutes before announcements. This motivates our sampling design but does not guarantee a 60-minute lead on Kraken.
- Rajaei & Mahmoud (2023), *Future Internet* survey: summarizes short-chunk features (rush-order, trade-count, volume and price means/standard deviations) and reports different optimal chunk/window settings across studies. This supports testing multiple windows rather than hard-coding one universal interval.
- Silantyev (2019), *Digital Finance*: trade-flow imbalance was more informative for contemporaneous price changes than aggregate order-flow imbalance in the studied crypto perpetual market. This supports prioritizing signed trades and treating L2 OFI as complementary.
- Nghiem et al. (2021), *Expert Systems with Applications*: market signals were more predictive than administrative social signals in their pump-target forecasting experiments; performance changed with market conditions. This supports making exchange-native market data the core and monitoring regime drift.
- Kitvanitphasu et al. (online 2025 / issue 2026), *Research in International Business and Finance*: reports that VPIN significantly predicts future Bitcoin price jumps in its high-frequency study. This is promising but asset- and sample-specific; VPIN must earn weight through Kraken-specific ablation tests.


6. Rajaei, M. J., and Mahmoud, Q. H. (2023). A Survey on Pump and Dump Detection in the Cryptocurrency Market Using Machine Learning. Future Internet, 15(8), 267. https://doi.org/10.3390/fi15080267
7. Silantyev, E. (2019). Order flow analysis of cryptocurrency markets. Digital Finance, 1, 191–218. https://doi.org/10.1007/s42521-019-00007-w
8. Nghiem, H., Muric, G., Morstatter, F., and Ferrara, E. (2021). Detecting cryptocurrency pump-and-dump frauds using market and social signals. Expert Systems with Applications, 182, 115284. https://doi.org/10.1016/j.eswa.2021.115284
9. Kitvanitphasu, A., Kyaw, K., Likitapiwat, T., and Treepongkaruna, S. (2026). Bitcoin wild moves: Evidence from order flow toxicity and price jumps. Research in International Business and Finance, 81, 103163. https://doi.org/10.1016/j.ribaf.2025.103163


## Pattern E — Bitcoin transmission, regime and coin-specific dependence

Bitcoin must be included as a market-wide conditioning variable, but not as a universal hard gate. Empirical findings support time-varying and asymmetric transmission: Demir et al. (2021) report that short-run BTC price decreases can affect altcoins more strongly than increases; Qiao, Zhu and Hau (2020) find positive co-movement across short and long horizons and medium-term BTC return/volatility leadership in their sample; volatility-spillover research also finds that BTC-to-altcoin transmission differs by coin and bull/bear regime. More recent high-frequency work (Kurihara & Matsumoto, 2026) explicitly studies lagged BTC-to-altcoin price transmission.

Translate these findings into per-scan features:
- BTC return/trend at 15m, 1h, 4h and 12h, based only on completed 5m candles.
- BTC 1h realized volatility and largest 5m return as market shock context.
- Per-contract rolling 12h beta and correlation, estimated from timestamp-aligned 5m returns; require at least 24 paired observations and report sample count.
- Per-contract 1h residual relative strength: asset return minus estimated beta times BTC return. Also retain simple relative return for transparent comparison.
- A directional BTC-transmission score for each candidate side. It modifies rank but is not a hard veto and is not an independent coin-specific confirmation.
- Asymmetric downside treatment is a research-informed initial hypothesis, not a fixed truth: apply a modest stronger sensitivity to negative BTC shocks and validate/ablate it on Kraken Futures walk-forward data.

Do not assume all altcoins share one beta or correlation. Missing BTC history is neutral/missing, never a fabricated score. BTC trend and VPIN context cannot satisfy the pre-move activity-plus-order-flow eligibility requirements by themselves. Compare BTC-adjusted ranking with a no-BTC baseline and measure performance separately in bullish, bearish, neutral and high-volatility BTC regimes.

Primary BTC transmission references:
- Demir, E., Simonyan, S., García-Gómez, C.-D., and Lau, C. K. M. (2021). The asymmetric effect of bitcoin on altcoins: evidence from the nonlinear autoregressive distributed lag (NARDL) model. Finance Research Letters, 40, 101754. https://doi.org/10.1016/j.frl.2020.101754
- Qiao, X., Zhu, H., and Hau, L. (2020). Time-frequency co-movement of cryptocurrency return and volatility: Evidence from wavelet coherence analysis. International Review of Financial Analysis, 71, 101541. https://doi.org/10.1016/j.irfa.2020.101541
- Kurihara, T., and Matsumoto, T. (2026). Price Transmission from Bitcoin to Altcoins: High-Frequency Evidence and Implications for Trading Strategy. Asia-Pacific Financial Markets. https://doi.org/10.1007/s10690-026-09589-z
- On the Risk Spillover from Bitcoin to Altcoins: The Fear of Missing Out and Pump-and-Dump Scheme Effects (2023). Journal of Risk and Financial Management, 16(1), 41. https://doi.org/10.3390/jrfm16010041


The implementation also conditions the interpretation of each coin's participation anomaly on BTC's contemporaneous relative-volume/trade-count context and passes BTC taker notional imbalance, trade imbalance, OFI, CVD delta and VPIN as market-wide context. If BTC-wide activity is elevated, a coin's activity score is partially discounted unless its own activity exceeds the BTC-wide move. BTC taker flow contributes to the direction-relative market-context modifier; it cannot satisfy the coin's own order-flow confirmation requirement. These are interpretable initial rules and must be compared against unconditioned features in walk-forward ablations.


## Refined primary objective — daily top-ten pre-move discovery

The production objective is not to detect every small fluctuation and not to rank contracts after they have already completed most of their move. Each daily cycle must independently rank up to ten **long** and up to ten **short** candidates, based on unusually large, instrument-relative changes in participation and market microstructure **before the main move**. Ten is a maximum ranked cohort per direction, not a quota: fewer candidates are returned when the evidence is weak.

The primary supervised outcome is a first-touch move of at least +10% or -10% within the next 12 hours, with 3h and 6h outcomes as intermediate labels. A same-bar two-sided touch is ambiguous and must be excluded from directional scoring. Features are timestamped at decision time; no future information may enter feature construction or ranking.

The pre-move feature priority is:
1. Abnormal traded notional/volume and trade count versus the contract's own recent and same-time-of-day baseline, including robust median/MAD surprise and acceleration across 30-second/1-minute chunks.
2. Aggressor-side trade imbalance, CVD slope/acceleration, large-trade/rush-order concentration and inter-trade-time contraction.
3. L2 OFI, spread and depth depletion/replenishment, with checksum and feed-quality validation.
4. Liquidation notional/burst relative to that contract's own history, OI change and funding/crowding context. Liquidations are not assumed to be available or directional unless the public stream provides reliable side classification.
5. BTC conditional transmission and coin-specific excess participation; BTC is contextual, not a hard veto.

A small initial price movement is allowed, but a candidate that has already expanded materially is not a pre-move alert. The live gate is deliberately anomaly-focused; exact numeric cutoffs are provisional and must be selected only using training/validation folds, then frozen before the out-of-sample test. The current implementation's initial gates are engineering hypotheses, not validated optimal thresholds.

The replay must compare: volume-only; volume plus trade-count; volume plus signed taker flow; addition of large-trade/rush features; addition of L2 OFI/depth; addition of liquidation/OI/funding; and BTC-conditioned versus unconditioned ranking. Report precision, recall, false-alert rate, F1, balanced accuracy, number of candidates per day, top-ten hit rate in each direction, and time from first alert to target touch. Separate results by BTC bullish/bearish/neutral regimes and by long/short. Do not claim production success until these ablations are run on timestamped Kraken Futures data with delisted/expired contract survivorship bias addressed.


## Kraken Futures source coverage and retrospective limits

Kraken's public market-history API exposes timestamped public execution events (including maker/taker order direction, quantity and price) and public order events (including order placement/cancellation records). The research collector uses these to build taker-flow and signed placement/cancellation-pressure features around selected event windows. These order-event aggregates are not a full historical L2 reconstruction.

The live Futures WebSocket trade feed separately exposes a trade `type` such as `fill` or `liquidation`. The published historical public execution-event schema does not expose that live `type` field. Therefore liquidation-specific historical tests for the prior week cannot be honestly claimed from this public history endpoint; the scanner must retain timestamped liquidation WebSocket events prospectively and test their incremental value on later walk-forward windows.

Official API references:
- Public executions: https://docs.kraken.com/api-reference/market-history/get-public-execution-events
- Public order events: https://docs.kraken.com/api-reference/market-history/get-public-order-events
- Futures WebSocket trade feed: https://docs.kraken.com/exchange/api-reference/futures-websocket/trade


## Direct implementation of the published short-chunk pump features

The live activity engine now calculates the primary feature geometry described by Fantazzini & Xiao (2023), rather than treating a large-trade percentile as equivalent to a rush order:

- Chunk size: **30 seconds**.
- Primary rolling window: **60 minutes = 120 completed chunks**.
- Sensitivity window: **7 hours = 840 completed chunks**; it is context only and does not replace the primary window.
- Rush order: executions sharing the same exchange millisecond are grouped and their quantities summed. This is an exchange-data proxy for an instantly executed market order, following the paper's operational definition; it is not an exchange-provided order ID.
- Per-window regressors: mean and population standard deviation of rush-order volume, rush-order count, trade count, traded volume, and closing price. Relative closing-price dispersion is also retained.
- Time features: cyclical hour/minute encodings from the first observed trade in the current chunk.
- Abnormal-volume screen: a current completed 30-second volume or rush-volume observation at least **3 standard deviations** above the preceding 120-chunk distribution. The current chunk is excluded from its own baseline. This is the paper's simple 3-sigma screening rule, not a learned probability threshold.
- Missingness: a rush-order signal is unavailable unless the trade buffer covers the entire 60-minute window. Missing rush data is never replaced with zero. Volume/trade-count candle features may remain available independently.

The published paper's actual classifier is a Random Forest trained on its own Binance pump-announcement labels. We have **not** copied its fitted coefficients or claimed its reported performance transfers to Kraken. The 3-sigma volume screen is the only numeric threshold directly carried over from the cited paper. Remaining model cutoffs, directional-flow conditions, score weights and alert ranking require chronological Kraken training/holdout calibration; until that replay is complete, they remain experimental and must not be described as research-validated.

The SIGMOD 2023 target-coin study is a separate task: its sequence model relies on Telegram channel history and three-day coin statistics, and cannot be reproduced from Kraken trades alone. Its findings are used as context only, not as evidence for a Kraken live threshold.


## Explicit rule thresholds and experimental boundaries

The live final-candidate gate is direction-separated. The directly paper-sourced
participation condition is a one-sided 3-sigma abnormality in completed 30-second
volume or trade-count chunks against the preceding 120 chunks (one hour);
same-millisecond rush-order volume can qualify only with full trade-buffer
coverage. The current chunk is excluded from its own baseline.

The directional taker-flow condition currently uses a one-sided 3 robust-sigma
deviation from the contract's own rolling 60-second flow baseline, plus a
same-direction current notional imbalance. This is a transparent statistical
hypothesis, not a threshold reported by Fantazzini & Xiao; it is experimental
until evaluated on chronological Kraken Futures labels. CVD imbalance and
buy/sell ratio are correlated views of the same trades and count as one family.

Quiet compression is measured as the immediately preceding complete 1-hour realized volatility
relative to the median of the seven immediately preceding complete 1-hour blocks.
A ratio at or below 1.0 is recorded as compression context, not a mandatory
signal gate. The detector also reports directional absorption proxies, aligned
price-path horizons and OI/funding context; none are silently counted as
independent directional votes. The rule gate is not a probability model, and
its performance is not established until a chronological, embargoed walk-forward
and untouched holdout are green for Pump and Dump separately.


## Six-family live detector output (main)

The live decision path now evaluates and persists a six-family evidence vector
for both Pump and Dump on every scanned contract:

1. **Trade flow:** CVD/taker imbalance, buy-sell notional ratio, own-baseline
   robust deviations, signed notional imbalance and CVD delta. Correlated
   measures from the same trade stream remain one family.
2. **Abnormal participation:** 30-second/1-hour volume and trade-count
   3-sigma screens, same-millisecond rush-order volume (only with full
   one-hour trade coverage), rush concentration, recent trade size versus
   the instrument's own median, and inter-trade timing.
3. **Order-book liquidity:** checksum-valid incremental OFI, bid/ask depth
   imbalance and changes, opposing-side depth depletion, absorption proxy,
   spread and minimum-side depth. Invalid or missing L2 inputs remain
   unavailable rather than becoming zero.
4. **Volatility/compression:** preceding completed-hour realized volatility
   relative to the preceding seven completed hourly blocks, plus realized
   volatility by 3h/6h/12h path. Compression is context, not a directional vote.
5. **Price behavior:** aligned net return, signed persistence, path efficiency,
   retracement and largest-bar contribution over 3h/6h/12h.
6. **BTC and derivatives context:** BTC multi-horizon returns/trend, rolling
   beta/correlation, coin-specific residual strength and BTC taker imbalance;
   OI changes, funding and side-classified liquidation notional.

All six families are attached to the live candidate as research_families.
The complete Pump/Dump assessment is also saved in each event as
research_family_assessment. The continuous workflow emits a compact
research_six_family_status object for every scanned contract, including
contracts that do not qualify, so missing coverage and rejected patterns are
visible in the live job logs.

The initial hard eligibility gates remain deliberately explicit:
- participation must pass the published 30s/1h one-sided 3-sigma screen;
- signed taker flow must pass the experimental own-baseline 3 robust-sigma
  screen and agree with current signed notional imbalance.

Checksum-valid OFI and aligned price-path persistence add independent
corroboration when present. Compression, BTC regime, OI and funding remain
contextual because the cited research does not establish universal
directional cutoffs for them. The six-family vector is not a probability.
Missing families are reported as unavailable; they are not imputed as negative
evidence. The new family outputs are instrumented for prospective observation,
not yet a claim of improved out-of-sample predictive performance.

## Explicit per-contract threshold contract (live detector)

Every contract is evaluated independently in both directions. The feature values and baselines are contract-specific; no global volume or trade-size cutoff is shared across symbols.

| Family / feature | Numeric trigger | Baseline / interpretation | Evidence status |
|---|---:|---|---|
| 30s volume / trade count / rush volume | one-sided Z >= 3.0 | Completed 30s chunks; current chunk compared with the preceding 120 chunks (1h); rush values require full trade-history coverage | The 30s/1h feature geometry is from Fantazzini & Xiao (2023); the paper discusses prevalence-based probability thresholds for its fitted classifier. The 3-sigma screen is an explicitly cited simple anomaly screen, not the paper's fitted RF threshold. |
| Taker CVD / buy-sell ratio | direction-aligned own-baseline robust Z >= 3.0 AND signed notional imbalance > 0 | Per-contract rolling taker-flow baseline; Pump uses positive alignment, Dump negative alignment | Robust-Z feature method is research-motivated. The 3 robust-sigma cutoff is an operational anomaly cutoff, not a universal threshold reported by the cited P&D paper. It must remain labeled as such until Kraken walk-forward calibration. |
| L2 OFI / depth imbalance | direction-aligned value > 0 | Checksum-valid live order book only | Sign is directional confirmation; no magnitude cutoff is claimed by the cited P&D studies. |
| Opposing-side depth change | < 0 | Per-contract previous valid book snapshot | Contextual liquidity-pull proxy, not spoof detection; no published universal magnitude threshold. |
| Volatility compression | latest completed-hour realized volatility / median of preceding seven completed hours <= 1.0 | Each contract's own seven-hour baseline; the ignition chunk is excluded | Relative within-symbol threshold, not a universal volatility value. |
| Price response | direction-aligned return > 0 AND direction-aligned persistence > 0 | 3h/6h/12h path metrics | Sign-only confirmation; no arbitrary minimum return is presented as a paper result. It is not required to label a signal as already +10%. |
| BTC, OI, funding, liquidation | measured numerically; no hard numeric trigger | Market/derivatives context | Context only until sufficient direction-separated Kraken evidence validates a threshold. |

Pump and Dump use separate signed evaluations and independent eligibility states. A Pump alert cannot be produced by negative flow and a Dump alert cannot be produced by positive flow. CVD, buy/sell ratio and notional imbalance are correlated observations from one taker stream and count as one family. Missing or stale data is unavailable, never converted to zero or a pass.

### Alert semantics and scientific boundary

A live research-pattern trigger requires (a) the per-contract abnormal-participation threshold and (b) the direction-aligned per-contract taker-flow threshold. OFI and price-path signs are separately reported corroborations; compression is a pre-move context; BTC and derivatives remain context-only. On each scan, the detector emits numeric readings, threshold values, pass/fail states and direction-specific rejection reasons. Telegram alerts include the threshold contract alongside measured values.

Important: the cited literature does not publish a universal numeric threshold for every feature family. In particular, it does not justify invented numeric cutoffs for OI, funding, OFI magnitude, large-trade ratio, or BTC regime. Such cutoffs are deliberately not fabricated. The 3.0 robust-Z taker-flow cutoff is explicitly marked operational/experimental, not represented as a paper-reported threshold. The live detector therefore has transparent numeric triggers, but its Kraken precision/recall and ability to predict a subsequent +/-10% move within 3-12 hours still require independent chronological validation; successful unit tests do not establish predictive quality.


## Live threshold episodes and forward outcome accounting

Every successfully delivered Telegram Pump or Dump signal is retained as its own directional episode. A merely ranked candidate is not counted as an alert. The signal ledger stores the symbol, direction, sent timestamp, entry reference price, threshold contract, observed six-family evidence, stable threshold fingerprint and a signal ID linked to the sent-alert history. Distinct sent signals for the same symbol/direction receive distinct records; retrying the same signal timestamp is idempotent.

The rolling taker-flow baseline (notional imbalance and buy/sell notional ratio) is checkpointed per symbol in SQLite and restored on scanner restart. The baseline remains contract-specific; missing values are not imputed as zero.

For each delivered signal, the scanner records the first available market price at or after +3h, +6h and +12h (within a five-minute tolerance). Pump mark-to-market return is future price / entry price - 1; Dump return is entry price / future price - 1. It also records maximum favorable and adverse excursions and whether a 10% favorable excursion was reached. These are hypothetical gross directional returns, not executed trading PnL: fees, funding paid, slippage and fill quality are not included. The Telegram command `نتایج هشدارها` or `/signalresults` displays the ten latest delivered signals individually, including entry price and pending/measured/unavailable 3h, 6h and 12h outcomes. The command `عملکرد آستانه‌ها` or `/thresholds` reports measured, pending and unavailable observations, mean directional return and 10% target-hit rates separately by symbol, Pump/Dump, threshold fingerprint and each actually crossed participation/flow indicator. Missing future prices are explicitly counted as unavailable rather than treated as wins or silently discarded. If several core thresholds cross together, the same episode is attributed to each crossed indicator; this is a conditional association, not a causal or independent-effect estimate.

A threshold fingerprint groups episodes sharing the same numerical threshold contract. Outcome statistics remain observational until enough independent episodes mature; they must not be interpreted as calibrated probability or proof of profitability. The 3-sigma 30s/1h participation screen is supported by Fantazzini & Xiao (2023); the 3 robust-sigma taker-flow cutoff remains explicitly operational/experimental, not a universal paper-reported value. Chronological out-of-sample validation is still required before changing production thresholds.
