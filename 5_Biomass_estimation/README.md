# 5. Biomass estimation

Run `5_Biomass_estimation.ipynb` after completing 4.1–4.4. The notebook follows steps 5.1–5.8 of the workflow in its subsections 4.1–4.8. The first two sections follow the conventions of the preceding notebooks.

## Inputs

- Module 4: `pointIndex.parquet`, `pointInputs.npz`, `pointWeather.parquet`, `endpoints.parquet` and `observedBiomass.parquet`.
- Module 2: the final configuration and auxiliary normalization files used by the compact Module 3 dataset.
- Module 3: the compact dataset configuration, the four completed primary Seq2Seq seed-42 model pairs and their manifests, and the frozen 3.5.1 reference protocol. The other completed seeds, the parametric curve and LightGBM models are included when available and recorded in modelCoverage.csv.

The package reuses the project TensorFlow/Keras inference and benchmark functions. No weights or normalization parameters are fitted here. The most recent Module 4 GPS-based acquisition requires no further satellite download. For missing historical radiation series, NASA POWER requests are enabled by default. The historical cache can also use the existing rad_hist files from the previous analysis (set legacyHistoryCache in the notebook). The requested historical period is 1981–2023; consult historicalRadiationCoverage.csv for actual valid coverage. Historical missing values are omitted from climatological averages, and missing required calendar days are errors.

## Scientific basis and fixed parameters

The following literature-based parameters are entered explicitly in the next cell and held fixed across both Test seasons and all estimation scenarios.

| Parameter | Value | Scientific basis |
|---|---:|---|
| fAPARg coefficient | 0.013 | Pellegrini et al. (2020), Table 5, Sentinel-2 at 10 m |
| fAPARg exponent | 4.48 | Same published wheat regression |
| PAR fraction of incident shortwave radiation | 0.48 | Christensen and Goudriaan (1993); Mokhtari et al. (2021), as cited in the manuscript |
| RUE | 2.50 $\mathrm{g\,MJ^{-1}}$ absorbed PAR | Fixed study reference close to 2.60 ± 0.04 reported for three barley cultivars by Goyne et al. (1993) |
| Mass conversion | 10 | 1 $\mathrm{g\,m^{-2}}$ = 10 $\mathrm{kg\,ha^{-1}}$ |

No destructive biomass observations are used to fit these constants in this workflow. The historical selection chronology has not been independently established. See the references at the end of this notebook.

### NDVI to green fAPAR

Pellegrini et al. (2020), Table 5, fitted the following exponential relationship between Sentinel-2 NDVI at 10 m and the fraction of photosynthetically active radiation absorbed by green wheat canopy tissue:

$$
\mathrm{fAPAR}_g = 0.013\,e^{(4.48\times\mathrm{NDVI})}
$$

The published regression had $R^2=0.89$ ($n=158$); jackknife validation yielded $R^2=0.88$ and RMSD = 0.09. Those results refer to wheat. We adopt the coefficients without refitting and transfer the relationship to barley at the 20 m ESU support. Daily NDVI and fAPARg are bounded to [0,1] in the implementation; clipping is a separate physical constraint, not a modification of the published coefficients.

Source: [Pellegrini et al. (2020), Table 5](https://doi.org/10.1002/csc2.20129).

### Incident PAR

Incident PAR (400–700 nm) is approximated as a constant fraction of global incident shortwave radiation, following the references cited in the manuscript (Christensen and Goudriaan, 1993; Mokhtari et al., 2021):

$$
\mathrm{PAR}_{p,d}=0.48\,R_{s,p,d}
$$

The factor 0.48 is dimensionless; it approximates the energy fraction within the PAR waveband. Both radiation terms are expressed in $\mathrm{MJ\,m^{-2}\,d^{-1}}$. The conversion is not fitted to the sampled barley fields.

### Daily absorbed PAR

Following the green-canopy radiation framework of Pellegrini et al. (2020), daily absorbed PAR is:

$$
\mathrm{APAR}_{p,d}=\mathrm{PAR}_{p,d}\,\mathrm{fAPAR}_{g,p,d}
$$

Here $p$ denotes the sampling point and $d$ the day after sowing. APAR is expressed in $\mathrm{MJ\,m^{-2}\,d^{-1}}$.

### Accumulated APAR

$$
\mathrm{AAPAR}_{\mathrm{Z}_{65},p}=\sum_{d=0}^{D_{\mathrm{Z}_{65},p}}\mathrm{APAR}_{p,d}
$$

AAPAR is expressed in $\mathrm{MJ\,m^{-2}}$, summing daily APAR from sowing through the observed anther extrusion date, both included. $D_{\mathrm{Z}_{65},p}$ is the observed days after sowing at $Z_{65}$. The cumulative series is also used for the endpoint sensitivity analysis and Module 6.

### Aboveground biomass

Accumulated absorbed radiation is related to dry matter production through the radiation-use framework (Monteith, 1977; Calera et al., 2004; Campoy et al., 2023):

$$
\widehat{\mathrm{AGB}}_{\mathrm{Z}_{65},p}
=10\,\mathrm{RUE}\,\mathrm{AAPAR}_{\mathrm{Z}_{65},p}
$$

RUE is fixed at 2.50 g dry aboveground biomass $\mathrm{MJ^{-1}}$ absorbed PAR, a literature-based study reference close to the 2.60 ± 0.04 $\mathrm{g\,MJ^{-1}}$ absorbed-PAR mean reported by Goyne et al. (1993) for three barley cultivars. It is not an exact coefficient reported by that source. RUE times AAPAR gives $\mathrm{g\,m^{-2}}$; the factor 10 converts these units to $\mathrm{kg\,ha^{-1}}$.

The observed $Z_{65}$ date defines the primary endpoint. Endpoint shifts and opposite-season thermal-time estimates are diagnostic sensitivity analyses. Shifts beyond 146 DAS are left missing and coverage must be reported. The held-out point's post-cutoff temperatures are excluded from the thermal approximation. No destructive observations enter this chain.

## Experiment comparison

All four frozen Seq2Seq models are applied to the identical 119 sampling points. E1 uses NDVI only, E2 adds three static descriptors, E3 adds seven weather variables, and E4 uses all inputs. The respective encoder tensors have shapes (119, 9, 1), (119, 9, 4), (119, 9, 8) and (119, 9, 11). Each model forecasts twelve weekly NDVI bins. The notebook displays E1–E4 together at the primary seed and retains all available replicate and reference predictions for the full biomass chain and table exports.

## Outputs

| File | Purpose |
| --- | --- |
| weeklyNdvi.parquet | Raw 21-bin NDVI trajectories, including frozen forecasts |
| hybridRadiation.npz | Point-aligned daily hybrid incident radiation through 146 DAS |
| dailyHybrid.parquet | Daily NDVI, fAPARg, Rs, PAR, APAR, AAPAR and estimated biomass through observed Z65 |
| estimatedBiomass.parquet | Endpoint estimates by model, seed, radiation scenario and date mode |
| directBenchmarks.parquet | Held-out cross-season direct biomass estimates |
| dailyRadiation.parquet | Daily observed, climatological and hybrid radiation by point |
| directPredictors.parquet | Early predictors and observed AGB for opposite-season regression refits |
| biomassEvaluation.parquet | Point-aligned predictions and measured AGB, season, field and zone |
| biomassMetrics.csv | Accuracy metrics by model, seed, scenario, endpoint and season |
| biomassStrata.csv | Primary errors by biomass class and productivity zone |
| effectiveRUE.csv | Retrospective RUE diagnostic |
| radiationValidation.csv | Daily and cumulative climatological radiation errors |
| coefficients.json | Fit season, point IDs and coefficients of the direct linear regressions |
| modelCoverage.csv | Model availability and completion |
| historicalRadiationCoverage.csv | Historical radiation support by rounded query location |
| configuration.json | Fixed coefficients, settings and model/input fingerprints |

The observed Z65 date defines the main integration endpoint. The original interpolation anchors (0, 7, ..., 140 DAS), daily clipping, fAPARg coefficients (0.013 and 4.48), PAR fraction (0.48), historical radiation query convention (0.25°), and RUE (2.50 g MJ−1) are preserved. The first predicted anchor contributes to the daily interpolation on DAS 57–62. No observed post-cutoff NDVI enters this branch. Full-period observed radiation and reconstructed retrospective NDVI are diagnostic scenarios. The main estimates do not independently forecast phenological timing. All physical coefficients are fixed within this workflow, but their historical selection chronology has not been independently established.

Module 6 consumes the daily hybrid and endpoint outputs using the previous file schema; its polygon extraction is separate. Module 5 now computes the paired field-cluster bootstrap stratified by season. Direct regressions are refitted on resampled fit-season fields. Module 7 can reuse these saved outputs. The two-predictor direct regression uses the same observed Z65 timing as the main chain. The reverse cross-season direction is retrospective.


## Manuscript table reproducibility

Export the newly computed point-level estimates, observed biomass and descriptive metrics pooled across the two Test seasons and separately for 2024 and 2025. The calculations use $R^2$, KGE, MAE, MAPE, RMSE, RRMSE, MBE and PBIAS, with positive bias indicating overestimation. Pooled errors are computed over points, not by averaging seasonal metrics.

| Manuscript table label | Output and subset |
|---|---|
| tab:biomass_apar_rue | biomass_apar_rue.csv and .tex |
| tab:biomass_observed_radiation | biomass_observed_radiation.csv and .tex |
| tab:empirical_baselines | biomass_empirical_baselines.csv and .tex |
| tab:z65_sensitivity | biomassTimingSensitivity.csv: E1–E4, hybrid, observed and shifted endpoints |
| tab:biomass_strata | biomassStrataLabeled.csv: measured biomass classes and productivity zones |
| tab:radiation_validation | radiationValidation.csv: actual vs historical radiation from 63 DAS to observed Z65 |
| tab:biomass_scenarios_supp | Scenario definitions documented in steps 4.3–4.8 and configuration.json |
| tab:biomass_bootstrap | biomass_field_Both/2024/2025.tex and pairedBiomassContrasts.csv |

Sample coverage is retained for every comparison. Paired contrasts need common point support; out-of-horizon shifted estimates are not extrapolated. Effective RUE is diagnosed from measured AGB and accumulated APAR with reconstructed observed NDVI and observed radiation and is not used to revise the fixed RUE. The paired, field-cluster bootstrap stratified by season is computed in Module 5. The old manuscript's fitted 2024 empirical-baseline rows must be replaced with held-out opposite-season estimates. Climatological NDVI uses only the 2019–2023 training partition. The historical manuscript values must be recomputed under the current split.

## Statistical comparisons and figures

Section 6.2 uses 2,000 shared bootstrap draws by default, sampling fields within each season. Pooled RRMSE weights points, including repeated field multiplicities, rather than averaging field RRMSE. All models within the predictive group share common evaluation support. The diagnostic group includes both hybrid and observed radiation for E1–E4, plus the observation-based NDVI references when available, on its own common support. The diagnostic group is retrospective. Direct regressions are refitted on resampled opposite-season fields in each draw. The frozen NDVI forecasts remain fixed.

RRMSE contrasts are A minus B in percentage points, with unadjusted paired percentile intervals. They are conditional on the fitted NDVI models and sampled seasons, and are exploratory rather than simultaneous inference. The comparisons use the observed phenological endpoint for the APAR–RUE chain; REG NDVI62 + DAS Z65 also uses it, while the other direct references do not.

| New output | Contents |
|---|---|
| biomassMetricsLabeled.csv | All descriptive scenario metrics with readable configuration labels |
| biomass_apar_rue.csv / .tex | Original biomass accuracy table, with E1–E4 and retrospective references |
| biomass_observed_radiation.csv / .tex | Observed radiation diagnostics |
| biomass_metrics_Both/2024/2025.csv / .tex | All primary models, direct benchmarks and retrospective references |
| biomass_empirical_baselines.csv / .tex | Direct and early NDVI baseline comparisons |
| biomassStrataLabeled.csv | Descriptive strata with readable labels |
| biomassTimingSensitivity.csv | E1–E4 endpoint displacement sensitivity and coverage |
| biomassField.csv | RRMSE estimates and field-bootstrap intervals for all comparison groups |
| pairedBiomassContrasts.csv | All paired differences and intervals within each group |
| biomassComparisonCoverage.csv | Available and common points/fields by model and season |
| biomass_seq2seq_field.csv / biomass_seq2seq_contrasts.csv | E1–E4 comparison |
| biomass_field_Both/2024/2025.tex | Manuscript-ready E1–E4 confidence intervals and contrasts |
| biomassObservedEstimated_*.png / .pdf | Observed versus estimated biomass grouped by model family |

The LaTeX table labels use $\mathrm{NDVI}_{\mathrm{obs}}$ and $R_{s,\mathrm{obs}}$ rather than opaque scenario IDs. The original internal keys and raw data exports remain unchanged. Observed versus estimated figures use consistent axes across all available primary models and show each season separately by color. LightGBM and other optional frozen models are only included when their artifacts and dependencies are available. These figures use model-specific finite observations; use the common-support results for inference.

## References

- Pellegrini, P., Cossani, C. M., Di Bella, C. M., Piñeiro, G., Sadras, V. O., & Oesterheld, M. (2020). Simple regression models to estimate light interception in wheat crops with Sentinel-2 and a handheld sensor. *Crop Science*, 60, 1607–1616. [DOI](https://doi.org/10.1002/csc2.20129). Table 5.
- Christensen, S., & Goudriaan, J. (1993). Deriving light interception and biomass from spectral reflectance ratio. *Remote Sensing of Environment*, 43, 87–95. [DOI](https://doi.org/10.1016/0034-4257(93)90066-7).
- Mokhtari, A., Noory, H., Balkhi, A., & Alaghmand, S. (2021). Comparison of three different satellite-based approaches for aboveground biomass estimation. *PFG*, 89, 33–47. [DOI](https://doi.org/10.1007/s41064-020-00134-9).
- Goyne, P. J., Milroy, S. P., Lilley, J. M., & Hare, J. M. (1993). Radiation interception, radiation use efficiency and growth of barley cultivars. *Australian Journal of Agricultural Research*, 44, 1351–1366. [DOI](https://doi.org/10.1071/AR9931351).
- Monteith, J. L. (1977). Climate and the efficiency of crop production in Britain. *Philosophical Transactions of the Royal Society B*, 281, 277–294. [DOI](https://doi.org/10.1098/rstb.1977.0140).
- Calera, A., González-Piqueras, J., & Meliá, J. (2004). Monitoring barley and corn growth from remote sensing data at field scale. *International Journal of Remote Sensing*, 25, 97–109. [DOI](https://doi.org/10.1080/0143116031000115319).
- Campoy, J., Campos, I., Villodre, J., Bodas, V., Osann, A., & Calera, A. (2023). Remote sensing-based crop yield model at field and within-field scales in wheat and barley crops. *European Journal of Agronomy*, 143, 126720. [DOI](https://doi.org/10.1016/j.eja.2022.126720).

Bibliographic details follow the supplied manuscript bibliography. The Pellegrini equation was checked against the original Table 5 and the Goyne value against the article abstract. The 0.48 citation attribution follows the manuscript; the exact original full-text passages in Christensen and Goudriaan and Mokhtari et al. were not available for independent verification.
