> **Historical documentation.** Numerical results below predate the post hoc Test restriction. Use the executed revision and its generated tables for the analytical population.

# 5. Biomass estimation

[Back to the repository overview](../README.md)

Run `5_Biomass_estimation.ipynb` after completing 4.1–4.4. The notebook estimates dry aboveground biomass (AGB) at anther extrusion (Z65) for the 119 destructive sampling points by propagating the frozen Module 3 NDVI forecasts through an APAR–RUE chain, and compares the result with simple forecasts, LightGBM and direct cross-season regressions. The first two notebook sections follow the conventions of the preceding notebooks; its subsections 4.1–4.8 implement the chain, Section 5 the direct regressions, Section 6 the evaluation and Section 7 the sensitivity analyses.

Partition in force (executed 18 Dec 2026): Seq2Seq training 2019–2023, validation 2026, test 2024 and 2025. All 119 biomass points (64 in 2024 over 34 fields; 55 in 2025 over 46 fields) belong to the test seasons. The notebook prints the partition read from the compact dataset configuration and stops if it differs.

## Inputs

- Module 4: `pointIndex.parquet`, `pointInputs.npz`, `pointWeather.parquet`, `endpoints.parquet` and `observedBiomass.parquet`.
- Module 2: the final configuration and auxiliary normalization files used by the compact Module 3 dataset.
- Module 3: the compact dataset configuration, the four completed primary Seq2Seq seed-42 model pairs and their manifests, and the frozen 3.5.1 reference protocol. Replicate seeds (11, 22, 33, 44, 55), the parametric curve and the LightGBM models are included when available and recorded in `modelCoverage.csv`.

The package reuses the project TensorFlow/Keras inference and benchmark functions. No weights or normalization parameters are fitted here. For missing historical radiation series, NASA POWER requests are enabled by default (`allowPowerDownload = True`); the historical cache can also use the existing `rad_hist` files from the previous analysis (`legacyHistoryCache`). The requested historical period is 1981–2023 (`radiationYears`), but `historicalRadiationCoverage.csv` reports `firstValidYear = 1984` for all 25 query locations (14,610 valid of 15,705 expected days), so the climatology actually covers 1984–2023. Text that states 1981–2023 as the climatological period should be read as the requested range, not the valid one. Historical missing values are omitted from calendar-day means; missing required calendar days are errors.

## Estimation chain and fixed parameters

Weekly NDVI (nine observed encoder bins, 0–62 DAS, plus twelve forecast bins, 63–146 DAS) is interpolated linearly between the 7-day anchors (0, 7, ..., 140 DAS) and bounded to [0, 1]; the first forecast anchor contributes to days 57–62. Daily NDVI is converted to the fraction of PAR absorbed by green tissue (fAPARg), multiplied by incident PAR and accumulated to the observed Z65 date.

| Parameter | Value | Scientific basis |
|---|---:|---|
| fAPARg coefficient | 0.013 | Pellegrini et al. (2020), Table 5, Sentinel-2 at 10 m, wheat |
| fAPARg exponent | 4.48 | Same published wheat regression |
| PAR fraction of incident shortwave radiation | 0.48 | Christensen and Goudriaan (1993); Mokhtari et al. (2021) |
| RUE | 2.50 g MJ⁻¹ absorbed PAR | Fixed study reference close to 2.60 ± 0.04 reported for three barley cultivars by Goyne et al. (1993) |
| Mass conversion | 10 | 1 g m⁻² = 10 kg ha⁻¹ |

$$\mathrm{fAPAR}_g = \min\!\left(1,\,0.013\,e^{4.48\,\mathrm{NDVI}}\right), \qquad \mathrm{PAR}_{p,d} = 0.48\,R_{s,p,d}, \qquad \mathrm{APAR}_{p,d} = \mathrm{fAPAR}_{g,p,d}\,\mathrm{PAR}_{p,d}$$

$$\widehat{\mathrm{AGB}}_{\mathrm{Z}_{65},p} = 10\,\mathrm{RUE}\sum_{d=0}^{D_{\mathrm{Z}_{65},p}} \mathrm{APAR}_{p,d}$$

Here $p$ is the sampling point, $d$ the day after sowing and $D_{\mathrm{Z}_{65},p}$ the observed DAS at Z65. Radiation terms are in MJ m⁻² d⁻¹ and AGB in kg ha⁻¹. The Pellegrini regression ($R^2 = 0.89$, $n = 158$; jackknife $R^2 = 0.88$, RMSD 0.09) was fitted on wheat and is transferred to barley at the 20 m support without refitting; clipping to [0, 1] is a physical constraint, not a change to the coefficients. The 0.48 attribution follows the manuscript. No destructive observation enters this chain, and the observed Z65 date is an analysis condition: the chain does not forecast phenological timing. The relation between accumulated absorbed radiation and dry matter follows Monteith (1977), Calera et al. (2004) and Campoy et al. (2023); Di Bella et al. (2004) is the basis for using the green-tissue fraction rather than the fraction absorbed by the whole canopy, senescent leaves included.

![Daily NDVI example](figures/dailyNDVIExample.png)

Figure 1. Weekly NDVI (points) and daily interpolated NDVI (line) for one sampling point under E1–E4. Dashed vertical line: forecast issuance (62 DAS); dotted line: observed Z65. DAS, days after sowing.

### Radiation scenarios

- Hybrid (primary): observed NASA POWER shortwave radiation through 62 DAS, calendar-day climatological mean (1984–2023, nearest 0.25° query location) from 63 DAS onward.
- Rs,obs (retrospective reference): observed radiation through Z65.
- Rs,clim (sensitivity): climatology from sowing through Z65.

![Hybrid radiation example](figures/hybridSolarRadiationExample.png)

Figure 2. Daily incident shortwave radiation for one sampling point under the three scenarios (observed, climatological, hybrid). Dashed line: 62 DAS. Rs, incident shortwave radiation.

`radiation_validation.csv` (7_Results/tables) compares climatological with observed radiation from 63 DAS to Z65: accumulated PBIAS +0.53 % in 2024 (n = 64) and −6.75 % in 2025 (n = 55), i.e. the climatology underestimated the 2025 post-cutoff radiation. Daily RMSE is 5.5 MJ m⁻² d⁻¹ in both seasons.

## Comparison set

Everything except the direct regressions runs through the same chain (hybrid radiation, observed Z65, fixed RUE), so differences reflect the NDVI trajectory only.

- Seq2Seq E1–E4, seed 42. E1 uses NDVI only; E2 adds three static descriptors; E3 adds seven weather variables; E4 uses all inputs. Encoder tensors: (119, 9, 1), (119, 9, 4), (119, 9, 8), (119, 9, 11).
- LightGBM E1–E4, persistence (last encoder value held), climatological mean and anchored climatology (both estimated on the 2019–2023 training seasons only, frozen 3.5.1 protocol), parametric curve.
- NDVI_obs: reconstructed observed NDVI through Z65, with hybrid or observed radiation. A retrospective diagnostic ceiling, not a forecast.
- Direct regressions of measured AGB on early-season predictors, fitted on one season and applied to the other (both directions): REG NDVI62, REG mean NDVI (identical to REG sum NDVI), REG cumulative APAR, and REG NDVI62 + DAS Z65. The last one shares the observed endpoint with the chain and is the fair endpoint-informed baseline.

Bootstrap (Section 6.2, `src/biomassComparison.py`): fields resampled with replacement within each season (cluster = FieldID, stratified by season), 2,000 resamples, `numpy.random.default_rng(42)`, identical resample weights for every configuration. Pooled RRMSE weights points, including field multiplicities. Direct regressions are refitted on the resampled opposite-season fields inside every resample; frozen models are not. Contrasts are RRMSE(A) − RRMSE(B) in percentage points with unadjusted paired 95 % percentile intervals; a contrast is "resolved" when the interval excludes zero. The intervals are conditional on the fitted NDVI models and the two sampled seasons (Davison and Hinkley, 1997; Efron and Tibshirani, 1993; Cameron et al., 2008).

## Results on the test seasons

Numbers below are read from `7_Results/tables/biomass_metrics_{Both,2024,2025}.csv` and `biomass_predictive_{estimates,contrasts}_*.csv`; n = 119 pooled, 64 (2024), 55 (2025). RRMSE and PBIAS in %; positive PBIAS is overestimation.

| Configuration | RRMSE pooled [95 % CI] | PBIAS pooled | RRMSE 2024 | RRMSE 2025 |
|---|---:|---:|---:|---:|
| E1 | 18.54 [16.36, 20.69] | −7.62 | 18.28 | 18.64 |
| E2 | 19.52 [16.78, 22.32] | −5.98 | 17.43 | 20.99 |
| E3 | 20.43 [17.42, 23.84] | −4.14 | 18.06 | 22.09 |
| E4 | 19.65 [16.94, 22.60] | −3.98 | 17.98 | 20.84 |
| NDVI_obs (diagnostic) | 16.31 [13.91, 18.91] | +4.87 | 17.49 | 15.15 |
| LightGBM E1–E4 | 22.31–23.29 | −13.2 to −15.0 | 19.17–21.75 | 24.32–24.73 |
| Climatological mean | 25.15 [22.71, 27.64] | −11.85 | 23.21 | 26.51 |
| Persistence | 44.58 [40.12, 49.07] | −36.19 | 45.12 | 43.84 |
| REG NDVI62 | 23.95 [19.33, 29.67] | +4.11 | 25.30 | 22.60 |
| REG NDVI62 + DAS Z65 | 22.21 [17.64, 28.08] | +3.29 | 23.61 | 20.82 |

Paired contrasts (pooled): every Seq2Seq configuration is resolved below persistence, the climatological mean and all LightGBM variants. E2 and E4 are resolved below REG NDVI62 (−4.43 [−9.16, −0.91] and −4.29 [−9.17, −0.63]); E1 (−5.41 [−10.36, −1.58]) is as well, E3 is not. No Seq2Seq configuration is resolved against REG NDVI62 + DAS Z65: E1 −3.67 [−8.68, +0.10], E2 −2.69 [−7.24, +0.65], E3 −1.78 [−6.32, +1.30], E4 −2.56 [−7.22, +0.51]. In 2025 the E4 contrast against that baseline is +0.02 [−2.76, +2.03]; only E1 is resolved there (−2.18 [−4.68, −0.21]). In biomass, therefore, the forecast chain does not resolve an advantage over the fair endpoint-informed simple baseline. E1–E4 are not resolved against each other.

E1 has the lowest pooled RRMSE despite the poorest NDVI forecasts in Module 3. One interpretation, not established by these tables, is variance shrinkage and bias compensation: the NDVI_obs chain carries a positive PBIAS (+4.87 %), the forecast chains a negative one (−4 to −8 %), so a forecast that under-shoots late NDVI can partly cancel the positive bias of the fixed-RUE chain. Against the retrospective ceiling, E3 and E4 are resolved worse than NDVI_obs (+4.11 [0.76, 7.65]; +3.34 [0.06, 6.71]); E1 and E2 are not (`biomass_diagnostic_contrasts.csv`).

![Observed vs estimated biomass, Seq2Seq](figures/biomassObservedEstimated_Seq2Seq.png)

Figure 3. Measured dry AGB at Z65 against the estimate from the APAR–RUE chain fed with the E1–E4 NDVI forecasts under hybrid radiation. Blue, 2024; orange, 2025; dashed line, 1:1. Panel metrics use each model's available points pooled across seasons. AGB, aboveground biomass; KGE, Kling–Gupta efficiency; RMSE, root mean square error; RRMSE, relative RMSE; MAE, mean absolute error; MAPE, mean absolute percentage error. Companion figures: `biomassObservedEstimated_LightGBM.png`, `biomassObservedEstimated_direct.png`.

Reported errors are within the range of satellite biomass estimates for cereals in the literature (Meng et al., 2013; Zheng et al., 2016; Durgun et al., 2016; Perry et al., 2022), but those studies differ in crop, horizon and endpoint and are not direct comparators.

## Sensitivity analyses

Z65 endpoint (Section 7.1, `src/sensitivity.py`): the integration endpoint is displaced by −14, −7, −3, 0, +3, +7 and +14 days with everything else fixed and evaluated against the biomass measured at the observed date. Displacements beyond 146 DAS are left missing (six 2024 points at +14 d), hence the available-point tables (`z65_sensitivity_E1..E4.csv`, n = 119 except 113 at +14 d) and the common-support tables (`*_common.csv`, n = 113). For E4 pooled: RRMSE 35.6 % at −14 d, 19.7 % at 0 d, 19.5 % at +3 d, 28.0 % at +14 d; PBIAS crosses zero between 0 and +3 d. The notebook variable `articleSensitivityExperiment = "E4"` selects which experiment feeds the manuscript table; this is a code default, not a selection by accuracy, and tables for all four experiments are exported.

![Z65 endpoint sensitivity](figures/z65Sensitivity.png)

Figure 4. RRMSE (top) and PBIAS (bottom) of the E1–E4 chain against the displacement of the integration endpoint from the observed Z65 date, hybrid radiation, available points, pooled and by season. The common-support version is `figures/z65SensitivityCommon.png`. DAS, days after sowing.

Incident radiation (Section 7.2, `biomass_radiation_sensitivity.csv`): replacing hybrid by observed radiation lowers pooled RRMSE by 0.7–1.3 pp for E1–E4 and raises PBIAS by 2.4–2.8 pp; replacing it by full climatology changes RRMSE by less than 0.4 pp. No radiation scenario is selected using measured biomass.

Effective RUE (`effective_rue.csv`): measured AGB divided by accumulated APAR from reconstructed observed NDVI and observed radiation gives a mean of 2.30 g MJ⁻¹ in 2024 (median 2.30, sd 0.33, n = 64) and 2.36 in 2025 (median 2.30, sd 0.34, n = 55), below the fixed 2.50. The diagnostic is reported, not used to revise RUE. Published barley RUE values span a similar range depending on water and nitrogen supply (Goyne et al., 1993; Jamieson et al., 1995; Kemanian et al., 2004; Singh et al., 2012; Caviglia and Sadras, 2001; Sadras et al., 2016).

![Effective RUE](../7_Results/figures/effectiveRUE.png)

Figure 5. Distribution of the effective RUE by growing season (box, interquartile range; orange line, median; triangle, mean; dashed line, fixed RUE = 2.50 g MJ⁻¹). RUE, radiation use efficiency; APAR, absorbed photosynthetically active radiation.

## Outputs

Written to `5_Biomass_estimation/data/` (gitignored); the manuscript-facing tables are copied to `7_Results/tables/`.

| File | Purpose |
| --- | --- |
| weeklyNdvi.parquet | 21-bin NDVI trajectories, including frozen forecasts |
| hybridRadiation.npz, dailyRadiation.parquet | Point-aligned daily radiation by scenario through 146 DAS |
| dailyHybrid.parquet | Daily NDVI, fAPARg, Rs, PAR, APAR, AAPAR and estimated biomass through observed Z65 (read by Module 6) |
| estimatedBiomass.parquet | Endpoint estimates by model, seed, radiation scenario and date mode |
| directBenchmarks.parquet, directPredictors.parquet, coefficients.json | Cross-season direct regressions, their predictors and fitted coefficients |
| biomassEvaluation.parquet | Point-aligned predictions and measured AGB, season, field and zone |
| biomassMetrics.csv, biomassMetricsLabeled.csv, biomass_metrics_Both/2024/2025.csv/.tex | Descriptive metrics by configuration and season (R², KGE, MAE, MAPE, RMSE, RRMSE, MBE, PBIAS) |
| biomassField.csv, pairedBiomassContrasts.csv, biomassComparisonCoverage.csv | Field-bootstrap intervals, paired contrasts and common-support coverage for the predictive and diagnostic groups |
| biomass_field_Both/2024/2025.tex, biomass_seq2seq_field.csv, biomass_seq2seq_contrasts.csv | Manuscript-ready E1–E4 intervals and contrasts |
| biomassStrata.csv, biomassStrataLabeled.csv | Errors by measured-biomass class and productivity zone |
| effectiveRUE.csv, radiationValidation.csv, biomassRadiationSensitivity.csv | Effective RUE, climatology validation and radiation-scenario sensitivity |
| biomassTimingSensitivity[Common].csv, z65_sensitivity[_E1..E4][_common].csv/.tex, z65SensitivityCoverage.csv | Endpoint displacement sensitivity and coverage |
| biomass_apar_rue, biomass_observed_radiation, biomass_empirical_baselines (.csv/.tex) | Manuscript tables |
| modelCoverage.csv, historicalRadiationCoverage.csv, configuration.json | Model availability, radiation support, fixed coefficients and input fingerprints |
| figures/biomassObservedEstimated_*.png/.pdf, z65Sensitivity[Common].png/.pdf, dailyNDVIExample.png, hybridSolarRadiationExample.png | Figures |

Pooled metrics are computed over points, not by averaging seasonal metrics. Paired contrasts need common point support; out-of-horizon shifted estimates are not extrapolated. All intervals are exploratory pairwise intervals, not simultaneous inference. Module 6 consumes the daily hybrid outputs; Module 7 reuses the saved tables without recomputation.

## References

- Calera, A., González-Piqueras, J., Meliá, J. (2004). Monitoring barley and corn growth from remote sensing data at field scale. International Journal of Remote Sensing 25(1), 97–109. https://doi.org/10.1080/0143116031000115319
- Cameron, A. C., Gelbach, J. B., Miller, D. L. (2008). Bootstrap-based improvements for inference with clustered errors. The Review of Economics and Statistics 90(3), 414–427. https://doi.org/10.1162/rest.90.3.414
- Campoy, J., Campos, I., Villodre, J., Bodas, V., Osann, A., Calera, A. (2023). Remote sensing-based crop yield model at field and within-field scales in wheat and barley crops. European Journal of Agronomy 143, 126720. https://doi.org/10.1016/j.eja.2022.126720
- Caviglia, O. P., Sadras, V. O. (2001). Effect of nitrogen supply on crop conductance, water- and radiation-use efficiency of wheat. Field Crops Research 69(3), 259–266. https://doi.org/10.1016/S0378-4290(00)00149-0
- Christensen, S., Goudriaan, J. (1993). Deriving light interception and biomass from spectral reflectance ratio. Remote Sensing of Environment 43(1), 87–95. https://doi.org/10.1016/0034-4257(93)90066-7
- Davison, A. C., Hinkley, D. V. (1997). Bootstrap Methods and Their Application. Cambridge University Press. https://doi.org/10.1017/CBO9780511802843
- Di Bella, C. M., Paruelo, J. M., Becerra, J. E., Bacour, C., Baret, F. (2004). Effect of senescent leaves on NDVI-based estimates of fAPAR: experimental and modelling evidences. International Journal of Remote Sensing 25(23), 5415–5427. https://doi.org/10.1080/01431160412331269724
- Durgun, Y. Ö., Gobin, A., Gilliams, S., Duveiller, G., Tychon, B. (2016). Testing the contribution of stress factors to improve wheat and maize yield estimations derived from remotely-sensed dry matter productivity. Remote Sensing 8(3), 170. https://doi.org/10.3390/rs8030170
- Efron, B., Tibshirani, R. J. (1993). An Introduction to the Bootstrap. Chapman and Hall. https://doi.org/10.1201/9780429246593
- Goyne, P. J., Milroy, S. P., Lilley, J. M., Hare, J. M. (1993). Radiation interception, radiation use efficiency and growth of barley cultivars. Australian Journal of Agricultural Research 44(6), 1351–1366. https://doi.org/10.1071/AR9931351
- Jamieson, P. D., Martin, R. J., Francis, G. S., Wilson, D. R. (1995). Drought effects on biomass production and radiation-use efficiency in barley. Field Crops Research 43(2), 77–86. https://doi.org/10.1016/0378-4290(95)00042-O
- Kemanian, A. R., Stöckle, C. O., Huggins, D. R. (2004). Variability of barley radiation-use efficiency. Crop Science 44(5), 1662–1672. https://doi.org/10.2135/cropsci2004.1662
- Meng, J., Du, X., Wu, B. (2013). Generation of high spatial and temporal resolution NDVI and its application in crop biomass estimation. International Journal of Digital Earth 6(3), 203–218. https://doi.org/10.1080/17538947.2011.623189
- Mokhtari, A., Noory, H., Balkhi, A., Alaghmand, S. (2021). Comparison of three different satellite-based approaches for aboveground biomass estimation. PFG – Journal of Photogrammetry, Remote Sensing and Geoinformation Science 89, 33–47. https://doi.org/10.1007/s41064-020-00134-9
- Monteith, J. L. (1977). Climate and the efficiency of crop production in Britain. Philosophical Transactions of the Royal Society of London B 281(980), 277–294. https://doi.org/10.1098/rstb.1977.0140
- NASA Langley Research Center, POWER Project (2026). POWER Daily Point API, Agroclimatology community (parameters T2M, PRECTOTCORR, ALLSKY_SFC_SW_DWN; accessed 21 May 2026). https://power.larc.nasa.gov/api/temporal/daily/point
- Pellegrini, P., Cossani, C. M., Di Bella, C. M., Piñeiro, G., Sadras, V. O., Oesterheld, M. (2020). Simple regression models to estimate light interception in wheat crops with Sentinel-2 and a handheld sensor. Crop Science 60(3), 1607–1616. https://doi.org/10.1002/csc2.20129
- Perry, E., Sheffield, K., Crawford, D., Akpa, S., Clancy, A., Clark, R. (2022). Spatial and temporal biomass and growth for grain crops using NDVI time series. Remote Sensing 14(13), 3071. https://doi.org/10.3390/rs14133071
- Sadras, V. O., Villalobos, F. J., Fereres, E. (2016). Radiation interception, radiation use efficiency and crop productivity. In: Villalobos, F. J., Fereres, E. (eds), Principles of Agronomy for Sustainable Agriculture, Springer, Cham, 169–188. https://doi.org/10.1007/978-3-319-46116-8_13
- Singh, R., Singh, D., Biswas, B., Mani, J. K. (2012). Radiation interception and radiation use efficiency in barley. Journal of Agrometeorology 14 (Special Issue), 358–362.
- White, J. W., Hoogenboom, G., Wilkens, P. W., Stackhouse, P. W., Hoell, J. M. (2011). Evaluation of satellite-based, modeled-derived daily solar radiation data for the continental United States. Agronomy Journal 103(4), 1242–1251. https://doi.org/10.2134/agronj2011.0038
- Zheng, Y., Zhang, M., Zhang, X., Zeng, H., Wu, B. (2016). Mapping winter wheat biomass and yield using time series data blended from PROBA-V 100- and 300-m S1 products. Remote Sensing 8(10), 824. https://doi.org/10.3390/rs8100824

The Pellegrini equation was checked against the original Table 5 and the Goyne value against the article abstract; the 0.48 attribution follows the manuscript and was not verified against the full texts of Christensen and Goudriaan (1993) or Mokhtari et al. (2021). NASA POWER radiation quality for crop modelling is discussed by White et al. (2011).
