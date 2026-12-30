# Verified numerical results

This dossier records frozen values for manuscript writing. Historical C52/C54 values and independent P2 values are deliberately separated. Every rate below uses the denominator shown in its source table. No value below is a new calculation.

The 4,000-coordinate value belongs only to the historical C52/C54 bank. Current P2 shooting uses 2,000 branch-specific coordinates; its 27,000 logical rows and 26,055 physical attempts are tracked separately in T02 rows P2-01/P2-02.

## Reference populations and model registry

| population | unique coordinates | logical observations/attempts | seeds | source |
|---|---:|---:|---:|---|
| C52/C54 historical bank | 4,000 (2,000 A + 2,000 B) | 6,000 per canonical model/seed pool | 3 | `documentation/final_postprocessing/C54_DENOMINATOR_FREEZE.csv`, D01--D03 |
| P2 classical test bank | 2,000 (1,000 A + 1,000 B) | 2,000 labels | n/a | P2 classical FINAL and `assets_article/generated/F04/PROVENANCE.md` |
| P2 direct prediction | 2,000 | 1,000 per model/seed; 9,000 total | 3 per model | P2 `FINAL/SUMMARY.csv` |
| P2 shooting | 2,000 (1,000 A + 1,000 B) | 27,000 logical; 26,055 physical | method-specific | P2 shooting `FINAL/MANIFEST.json`, `POINTWISE.csv`, `ALIAS_MAP.csv` and `PHYSICAL_ATTEMPTS.csv` |

A27 has 27 unique anchors and one expert. B46 has 46 unique anchors and two experts. B50 has 50 unique anchors and two experts. Retained seeds are A27 = 12345, 23456, 34567 and B46/B50 = 12345, 34567, 54321 (`T01_MODEL_REGISTRY.md`).

## P2 direct spectral results

Rates use n=1,000 per model/seed. `joint_rate` is the canonical joint score; `strict_joint_rate` is the strict-joint diagnostic. Error columns are absolute component errors with finite n=1,000 in the source.

|model|seed|n|spectral_rate|joint_rate|strict_joint_rate|cr_abs_median|cr_abs_p95|ci_abs_median|ci_abs_p95|omega_i_abs_median|omega_i_abs_p95|
|---|---|---|---|---|---|---|---|---|---|---|---|
|A27|12345|1000|1.0|1.0|0.911|0.0007244171343372408|0.0026645299929150337|0.0005157809297195726|0.004364845622894712|0.00041701652459488086|0.0010306533863610684|
|A27|23456|1000|1.0|1.0|0.996|0.0005461595900173449|0.0020013822644889905|0.000334580840937123|0.0034288410447138526|0.0003004055369745021|0.0007645524489073045|
|A27|34567|1000|0.999|0.999|0.897|0.0007436684655574011|0.002750177516560445|0.0005914092213358951|0.0037196977691811486|0.0004369714194544974|0.0013516210742421345|
|B46|12345|1000|0.853|0.853|0.497|0.004647289903774776|0.02361383164627409|0.0010302741283147922|0.005292790018001822|0.00039527242602301705|0.001289025125157467|
|B46|34567|1000|0.977|0.977|0.682|0.002836109044878743|0.0070444854617417885|0.0008693995252720063|0.005368673114698919|0.000318996095035283|0.001169377133835183|
|B46|54321|1000|0.904|0.904|0.792|0.0010049205894187563|0.014529556666050233|0.0009280395741340028|0.00416620923844576|0.00032369675845078823|0.000992446042667014|
|B50|12345|1000|0.803|0.803|0.266|0.005360402249771579|0.011678685381718916|0.002119404887625624|0.007225584754714928|0.0007407723164692201|0.001883217281451964|
|B50|34567|1000|0.888|0.888|0.451|0.0025954315154169683|0.007440758406231434|0.0018724457370676711|0.008235716122715701|0.0007507751811949546|0.002094799358194159|
|B50|54321|1000|0.975|0.975|0.889|0.0006507156436268979|0.006813185177097973|0.00043771747972815717|0.0030389614070587753|0.00014699300643534658|0.0007187288998323467|

Source: `results/direct_predictions/PARTIII_P2_DIRECT_PREDICTIONS_RUN_V1_20261218/FINAL/SUMMARY.csv`; the synchronized rate subset is `assets_article/generated/F04/F04_SUCCESS_RATES.csv`.

## P2 modal population statistics

Each row pools the three retained seeds over the complete P2 population, n=3,000 model/seed observations. Pressure and derivative errors are native modal relative errors; overlaps are reported as medians and interquartile ranges.

|model|n|pressure_error_median|pressure_error_q25|pressure_error_q75|derivative_error_median|derivative_error_q25|derivative_error_q75|pressure_overlap_median|pressure_overlap_q25|pressure_overlap_q75|derivative_overlap_median|derivative_overlap_q25|derivative_overlap_q75|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|A27|3000|0.00690685396523|0.0045881254049|0.0103068015267|0.0118089414316|0.00913861276142|0.0159677109422|0.999976147377|0.999946883508|0.999989474497|0.999942125713|0.999898915352|0.999962863532|
|B46|3000|0.0123705991271|0.0087624777933|0.0211292029315|0.0560754775364|0.0376746953857|0.0861332307669|0.999923481211|0.999776753388|0.999961608754|0.998724735806|0.99711416823|0.999410431086|
|B50|3000|0.0123914602258|0.00876011956005|0.0210190056239|0.0560754775364|0.0376746953857|0.0861332307669|0.999923222897|0.999779076286|0.999961629416|0.998724735806|0.997120093285|0.999410431086|

Source: `assets_article/generated/F05/F05_MODAL_STATS.csv`; derivative prediction is FD4(p), while the classical reference is stored ODE q(y)=dp/dy.

## P2 shooting rates

All rows below use n=1,000 logical attempts. `A_COMMON` and `B_COMMON` random rows are shared branch banks; they must not be copied once per canonical model.

|model|branch|method|seed|n_predictions|spectral_rate|joint_rate|strict_joint_rate|
|---|---|---|---|---|---|---|---|
|A27|A|IDW|0|1000|0.955|0.955|0.955|
|A27|A|NEAREST|0|1000|0.839|0.839|0.839|
|A27|A|PINN_SEEDED|12345|1000|1.0|1.0|1.0|
|A27|A|PINN_SEEDED|23456|1000|1.0|1.0|1.0|
|A27|A|PINN_SEEDED|34567|1000|1.0|1.0|1.0|
|A_COMMON|A|RANDOM|20261126|1000|0.065|0.065|0.065|
|A_COMMON|A|RANDOM|20261127|1000|0.07|0.07|0.07|
|A_COMMON|A|RANDOM|20261128|1000|0.058|0.058|0.058|
|A_COMMON|A|RANDOM_LOGUNIFORM_V1|20261126|1000|0.034|0.034|0.034|
|A_COMMON|A|RANDOM_LOGUNIFORM_V1|20261127|1000|0.03|0.03|0.03|
|A_COMMON|A|RANDOM_LOGUNIFORM_V1|20261128|1000|0.026|0.026|0.026|
|B46|B|IDW|0|1000|0.992|0.992|0.992|
|B46|B|NEAREST|0|1000|0.921|0.921|0.921|
|B46|B|PINN_SEEDED|12345|1000|0.995|0.995|0.995|
|B46|B|PINN_SEEDED|34567|1000|1.0|1.0|1.0|
|B46|B|PINN_SEEDED|54321|1000|1.0|1.0|1.0|
|B50|B|IDW|0|1000|0.995|0.995|0.995|
|B50|B|NEAREST|0|1000|0.927|0.927|0.927|
|B50|B|PINN_SEEDED|12345|1000|1.0|1.0|1.0|
|B50|B|PINN_SEEDED|34567|1000|1.0|1.0|1.0|
|B50|B|PINN_SEEDED|54321|1000|1.0|1.0|1.0|
|B_COMMON|B|RANDOM|20261126|1000|0.094|0.094|0.094|
|B_COMMON|B|RANDOM|20261127|1000|0.078|0.078|0.078|
|B_COMMON|B|RANDOM|20261128|1000|0.095|0.095|0.095|
|B_COMMON|B|RANDOM_LOGUNIFORM_V1|20261126|1000|0.067|0.067|0.067|
|B_COMMON|B|RANDOM_LOGUNIFORM_V1|20261127|1000|0.054|0.054|0.054|
|B_COMMON|B|RANDOM_LOGUNIFORM_V1|20261128|1000|0.06|0.06|0.06|

Source: `assets_article/generated/F06/F06_METHOD_RATES.csv`. Final-error distributions are conditional on finite corrected outputs; success and certification categories remain in the frozen P2 tables.

## P4--P6 fixed post-processing diagnostics

P4--P6 are frozen post-processing of the P2 outputs, not new inference. The direct P2 population contains 9,000 model/seed rows and 601 rows failing the canonical spectral/joint gate (the complement of the 8,399 passing rows in P2 `FINAL/SUMMARY.csv`). The P2 shooting archive contains 27,000 logical attempts and 11,645 rows classified as failures in the primary shooting post-processing; 26,055 rows correspond to physical attempts after alias accounting. Failure classes and pipeline views remain in `results/robustness/PARTIII_P4_P5_P6_POSTPROCESS_RUN_V1_20261222/FINAL/P5_FAILURE_COUNTS.csv` and `P5_OTHER_P2_PIPELINE_FAILURE_COUNTS.csv`.

P6 keeps derivative contracts separate. `P6_REFERENCE_FD4_REGIONS.csv` reports FD4-versus-stored-ODE reference checks by branch and region, while `P6_P2_DIRECT_DERIVATIVES.csv` and `P6_P2_SHOOT_DERIVATIVES.csv` retain native FD4, AD and common-grid diagnostics as distinct columns. These files are the source for S04; no FD4, AD and stored-ODE values are pooled into one manuscript metric.

## P9 matched ablation

P9 contains nine matched model/seed pairs, n=1,000 per arm. The recorded spectral and joint rates are identical for each row; pressure and derivative columns are native modal errors.

|model|branch|seed|n|pinn_spectral|data_spectral|pinn_joint|data_joint|pinn_p|data_p|pinn_q|data_q|
|---|---|---|---|---|---|---|---|---|---|---|---|
|A27|A|12345|1000|0.882|0.937|0.882|0.937|0.005401901188911027|0.008494361720710471|0.012391834303681206|0.020631239543723236|
|A27|A|23456|1000|0.947|1.0|0.947|1.0|0.005717839741889922|0.008311221206607856|0.012368712087064058|0.02142821753430428|
|A27|A|34567|1000|0.921|1.0|0.921|1.0|0.005074439094948704|0.006169610829548685|0.010236258876137078|0.017319996273514576|
|B46|B|12345|1000|0.424|0.83|0.424|0.83|0.010855302930692227|0.024491423954303683|0.031123383554980323|0.19872439133721753|
|B46|B|34567|1000|0.31|0.901|0.31|0.901|0.010886116001522473|0.024614983694144117|0.03475208147725525|0.1966114296684217|
|B46|B|54321|1000|0.305|0.916|0.305|0.916|0.010341667102627483|0.023363133038189973|0.034292269281391605|0.1961288142082345|
|B50|B|12345|1000|0.405|0.846|0.405|0.846|0.008149487038132822|0.022170238783494608|0.026210404157302532|0.19554742030830732|
|B50|B|34567|1000|0.292|0.823|0.292|0.823|0.010634803289297586|0.021890169791194805|0.03342460030773034|0.1917865886992419|
|B50|B|54321|1000|0.286|0.864|0.286|0.864|0.010300467208357679|0.024125472744458344|0.03480510702332194|0.19421476209833163|

Source: `assets_article/generated/F07/F07_PAIRED_METRICS.csv` and P9 `FINAL/SUMMARY.csv`. These are scratch ablation endpoints, not canonical historical model results.

## P3 component timing

The following medians and interquartile ranges are frozen component measurements. Direct contracts use n=9 model/seed aggregates; initialization rows use the populations shown; shooting rows use the 848-row main aggregate after the declared B/11805 exclusion.

|scope|group|contract_or_component|n_rows|median_s|q25_s|q75_s|p95_s|policy|
|---|---|---|---|---|---|---|---|---|
|direct|all canonical models/seeds|COMMON241_AD|9|0.007749015|0.0070531725|0.008709366|0.009645557|P3 frozen DIRECT_SUMMARY|
|direct|all canonical models/seeds|NATIVE751_AD|9|0.022390157|0.0213935795|0.0235432695|0.0251612592|P3 frozen DIRECT_SUMMARY|
|direct|all canonical models/seeds|NATIVE751_FD4|9|0.0114255885|0.010083829|0.0117924005|0.0120871708|P3 frozen DIRECT_SUMMARY|
|direct|all canonical models/seeds|SPECTRAL_ONLY|9|0.000782357|0.0006909215|0.000884525|0.0009596323|P3 frozen DIRECT_SUMMARY|
|initialization|IDW|initialization|3|3.06095e-05|2.994125e-05|3.201225e-05|3.313445e-05|P3 frozen INITIALIZATION_SUMMARY|
|initialization|NEAREST|initialization|3|1.6827e-05|1.58825e-05|1.73825e-05|1.78269e-05|P3 frozen INITIALIZATION_SUMMARY|
|initialization|PINN_SEEDED|initialization|9|0.000782357|0.0006909215|0.000884525|0.0009596323|P3 frozen INITIALIZATION_SUMMARY|
|initialization|RANDOM|initialization|6|4.338575e-05|4.2659e-05|4.7731625e-05|5.69085e-05|P3 frozen INITIALIZATION_SUMMARY|
|initialization|RANDOM_LOGUNIFORM_V1|initialization|6|5.3676e-05|5.2701125e-05|5.6591125e-05|6.224375e-05|P3 frozen INITIALIZATION_SUMMARY|
|shooting|all retained P3 logical rows after B/11805 exclusion|end_to_end_s|848|11.630286059|6.7131935382500005|38.185176235750006|94.59463693365|P3 main aggregate; B sample_id=11805 excluded; complete control in S07|
|shooting|all retained P3 logical rows after B/11805 exclusion|initialization_s|848|0.0001723195|0.00012687525|0.0008166865|0.0012036274499999998|P3 main aggregate; B sample_id=11805 excluded; complete control in S07|
|shooting|all retained P3 logical rows after B/11805 exclusion|raw_kernel_s|848|5.181419973028824|1.9425166331930086|38.18493505299557|94.5943359702127|P3 main aggregate; B sample_id=11805 excluded; complete control in S07|
|shooting|all retained P3 logical rows after B/11805 exclusion|root_search_s|848|4.0684542204253376|1.4681829100009054|38.138616467942484|94.59432715524453|P3 main aggregate; B sample_id=11805 excluded; complete control in S07|
|shooting|all retained P3 logical rows after B/11805 exclusion|raw_modal_s|494|0.3007581636775285|0.2688853981671855|0.5088233629940078|0.6924100134987384|P3 main aggregate; B sample_id=11805 excluded; complete control in S07|
|shooting|all retained P3 logical rows after B/11805 exclusion|certification_s|848|4.240310115972534|0.0|4.842263623257168|7.141019556252285|P3 main aggregate; B sample_id=11805 excluded; complete control in S07|

Source: `assets_article/generated/F08/F08_TIMING_SUMMARY.csv`, with raw contract rows in P3 `FINAL/DIRECT_SUMMARY.csv` and `INITIALIZATION_SUMMARY.csv`. These timings exclude loading, I/O, validation and scientific scoring.

## P3 replay exception

For branch B, B50 seed 12345, physical id 596, sample_id=11805 at (M, alpha)=(1.4105206291954966, 0.03995257910527289), P2 gives (c_r,c_i)=(0.7079120145929481, 0.001034549472448247) and P3 gives (0.7079120213138802, 0.0010345388056878415). Complex-root displacement = 1.260756544440165e-08; certified pressure relative delta = 8.01187230633347e-08; certified derivative relative delta = 4.184814546717812e-06; raw pressure relative delta = 1.322997031886485e-06; raw root delta = 2.0819347209612758e-07. The certified agreement diagnostic is true, but the strict replay fails with `raw_root; raw_pressure; certified_derivative` on all seven repeats. Use the leave-one-out branch-B aggregate in the main timing statement and retain complete-panel values in S07. Source: `documentation/final_postprocessing/P3_REPLAY_VARIATION_REPORT.md` and `P3_TIMING_SENSITIVITY.csv`.

## P10 expert-interface evidence

P10 evaluates 1,248 geometric rows, of which 1,234 are C11-supported and 618 are supported seam rows. For the six canonical B model/seed rows on C11-supported points (n=103 each), strict/canonical/permissive agreement rates are: B46-12345 = 20/103, 51/103, 81/103; B46-34567 = 40/103, 80/103, 94/103; B46-54321 = 58/103, 92/103, 103/103; B50-12345 = 24/103, 77/103, 103/103; B50-34567 = 41/103, 69/103, 86/103; B50-54321 = 65/103, 86/103, 103/103. These are local agreement diagnostics and not a global continuity certificate. Source: P10 `FINAL/INTERFACE_SUMMARY.csv` and `BRANCH_B_DEVELOPMENT_PROVENANCE.md`.

## P11 cost evidence and exclusions

P11 contains nine model/seed cost pairs, but only three B50 stage chains have complete attributed job evidence. Anchor-creation cost and full offline construction cost are `UNAVAILABLE_UNLESS_EXACT_CLASSICAL_JOB_LINK_ESTABLISHED` and `NOT_ESTABLISHED` for the registry rows in `T03_COST_EVIDENCE.md`. P11 amortization/break-even values are `SCENARIO_NOT_MEASURED`; they cannot support an experimental speed-up.

## Historical-only and excluded evidence

C52/C54 development statistics must not be substituted for P2. P7 and P8 remain `INSUFFICIENT_EVIDENCE` and provide no scientific result.
