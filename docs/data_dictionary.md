# SUPPORT2 data dictionary

| variable | description | type | unit | observed_values | missing_pct | role_in_model | note |
|---|---|---|---|---|---|---|---|
| age | Age at study entry | numeric | years | 18.04 to 101.8 | 0.0 | feature |  |
| death | Death at any time up to NDI date 31 Dec 1994 | binary | 0/1 | 0, 1 | 0.0 | excluded: outcome | Used only to build the target |
| sex | Sex | categorical | - | male (5125); female (3980) | 0.0 | feature |  |
| hospdead | Death in hospital | binary | 0/1 | 0, 1 | 0.0 | excluded: outcome |  |
| slos | Days from study entry to discharge | numeric | days | 3 to 343 | 0.0 | excluded: known only at discharge |  |
| d_time | Days of follow-up | numeric | days | 3 to 2029 | 0.0 | excluded: outcome | Used only to build the target |
| dzgroup | Disease group | categorical | - | ARF/MOSF w/Sepsis (3515); CHF (1387); COPD (967); Lung Cancer (908); MOSF w/Malig (712); Coma (596); Colon Cancer (512); Cirrhosis (508) | 0.0 | feature | 8 groups |
| dzclass | Disease class | categorical | - | ARF/MOSF (4227); COPD/CHF/Cirrhosis (2862); Cancer (1420); Coma (596) | 0.0 | dropped: redundant | Coarser version of dzgroup |
| num_co | Number of comorbidities | count | count | 0 to 9 | 0.0 | feature |  |
| edu | Years of education | numeric | years | 0 to 31 | 17.9 | audit only | Socioeconomic field, not used to predict |
| income | Household income category | categorical | - | under $11k (2855); $11-$25k (1527); $25-$50k (1057); >$50k (684) | 32.8 | audit only | Socioeconomic field, not used to predict |
| scoma | SUPPORT coma score (from Glasgow coma scale), day 3 | numeric | score 0-100 | 0 to 100 | 0.0 | feature | 0 = no coma |
| charges | Hospital charges | numeric | US dollars | 1169 to 1.435e+06 | 1.9 | excluded: accrues after day 3 |  |
| totcst | Total ratio-of-costs-to-charges (RCC) cost | numeric | US dollars | 0 to 6.332e+05 | 9.8 | excluded: accrues after day 3 |  |
| totmcst | Total micro-cost | numeric | US dollars | -102.7 to 7.107e+05 | 38.2 | excluded: accrues after day 3 |  |
| avtisst | Average TISS score over days 3-25 | numeric | score | 1 to 83 | 0.9 | excluded: uses data after day 3 | Treatment intensity |
| race | Race / ethnicity | categorical | - | white (7191); black (1391); hispanic (290); other (112); asian (79) | 0.5 | audit only | Used for fairness checks in Step 5 |
| sps | SUPPORT physiology score, day 3 | numeric | score | 0.2 to 99.19 | 0.0 | excluded: pre-built prognostic score |  |
| aps | APACHE III physiology score, day 3 | numeric | score | 0 to 143 | 0.0 | excluded: pre-built prognostic score |  |
| surv2m | SUPPORT model 2-month survival estimate, day 3 | numeric | probability | 0 to 0.97 | 0.0 | excluded: benchmark |  |
| surv6m | SUPPORT model 6-month survival estimate, day 3 | numeric | probability | 0 to 0.948 | 0.0 | benchmark (comparison only) | Stored as bench_surv6m |
| hday | Day in hospital at study entry | numeric | days | 1 to 148 | 0.0 | feature |  |
| diabetes | Diabetes as a comorbidity | binary | 0/1 | 0, 1 | 0.0 | feature |  |
| dementia | Dementia as a comorbidity | binary | 0/1 | 0, 1 | 0.0 | feature |  |
| ca | Cancer status | categorical | - | no (5995); metastatic (1858); yes (1252) | 0.0 | feature | no / yes / metastatic |
| prg2m | Physician 2-month survival estimate | numeric | probability | 0 to 1 | 18.1 | excluded: existing clinician prognosis | Comparison only; 18% missing |
| prg6m | Physician 6-month survival estimate | numeric | probability | 0 to 1 | 17.9 | excluded: existing clinician prognosis | Comparison only; 18% missing |
| dnr | Do-not-resuscitate order status | categorical | - | no dnr (5880); dnr after sadm (2956); dnr before sadm (239) | 0.3 | excluded: order may follow day 3 | no dnr / dnr before sadm / dnr after sadm |
| dnrday | Day of DNR order | numeric | days | -88 to 285 | 0.3 | excluded: order may follow day 3 |  |
| meanbp | Mean arterial blood pressure, day 3 | numeric | mmHg | 0 to 195 | 0.0 | feature | 0 treated as missing |
| wblc | White blood cell count, day 3 | numeric | x1000 cells/uL | 0 to 200 | 2.3 | feature | 0 treated as missing |
| hrt | Heart rate, day 3 | numeric | beats/min | 0 to 300 | 0.0 | feature | 0 treated as missing |
| resp | Respiratory rate, day 3 | numeric | breaths/min | 0 to 90 | 0.0 | feature | 0 treated as missing |
| temp | Temperature, day 3 | numeric | degrees C | 31.7 to 41.7 | 0.0 | feature |  |
| pafi | PaO2/(0.01 x FiO2), day 3 | numeric | mmHg | 12 to 890.4 | 25.5 | feature | Oxygenation ratio |
| alb | Serum albumin, day 3 | numeric | g/dL | 0.4 to 29 | 37.0 | feature |  |
| bili | Bilirubin, day 3 | numeric | mg/dL | 0.09999 to 63 | 28.6 | feature |  |
| crea | Serum creatinine, day 3 | numeric | mg/dL | 0.09999 to 21.5 | 0.7 | feature |  |
| sod | Serum sodium, day 3 | numeric | mEq/L | 110 to 181 | 0.0 | feature |  |
| ph | Arterial serum pH, day 3 | numeric | pH units | 6.829 to 7.77 | 25.1 | feature |  |
| glucose | Glucose, day 3 | numeric | mg/dL | 0 to 1092 | 49.4 | feature | 0 treated as missing |
| bun | Blood urea nitrogen, day 3 | numeric | mg/dL | 1 to 300 | 47.8 | feature |  |
| urine | Urine output, day 3 | numeric | mL/day | 0 to 9000 | 53.4 | feature |  |
| adlp | Activities of daily living (ADL), patient report, day 3 | ordinal | score 0-7 | 0 to 7 | 62.0 | feature | Higher = more dependent (from the sfdm2 definition) |
| adls | ADL, surrogate report, day 3 | ordinal | score 0-7 | 0 to 7 | 31.5 | feature | Higher = more dependent |
| sfdm2 | Functional disability at 2 months | ordinal | 5 levels | <2 mo. follow-up (3123); no(M2 and SIP pres) (3061); adl>=4 (>=5 if sur) (916); SIP>=30 (564); Coma or Intub (41) | 15.4 | excluded: measured at 2 months |  |
| adlsc | ADL imputed and calibrated to the surrogate scale, day 3 | ordinal | score 0-7 | 0 to 7.073 | 0.0 | feature |  |
| died_180d | Died within 180 days of study entry (derived: death == 1 and d_time <= 180) | binary | 0/1 | 0, 1 | 0.0 | target | 46.8% positive |
