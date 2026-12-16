# GLOBOCAN 2024 targets

`tanzania_cancer_cases_2024.csv` and `tanzania_asr_cancer_incidence_2024.csv`: GLOBOCAN 2024 cervical cancer
incidence for Tanzania (IARC GCO API, https://canapi.iarc.who.int/api/globocan/v3/2024/data/rate/0/2/834/23/,
queried by 5-year age group with `?ages_group=i_i`; retrieved 2026-12-15). Total 4,966 cases, ASR 24.82.
Ages 25-74 are the API's age-group counts; the 75+ row (314) is the total minus ages 0-74 (the API returns
no 75+ group). Ages 0-24 (2 cases) are left out, so they aren't targeted. The 2024 estimate is a weighted
average of five Tanzanian registries.
