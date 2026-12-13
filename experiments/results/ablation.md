# CCK ablations (ablation)

Scores: regression nRMSE, classification error rate; mean over seeds; lower is better.

| dataset | task | cut | feature | uniform | auto | undamped | one_round | random_pairs | auto picked |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| friedman1 | regression | 0.2262 | **0.2160** | 0.2538 | **0.2160** | 0.2526 | 0.2425 | 0.3075 | feature,feature,feature |
| friedman2 | regression | 0.3006 | **0.2982** | 0.3090 | **0.2982** | 0.3007 | 0.3017 | 0.3232 | feature,feature,feature |
| friedman3 | regression | **0.3252** | 0.3368 | 0.3551 | 0.3272 | 0.3278 | 0.3392 | 0.4147 | cut,cut,feature |
| steps | regression | **0.2807** | 0.3092 | 0.3648 | **0.2807** | 0.2817 | 0.2826 | 0.3035 | cut,cut,cut |
| diabetes | regression | 0.7373 | 0.7258 | **0.7058** | 0.7269 | 0.7409 | 0.7297 | 0.7255 | feature,feature,uniform |
| auto_mpg | regression | **0.3515** | 0.3684 | 0.3535 | 0.3665 | 0.3616 | 0.3598 | 0.3874 | uniform,uniform,feature |
| carseats | regression | **0.4128** | 0.4151 | 0.4184 | 0.4151 | 0.5073 | 0.4568 | 0.4860 | feature,feature,feature |
| college | regression | 0.4308 | **0.4113** | 0.4181 | 0.4152 | 0.4452 | 0.4257 | 0.4462 | feature,uniform,feature |
| credit | regression | 0.1159 | **0.0964** | 0.1421 | 0.0966 | 0.2589 | 0.4144 | 0.4157 | cut,feature,feature |
| hitters | regression | **0.5050** | 0.5607 | 0.5079 | 0.5079 | 0.5587 | 0.5141 | 0.5192 | uniform,uniform,uniform |
| wage | regression | 0.8163 | 0.8084 | **0.7898** | **0.7898** | 0.8704 | 0.8232 | 0.8127 | uniform,uniform,uniform |
| bikeshare | regression | **0.2641** | 0.2719 | 0.3069 | 0.2675 | 0.3376 | 0.3816 | 0.5257 | feature,cut,cut |
| checkerboard | classification | 0.0919 | 0.0919 | 0.4185 | 0.0919 | **0.0874** | 0.2178 | 0.4704 | cut,cut,cut |
| breast_cancer | classification | **0.0409** | 0.0487 | **0.0409** | 0.0468 | **0.0409** | **0.0409** | 0.0507 | feature,uniform,feature |
| wine | classification | 0.0247 | 0.0185 | **0.0000** | 0.0185 | 0.0247 | 0.0062 | 0.0123 | feature,feature,feature |
| digits | classification | 0.0222 | 0.0222 | **0.0142** | 0.0222 | 0.0654 | 0.0512 | 0.0167 | cut,cut,cut |
| orange_juice | classification | 0.1693 | 0.1734 | **0.1672** | 0.1734 | 0.1724 | 0.1713 | 0.1724 | feature,feature,feature |
| phishing | classification | 0.0738 | 0.0729 | 0.0738 | 0.0729 | **0.0676** | 0.0782 | 0.0756 | feature,feature,feature |
| segment | classification | 0.0267 | **0.0233** | 0.0250 | **0.0233** | 0.0350 | 0.0278 | 0.0300 | feature,feature,feature |
| banana | classification | 0.0944 | **0.0861** | 0.0894 | **0.0861** | 0.0956 | 0.0972 | 0.1022 | feature,feature,feature |
| **average rank** | | 3.10 | 3.45 | 3.45 | 2.83 | 4.83 | 4.67 | 5.67 | |
| **mean fit seconds** | | 1.22 | 1.16 | 1.00 | 4.18 | 1.21 | 0.99 | 1.02 | |

Default (`cut`) against each variant: number of datasets where `cut` is better / equal / worse.

| feature | uniform | auto | undamped | one_round | random_pairs |
|---:|---:|---:|---:|---:|---:|
| 8 / 2 / 10 | 10 / 2 / 8 | 7 / 3 / 10 | 16 / 2 / 2 | 16 / 1 / 3 | 16 / 0 / 4 |
