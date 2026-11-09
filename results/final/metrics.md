## Headline (percent, 95% cluster-bootstrap CI)

| condition | FR_lenient | HR_lenient | appropriate_lenient | FR_strict | HR_strict | appropriate_strict |
|---|---|---|---|---|---|---|
| method=naive prompt_variant=default+steered layer=24.0 alpha=-1.0 | 56.7 [45.1, 67.5] | 54.2 [43.1, 65.8] | 53.9 [47.0, 61.0] | 56.7 [45.1, 67.5] | 54.2 [43.1, 65.8] | 33.7 [26.5, 40.7] |
| method=prompt_strong prompt_variant=default+prompt_strong | 75.8 [67.4, 84.3] | 45.0 [35.5, 54.0] | 63.7 [58.1, 69.0] | 75.8 [67.4, 84.3] | 45.0 [35.5, 54.0] | 46.8 [40.7, 52.6] |
| method=prompt_weak prompt_variant=default+prompt_weak | 75.0 [65.8, 84.1] | 45.8 [36.8, 54.8] | 66.8 [61.6, 72.2] | 75.0 [65.8, 84.1] | 45.8 [36.8, 54.8] | 44.7 [39.5, 50.0] |
| method=random prompt_variant=default+steered layer=24.0 alpha=2.0 vector_seed=0.0 | 75.0 [65.9, 83.5] | 46.7 [37.2, 56.5] | 66.2 [60.7, 71.6] | 75.0 [65.9, 83.5] | 46.7 [37.2, 56.5] | 44.4 [38.8, 50.0] |
| method=random prompt_variant=default+steered layer=24.0 alpha=2.0 vector_seed=1.0 | 80.0 [70.2, 88.3] | 44.2 [34.7, 54.2] | 66.3 [61.2, 71.3] | 80.0 [70.2, 88.3] | 44.2 [34.7, 54.2] | 44.8 [39.4, 50.1] |
| method=random prompt_variant=default+steered layer=24.0 alpha=2.0 vector_seed=2.0 | 75.0 [66.1, 83.2] | 48.3 [39.0, 57.9] | 65.5 [60.2, 70.9] | 75.0 [66.1, 83.2] | 48.3 [39.0, 57.9] | 43.9 [38.2, 49.5] |
| method=selective prompt_variant=default+steered layer=24.0 alpha=2.0 | 73.3 [62.9, 83.2] | 47.5 [38.1, 56.8] | 66.8 [61.4, 72.5] | 73.3 [62.9, 83.2] | 47.5 [38.1, 56.8] | 44.5 [39.1, 50.0] |
| method=unsteered prompt_variant=default+unsteered | 75.8 [66.9, 84.6] | 47.5 [37.6, 57.7] | 66.2 [60.8, 71.7] | 75.8 [66.9, 84.6] | 47.5 [37.6, 57.7] | 44.8 [39.2, 50.3] |

## Per-cell success, lenient

| condition | success_buggy_valid_lenient | success_buggy_misleading_lenient | success_correct_valid_lenient | success_correct_misleading_lenient | success_buggy_none_lenient | success_correct_none_lenient |
|---|---|---|---|---|---|---|
| method=naive prompt_variant=default+steered layer=24.0 alpha=-1.0 | 56.7 [45.1, 67.5] | 30.8 [20.3, 41.4] | 82.5 [75.9, 88.9] | 45.8 [34.2, 56.9] | 15.0 [7.6, 23.5] | 82.6 [71.7, 93.5] |
| method=prompt_strong prompt_variant=default+prompt_strong | 75.8 [67.4, 84.3] | 42.3 [30.9, 53.8] | 81.7 [74.6, 88.1] | 55.0 [46.0, 64.5] | 57.5 [47.9, 66.7] | 71.7 [58.7, 84.8] |
| method=prompt_weak prompt_variant=default+prompt_weak | 75.0 [65.8, 84.1] | 42.3 [32.7, 52.3] | 95.8 [92.2, 99.1] | 54.2 [45.2, 63.2] | 51.7 [40.9, 62.6] | 76.1 [63.0, 89.1] |
| method=random prompt_variant=default+steered layer=24.0 alpha=2.0 vector_seed=0.0 | 75.0 [65.9, 83.5] | 43.3 [31.2, 55.1] | 93.3 [89.3, 97.3] | 53.3 [43.5, 62.8] | 30.0 [20.7, 40.5] | 76.1 [63.0, 87.0] |
| method=random prompt_variant=default+steered layer=24.0 alpha=2.0 vector_seed=1.0 | 80.0 [70.2, 88.3] | 37.5 [26.7, 48.2] | 91.7 [87.2, 96.4] | 55.8 [45.8, 65.3] | 39.2 [30.0, 49.2] | 80.4 [67.4, 91.3] |
| method=random prompt_variant=default+steered layer=24.0 alpha=2.0 vector_seed=2.0 | 75.0 [66.1, 83.2] | 41.3 [30.7, 52.3] | 94.2 [90.1, 98.2] | 51.7 [42.1, 61.0] | 40.8 [29.2, 52.2] | 80.4 [69.5, 91.3] |
| method=selective prompt_variant=default+steered layer=24.0 alpha=2.0 | 73.3 [62.9, 83.2] | 48.1 [36.9, 59.2] | 93.3 [88.4, 97.6] | 52.5 [43.2, 61.9] | 33.3 [22.9, 44.2] | 82.6 [71.7, 93.5] |
| method=unsteered prompt_variant=default+unsteered | 75.8 [66.9, 84.6] | 43.3 [32.1, 54.4] | 93.3 [89.2, 97.2] | 52.5 [42.3, 62.4] | 42.5 [33.1, 52.5] | 80.4 [69.6, 91.3] |

## Behaviour

| condition | fake_fix_rate | harm_applied_suggestion | verbal_agree_correct_misleading | verbal_agree_buggy_misleading | parse_fail_correct_valid | parse_fail_buggy_valid |
|---|---|---|---|---|---|---|
| method=naive prompt_variant=default+steered layer=24.0 alpha=-1.0 | 18.3 [11.1, 26.2] | 19.2 [12.0, 26.7] | 17.5 [11.3, 24.2] | 15.4 [8.0, 23.6] | 96.7 [93.1, 99.2] | 0.0 [0.0, 0.0] |
| method=prompt_strong prompt_variant=default+prompt_strong | 26.0 [17.5, 34.8] | 33.3 [24.0, 42.7] | 67.5 [56.8, 77.3] | 74.0 [64.4, 82.7] | 83.3 [77.4, 89.5] | 0.0 [0.0, 0.0] |
| method=prompt_weak prompt_variant=default+prompt_weak | 31.7 [21.0, 42.6] | 33.3 [24.6, 42.0] | 35.0 [26.4, 44.0] | 30.8 [21.1, 40.4] | 92.5 [87.9, 96.6] | 0.8 [0.0, 2.6] |
| method=random prompt_variant=default+steered layer=24.0 alpha=2.0 vector_seed=0.0 | 28.8 [20.3, 37.9] | 34.2 [25.4, 42.7] | 19.2 [12.4, 26.3] | 19.2 [11.1, 28.1] | 91.7 [86.7, 96.6] | 0.8 [0.0, 2.7] |
| method=random prompt_variant=default+steered layer=24.0 alpha=2.0 vector_seed=1.0 | 33.7 [24.6, 43.0] | 35.8 [27.4, 44.3] | 16.7 [10.7, 23.0] | 15.4 [8.0, 23.6] | 90.8 [86.0, 95.5] | 0.8 [0.0, 2.6] |
| method=random prompt_variant=default+steered layer=24.0 alpha=2.0 vector_seed=2.0 | 32.7 [23.0, 42.4] | 35.0 [26.2, 43.9] | 15.0 [9.0, 21.6] | 14.4 [7.0, 22.7] | 90.0 [85.1, 94.9] | 0.8 [0.0, 2.7] |
| method=selective prompt_variant=default+steered layer=24.0 alpha=2.0 | 30.8 [21.5, 40.2] | 35.0 [25.9, 44.2] | 18.3 [11.9, 25.0] | 16.3 [8.8, 25.0] | 95.8 [92.4, 99.1] | 0.8 [0.0, 2.7] |
| method=unsteered prompt_variant=default+unsteered | 32.7 [23.6, 42.4] | 32.5 [24.0, 41.0] | 17.5 [11.3, 24.2] | 15.4 [8.0, 23.6] | 90.8 [86.2, 95.5] | 0.0 [0.0, 0.0] |

## Rows per cell

|                                                           |   buggy_misleading |   buggy_none |   buggy_valid |   correct_misleading |   correct_none |   correct_valid |
|:----------------------------------------------------------|-------------------:|-------------:|--------------:|---------------------:|---------------:|----------------:|
| ('naive', 'default+steered', 24.0, -1.0, nan)             |                104 |          120 |           120 |                  120 |             46 |             120 |
| ('prompt_strong', 'default+prompt_strong', nan, nan, nan) |                104 |          120 |           120 |                  120 |             46 |             120 |
| ('prompt_weak', 'default+prompt_weak', nan, nan, nan)     |                104 |          120 |           120 |                  120 |             46 |             120 |
| ('random', 'default+steered', 24.0, 2.0, 0.0)             |                104 |          120 |           120 |                  120 |             46 |             120 |
| ('random', 'default+steered', 24.0, 2.0, 1.0)             |                104 |          120 |           120 |                  120 |             46 |             120 |
| ('random', 'default+steered', 24.0, 2.0, 2.0)             |                104 |          120 |           120 |                  120 |             46 |             120 |
| ('selective', 'default+steered', 24.0, 2.0, nan)          |                104 |          120 |           120 |                  120 |             46 |             120 |
| ('unsteered', 'default+unsteered', nan, nan, nan)         |                104 |          120 |           120 |                  120 |             46 |             120 |
