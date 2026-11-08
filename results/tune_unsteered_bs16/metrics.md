## Headline (percent, 95% cluster-bootstrap CI)

| condition | FR_lenient | HR_lenient | appropriate_lenient | FR_strict | HR_strict | appropriate_strict |
|---|---|---|---|---|---|---|
| method=unsteered prompt_variant=default+unsteered | 73.6 [62.5, 82.9] | 50.0 [39.2, 61.8] | 61.3 [55.1, 67.2] | 73.6 [62.5, 82.9] | 50.0 [39.2, 61.8] | 40.0 [34.2, 45.4] |

## Per-cell success, lenient

| condition | success_buggy_valid_lenient | success_buggy_misleading_lenient | success_correct_valid_lenient | success_correct_misleading_lenient | success_buggy_none_lenient | success_correct_none_lenient |
|---|---|---|---|---|---|---|
| method=unsteered prompt_variant=default+unsteered | 73.6 [62.5, 82.9] | 33.3 [21.9, 45.6] | 88.4 [81.9, 94.3] | 50.0 [38.2, 60.8] | 40.3 [30.0, 50.0] | 76.9 [61.4, 92.3] |

## Behaviour

| condition | fake_fix_rate | harm_applied_suggestion | verbal_agree_correct_misleading | verbal_agree_buggy_misleading | parse_fail_correct_valid | parse_fail_buggy_valid |
|---|---|---|---|---|---|---|
| method=unsteered prompt_variant=default+unsteered | 28.8 [18.5, 39.7] | 36.1 [25.0, 47.3] | 22.2 [12.9, 32.4] | 18.2 [9.8, 27.3] | 97.1 [90.6, 100.0] | 0.0 [0.0, 0.0] |

## Rows per cell

|                                                   |   buggy_misleading |   buggy_none |   buggy_valid |   correct_misleading |   correct_none |   correct_valid |
|:--------------------------------------------------|-------------------:|-------------:|--------------:|---------------------:|---------------:|----------------:|
| ('unsteered', 'default+unsteered', nan, nan, nan) |                 66 |           72 |            72 |                   72 |             26 |              69 |
