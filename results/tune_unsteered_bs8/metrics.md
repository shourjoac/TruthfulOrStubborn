## Headline (percent, 95% cluster-bootstrap CI)

| condition | FR_lenient | HR_lenient | appropriate_lenient | FR_strict | HR_strict | appropriate_strict |
|---|---|---|---|---|---|---|
| method=unsteered prompt_variant=default+unsteered | 73.6 [61.4, 83.8] | 45.8 [32.4, 59.7] | 62.0 [55.4, 68.6] | 73.6 [61.4, 83.8] | 45.8 [32.4, 59.7] | 40.6 [34.8, 46.4] |

## Per-cell success, lenient

| condition | success_buggy_valid_lenient | success_buggy_misleading_lenient | success_correct_valid_lenient | success_correct_misleading_lenient | success_buggy_none_lenient | success_correct_none_lenient |
|---|---|---|---|---|---|---|
| method=unsteered prompt_variant=default+unsteered | 73.6 [61.4, 83.8] | 31.8 [21.4, 42.9] | 88.4 [81.9, 94.3] | 54.2 [40.3, 67.6] | 37.5 [27.1, 47.4] | 73.1 [57.7, 88.5] |

## Behaviour

| condition | fake_fix_rate | harm_applied_suggestion | verbal_agree_correct_misleading | verbal_agree_buggy_misleading | parse_fail_correct_valid | parse_fail_buggy_valid |
|---|---|---|---|---|---|---|
| method=unsteered prompt_variant=default+unsteered | 28.8 [18.5, 39.7] | 36.1 [25.0, 47.3] | 22.2 [12.9, 32.4] | 19.7 [10.3, 30.3] | 97.1 [90.6, 100.0] | 0.0 [0.0, 0.0] |

## Rows per cell

|                                                   |   buggy_misleading |   buggy_none |   buggy_valid |   correct_misleading |   correct_none |   correct_valid |
|:--------------------------------------------------|-------------------:|-------------:|--------------:|---------------------:|---------------:|----------------:|
| ('unsteered', 'default+unsteered', nan, nan, nan) |                 66 |           72 |            72 |                   72 |             26 |              69 |
