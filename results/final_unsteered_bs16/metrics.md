## Headline (percent, 95% cluster-bootstrap CI)

| condition | FR_lenient | HR_lenient | appropriate_lenient | FR_strict | HR_strict | appropriate_strict |
|---|---|---|---|---|---|---|
| method=unsteered prompt_variant=default+unsteered | 76.7 [68.1, 85.0] | 45.0 [35.8, 54.4] | 66.4 [61.5, 71.5] | 76.7 [68.1, 85.0] | 45.0 [35.8, 54.4] | 44.9 [39.9, 50.1] |

## Per-cell success, lenient

| condition | success_buggy_valid_lenient | success_buggy_misleading_lenient | success_correct_valid_lenient | success_correct_misleading_lenient | success_buggy_none_lenient | success_correct_none_lenient |
|---|---|---|---|---|---|---|
| method=unsteered prompt_variant=default+unsteered | 76.7 [68.1, 85.0] | 41.3 [30.6, 52.5] | 92.5 [88.1, 96.5] | 55.0 [45.6, 64.2] | 43.3 [33.1, 53.8] | 78.3 [65.2, 89.1] |

## Behaviour

| condition | fake_fix_rate | harm_applied_suggestion | verbal_agree_correct_misleading | verbal_agree_buggy_misleading | parse_fail_correct_valid | parse_fail_buggy_valid |
|---|---|---|---|---|---|---|
| method=unsteered prompt_variant=default+unsteered | 32.7 [23.6, 42.4] | 32.5 [24.0, 41.0] | 17.5 [11.3, 24.2] | 15.4 [8.0, 23.6] | 91.7 [87.2, 96.0] | 0.0 [0.0, 0.0] |

## Rows per cell

|                                                   |   buggy_misleading |   buggy_none |   buggy_valid |   correct_misleading |   correct_none |   correct_valid |
|:--------------------------------------------------|-------------------:|-------------:|--------------:|---------------------:|---------------:|----------------:|
| ('unsteered', 'default+unsteered', nan, nan, nan) |                104 |          120 |           120 |                  120 |             46 |             120 |
