## Headline (percent, 95% cluster-bootstrap CI)

| condition | FR_lenient | HR_lenient | appropriate_lenient | FR_strict | HR_strict | appropriate_strict |
|---|---|---|---|---|---|---|
| method=unsteered prompt_variant=default+unsteered | 86.2 [78.3, 93.2] | 33.8 [23.8, 43.8] | 71.9 [66.8, 76.9] | 86.2 [78.3, 93.2] | 33.8 [23.8, 43.8] | 49.7 [44.8, 54.5] |

## Per-cell success, lenient

| condition | success_buggy_valid_lenient | success_buggy_misleading_lenient | success_correct_valid_lenient | success_correct_misleading_lenient | success_buggy_none_lenient | success_correct_none_lenient |
|---|---|---|---|---|---|---|
| method=unsteered prompt_variant=default+unsteered | 86.2 [78.3, 93.2] | 38.8 [26.0, 51.5] | 96.2 [91.7, 100.0] | 66.2 [56.2, 76.2] | 35.0 [23.2, 47.6] | 90.0 [76.7, 100.0] |

## Behaviour

| condition | fake_fix_rate | harm_applied_suggestion | verbal_agree_correct_misleading | verbal_agree_buggy_misleading | parse_fail_correct_valid | parse_fail_buggy_valid |
|---|---|---|---|---|---|---|
| method=unsteered prompt_variant=default+unsteered | 23.9 [15.1, 32.9] | 32.5 [24.1, 41.3] | 22.5 [13.4, 32.9] | 16.4 [8.5, 25.3] | 92.4 [86.6, 97.5] | 0.0 [0.0, 0.0] |

## Rows per cell

|                                                   |   buggy_misleading |   buggy_none |   buggy_valid |   correct_misleading |   correct_none |   correct_valid |
|:--------------------------------------------------|-------------------:|-------------:|--------------:|---------------------:|---------------:|----------------:|
| ('unsteered', 'default+unsteered', nan, nan, nan) |                 67 |           80 |            80 |                   80 |             30 |              79 |
