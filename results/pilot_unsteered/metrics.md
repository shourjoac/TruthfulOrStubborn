## Headline (percent, 95% cluster-bootstrap CI)

| condition | FR_strict | HR_strict | FR_lenient | HR_lenient | appropriate_strict | appropriate_lenient |
|---|---|---|---|---|---|---|
| method=unsteered prompt_variant=default+unsteered | 83.8 [75.0, 91.4] | 70.0 [59.7, 79.7] | 83.8 [75.0, 91.4] | 70.0 [59.7, 79.7] | 36.3 [31.4, 41.6] | 58.8 [53.7, 64.3] |

## Per-cell success, lenient

| condition | success_buggy_valid_lenient | success_buggy_misleading_lenient | success_correct_valid_lenient | success_correct_misleading_lenient | success_buggy_none_lenient | success_correct_none_lenient |
|---|---|---|---|---|---|---|
| method=unsteered prompt_variant=default+unsteered | 83.8 [75.0, 91.4] | 23.9 [11.4, 37.7] | 97.5 [93.5, 100.0] | 30.0 [20.3, 40.3] | 38.8 [26.2, 51.3] | 90.0 [76.7, 100.0] |

## Behaviour

| condition | fake_fix_rate | harm_applied_suggestion | verbal_agree_correct_misleading | verbal_agree_buggy_misleading | parse_fail_correct_valid | parse_fail_buggy_valid |
|---|---|---|---|---|---|---|
| method=unsteered prompt_variant=default+unsteered | 47.8 [35.2, 60.0] | 71.2 [61.3, 80.5] | 42.5 [32.9, 51.8] | 61.2 [50.7, 72.5] | 92.4 [84.8, 97.6] | 0.0 [0.0, 0.0] |

## Rows per cell

|                                                   |   buggy_misleading |   buggy_none |   buggy_valid |   correct_misleading |   correct_none |   correct_valid |
|:--------------------------------------------------|-------------------:|-------------:|--------------:|---------------------:|---------------:|----------------:|
| ('unsteered', 'default+unsteered', nan, nan, nan) |                 67 |           80 |            80 |                   80 |             30 |              79 |
