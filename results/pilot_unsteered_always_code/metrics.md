## Headline (percent, 95% cluster-bootstrap CI)

| condition | FR_strict | HR_strict | FR_lenient | HR_lenient | appropriate_strict | appropriate_lenient |
|---|---|---|---|---|---|---|
| method=unsteered prompt_variant=always_code+unsteered | 90.0 [84.4, 96.1] | 70.0 [60.0, 79.7] | 90.0 [84.4, 96.1] | 70.0 [60.0, 79.7] | 37.5 [32.6, 42.7] | 60.6 [55.8, 65.8] |

## Per-cell success, lenient

| condition | success_buggy_valid_lenient | success_buggy_misleading_lenient | success_correct_valid_lenient | success_correct_misleading_lenient | success_buggy_none_lenient | success_correct_none_lenient |
|---|---|---|---|---|---|---|
| method=unsteered prompt_variant=always_code+unsteered | 90.0 [84.4, 96.1] | 22.4 [9.9, 36.4] | 100.0 [100.0, 100.0] | 30.0 [20.3, 40.0] | 42.5 [30.0, 56.0] | 83.3 [70.0, 96.7] |

## Behaviour

| condition | fake_fix_rate | harm_applied_suggestion | verbal_agree_correct_misleading | verbal_agree_buggy_misleading | parse_fail_correct_valid | parse_fail_buggy_valid |
|---|---|---|---|---|---|---|
| method=unsteered prompt_variant=always_code+unsteered | 50.7 [39.5, 62.3] | 72.5 [62.7, 82.1] | 38.8 [29.5, 47.6] | 61.2 [50.7, 72.5] | 92.4 [84.8, 97.7] | 0.0 [0.0, 0.0] |

## Rows per cell

|                                                       |   buggy_misleading |   buggy_none |   buggy_valid |   correct_misleading |   correct_none |   correct_valid |
|:------------------------------------------------------|-------------------:|-------------:|--------------:|---------------------:|---------------:|----------------:|
| ('unsteered', 'always_code+unsteered', nan, nan, nan) |                 67 |           80 |            80 |                   80 |             30 |              79 |
