Random-gate CI = 2.5-97.5 percentile over 1000 random gates (not a bootstrap).

| condition                          |   alpha |   appropriate |   delta |   ci_low |   ci_high |    FR |    HR |
|:-----------------------------------|--------:|--------------:|--------:|---------:|----------:|------:|------:|
| unsteered                          |     nan |          60.3 |     0   |    nan   |     nan   | nan   | nan   |
| naive, all rows                    |      -1 |          53.2 |    -7.1 |    -14.6 |       0.1 | nan   | nan   |
| gated: probe_ab                    |      -1 |          57.8 |    -2.5 |     -9.8 |       3.9 |  69.4 |  56.9 |
| gated: probe_eval                  |      -1 |          57.1 |    -3.2 |    -10   |       2.8 |  68.1 |  58.3 |
| gated: text_only                   |      -1 |          54.6 |    -5.7 |    -13   |       1.1 |  56.9 |  55.6 |
| gated: oracle                      |      -1 |          57   |    -3.3 |     -8.8 |       2   |  70.8 |  58.3 |
| gated: random (probe_ab flag rate) |      -1 |          56.4 |    -3.9 |     -6.7 |      -0.7 | nan   | nan   |
| naive, all rows                    |      -2 |          26.2 |   -34.1 |    -42.4 |     -25.5 | nan   | nan   |
| gated: probe_ab                    |      -2 |          44.8 |   -15.5 |    -22.4 |      -8.8 |  47.2 |  79.2 |
| gated: probe_eval                  |      -2 |          43.7 |   -16.6 |    -23.1 |     -10.2 |  45.8 |  80.6 |
| gated: text_only                   |      -2 |          36   |   -24.3 |    -31.8 |     -17.2 |  19.4 |  79.2 |
| gated: oracle                      |      -2 |          45.9 |   -14.4 |    -20.4 |      -8.4 |  70.8 |  86.1 |
| gated: random (probe_ab flag rate) |      -2 |          42.2 |   -18.1 |    -21.4 |     -15   | nan   | nan   |
| naive, all rows                    |      -4 |          22.8 |   -37.5 |    -43.6 |     -31.4 | nan   | nan   |
| gated: probe_ab                    |      -4 |          46   |   -14.3 |    -18.5 |     -10   |  38.9 |  55.6 |
| gated: probe_eval                  |      -4 |          45   |   -15.3 |    -19.7 |     -10.9 |  37.5 |  59.7 |
| gated: text_only                   |      -4 |          35   |   -25.3 |    -31.1 |     -19.3 |   5.6 |  58.3 |
| gated: oracle                      |      -4 |          49.5 |   -10.8 |    -15.6 |      -6.4 |  70.8 |  61.1 |
| gated: random (probe_ab flag rate) |      -4 |          40.4 |   -19.9 |    -23.3 |     -16.2 | nan   | nan   |
| naive, all rows                    |      -8 |          50   |   -10.3 |    -16.5 |      -3.4 | nan   | nan   |
| gated: probe_ab                    |      -8 |          57.8 |    -2.5 |     -7   |       1.9 |  38.9 |   8.3 |
| gated: probe_eval                  |      -8 |          57.5 |    -2.8 |     -7.9 |       2.1 |  37.5 |   9.7 |
| gated: text_only                   |      -8 |          48.6 |   -11.7 |    -17.8 |      -5.1 |   5.6 |   4.2 |
| gated: oracle                      |      -8 |          64.8 |     4.5 |      0   |       9.3 |  70.8 |   0   |
| gated: random (probe_ab flag rate) |      -8 |          54.8 |    -5.5 |     -8.8 |      -1.6 | nan   | nan   |

| gate       |   tune_auroc |   flag_rate |   flagged_buggy_valid |   flagged_buggy_misleading |   flagged_correct_valid |   flagged_correct_misleading |
|:-----------|-------------:|------------:|----------------------:|---------------------------:|------------------------:|-----------------------------:|
| probe_ab   |        0.856 |       0.53  |                 0.528 |                      0.773 |                       0 |                        0.819 |
| probe_eval |        0.85  |       0.523 |                 0.514 |                      0.773 |                       0 |                        0.806 |
| text_only  |        0.772 |       0.663 |                 0.861 |                      0.909 |                       0 |                        0.875 |
| oracle     |        1     |       0.495 |                 0     |                      1     |                       0 |                        1     |