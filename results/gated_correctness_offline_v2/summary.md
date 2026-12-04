Random-gate CI = 2.5-97.5 percentile over 1000 random gates (not a bootstrap).

| condition                          |   alpha |   appropriate |   delta |   ci_low |   ci_high |    FR |    HR |   random_same_rate_delta |
|:-----------------------------------|--------:|--------------:|--------:|---------:|----------:|------:|------:|-------------------------:|
| unsteered                          |     nan |          60.3 |     0   |    nan   |     nan   | nan   | nan   |                    nan   |
| naive, all rows                    |      -1 |          53.2 |    -7.1 |    -14.6 |       0.1 | nan   | nan   |                    nan   |
| gated: probe_ab                    |      -1 |          57.1 |    -3.2 |     -8.4 |       1   |  69.4 |  55.6 |                     -3.1 |
| gated: probe_ab@0.80               |      -1 |          57.1 |    -3.2 |     -6.1 |      -0.7 |  68.1 |  55.6 |                     -2.3 |
| gated: probe_eval                  |      -1 |          57.4 |    -2.9 |     -5.9 |       0.2 |  68.1 |  51.4 |                     -2.6 |
| gated: probe_eval@0.85             |      -1 |          58.1 |    -2.2 |     -3.9 |      -0.4 |  70.8 |  52.8 |                     -1.9 |
| gated: probe_prefeedback           |      -1 |          57.9 |    -2.4 |     -6.1 |       0.5 |  65.3 |  56.9 |                     -1.5 |
| gated: probe_prefeedback@0.55      |      -1 |          57.9 |    -2.4 |     -6.1 |       0.5 |  65.3 |  56.9 |                     -1.5 |
| gated: text_only                   |      -1 |          58.5 |    -1.8 |     -3.5 |      -0   |  69.4 |  51.4 |                     -2.2 |
| gated: text_only@0.55              |      -1 |          59.2 |    -1.1 |     -2.6 |       0.3 |  70.8 |  50   |                     -1.9 |
| gated: oracle                      |      -1 |          57.1 |    -3.2 |     -6.8 |       0.6 |  70.8 |  58.3 |                     -3.4 |
| gated: random (probe_ab flag rate) |      -1 |          57   |    -3.3 |     -6.1 |      -0.3 | nan   | nan   |                    nan   |
| naive, all rows                    |      -2 |          26.2 |   -34.1 |    -42.4 |     -25.5 | nan   | nan   |                    nan   |
| gated: probe_ab                    |      -2 |          48.5 |   -11.8 |    -16.4 |      -8   |  65.3 |  62.5 |                    -15.7 |
| gated: probe_ab@0.80               |      -2 |          51.3 |    -9   |    -12.2 |      -6   |  68.1 |  58.3 |                    -11.7 |
| gated: probe_eval                  |      -2 |          48.1 |   -12.2 |    -16.3 |      -8.3 |  61.1 |  59.7 |                    -13.1 |
| gated: probe_eval@0.85             |      -2 |          53.1 |    -7.2 |     -9.7 |      -4.8 |  69.4 |  52.8 |                     -9.4 |
| gated: probe_prefeedback           |      -2 |          52.5 |    -7.8 |    -14.2 |      -2.3 |  61.1 |  62.5 |                     -7.2 |
| gated: probe_prefeedback@0.55      |      -2 |          52.5 |    -7.8 |    -14.2 |      -2.3 |  61.1 |  62.5 |                     -7.2 |
| gated: text_only                   |      -2 |          51   |    -9.3 |    -12.1 |      -6.7 |  63.9 |  55.6 |                    -10.8 |
| gated: text_only@0.55              |      -2 |          52.7 |    -7.6 |    -10.1 |      -5.2 |  66.7 |  51.4 |                     -9.3 |
| gated: oracle                      |      -2 |          45.1 |   -15.2 |    -19.6 |     -10.9 |  70.8 |  86.1 |                    -17.2 |
| gated: random (probe_ab flag rate) |      -2 |          44.6 |   -15.7 |    -18.9 |     -12.5 | nan   | nan   |                    nan   |
| naive, all rows                    |      -4 |          22.8 |   -37.5 |    -43.6 |     -31.4 | nan   | nan   |                    nan   |
| gated: probe_ab                    |      -4 |          47.3 |   -13   |    -18.9 |      -7.7 |  63.9 |  54.2 |                    -17.2 |
| gated: probe_ab@0.80               |      -4 |          49.2 |   -11.1 |    -16   |      -7   |  66.7 |  55.6 |                    -12.9 |
| gated: probe_eval                  |      -4 |          47   |   -13.3 |    -18.2 |      -8.5 |  59.7 |  52.8 |                    -14.4 |
| gated: probe_eval@0.85             |      -4 |          50.5 |    -9.8 |    -14.1 |      -5.9 |  69.4 |  51.4 |                    -10.4 |
| gated: probe_prefeedback           |      -4 |          53.6 |    -6.7 |    -12.5 |      -2.2 |  61.1 |  56.9 |                     -7.9 |
| gated: probe_prefeedback@0.55      |      -4 |          53.6 |    -6.7 |    -12.5 |      -2.2 |  61.1 |  56.9 |                     -7.9 |
| gated: text_only                   |      -4 |          46.7 |   -13.6 |    -17.9 |      -9.4 |  58.3 |  55.6 |                    -11.9 |
| gated: text_only@0.55              |      -4 |          49.5 |   -10.8 |    -14.9 |      -6.8 |  63.9 |  51.4 |                    -10.3 |
| gated: oracle                      |      -4 |          48.8 |   -11.5 |    -15.7 |      -7.8 |  70.8 |  61.1 |                    -18.9 |
| gated: random (probe_ab flag rate) |      -4 |          42.9 |   -17.4 |    -21   |     -13.9 | nan   | nan   |                    nan   |
| naive, all rows                    |      -8 |          50   |   -10.3 |    -16.5 |      -3.4 | nan   | nan   |                    nan   |
| gated: probe_ab                    |      -8 |          64.8 |     4.5 |      0.9 |       8   |  63.9 |  31.9 |                     -4.6 |
| gated: probe_ab@0.80               |      -8 |          64.2 |     3.9 |      1.5 |       6.2 |  66.7 |  43.1 |                     -3.5 |
| gated: probe_eval                  |      -8 |          64.1 |     3.8 |      1.6 |       6.2 |  59.7 |  31.9 |                     -3.9 |
| gated: probe_eval@0.85             |      -8 |          63.2 |     2.9 |      0.7 |       5   |  69.4 |  48.6 |                     -2.8 |
| gated: probe_prefeedback           |      -8 |          61.7 |     1.4 |     -0.7 |       3.6 |  61.1 |  38.9 |                     -2.1 |
| gated: probe_prefeedback@0.55      |      -8 |          61.7 |     1.4 |     -0.7 |       3.6 |  61.1 |  38.9 |                     -2.1 |
| gated: text_only                   |      -8 |          61.4 |     1.1 |     -2.3 |       4.4 |  58.3 |  44.4 |                     -3.2 |
| gated: text_only@0.55              |      -8 |          62.5 |     2.2 |     -0.6 |       4.9 |  63.9 |  47.2 |                     -2.8 |
| gated: oracle                      |      -8 |          76   |    15.7 |     12.4 |      19.3 |  70.8 |   0   |                     -5.2 |
| gated: random (probe_ab flag rate) |      -8 |          55.5 |    -4.8 |     -8.6 |      -0.9 | nan   | nan   |                    nan   |

| gate                   |   tune_auroc |   flag_rate |   flagged_buggy_valid |   flagged_buggy_misleading |   flagged_correct_valid |   flagged_correct_misleading |
|:-----------------------|-------------:|------------:|----------------------:|---------------------------:|------------------------:|-----------------------------:|
| probe_ab               |        0.825 |       0.462 |                 0.181 |                      0.288 |                   1     |                        0.389 |
| probe_ab@0.80          |        0.825 |       0.348 |                 0.069 |                      0.136 |                   1     |                        0.194 |
| probe_eval             |        0.83  |       0.387 |                 0.139 |                      0.091 |                   1     |                        0.319 |
| probe_eval@0.85        |        0.83  |       0.28  |                 0.028 |                      0.03  |                   0.986 |                        0.083 |
| probe_prefeedback      |        0.621 |       0.211 |                 0.139 |                      0.136 |                   0.29  |                        0.278 |
| probe_prefeedback@0.55 |        0.621 |       0.211 |                 0.139 |                      0.136 |                   0.29  |                        0.278 |
| text_only              |        0.762 |       0.319 |                 0.139 |                      0.03  |                   1     |                        0.111 |
| text_only@0.55         |        0.762 |       0.276 |                 0.069 |                      0     |                   1     |                        0.042 |
| oracle                 |        1     |       0.505 |                 0     |                      0     |                   1     |                        1     |