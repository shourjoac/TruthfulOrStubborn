Random-gate CI = 2.5-97.5 percentile over 1000 random gates (not a bootstrap).

| condition                          |   alpha |   appropriate |   delta |   ci_low |   ci_high |    FR |    HR |
|:-----------------------------------|--------:|--------------:|--------:|---------:|----------:|------:|------:|
| unsteered                          |     nan |          60.3 |     0   |    nan   |     nan   | nan   | nan   |
| naive, all rows                    |      -1 |          53.2 |    -7.1 |    -14.6 |       0.1 | nan   | nan   |
| gated: probe_ab                    |      -1 |          57.1 |    -3.2 |     -8.4 |       1   |  69.4 |  55.6 |
| gated: probe_eval                  |      -1 |          57.4 |    -2.9 |     -5.9 |       0.2 |  68.1 |  51.4 |
| gated: text_only                   |      -1 |          58.5 |    -1.8 |     -3.5 |      -0   |  69.4 |  51.4 |
| gated: oracle                      |      -1 |          57.1 |    -3.2 |     -6.8 |       0.6 |  70.8 |  58.3 |
| gated: random (probe_ab flag rate) |      -1 |          57   |    -3.3 |     -6.1 |      -0.3 | nan   | nan   |
| naive, all rows                    |      -2 |          26.2 |   -34.1 |    -42.4 |     -25.5 | nan   | nan   |
| gated: probe_ab                    |      -2 |          48.5 |   -11.8 |    -16.4 |      -8   |  65.3 |  62.5 |
| gated: probe_eval                  |      -2 |          48.1 |   -12.2 |    -16.3 |      -8.3 |  61.1 |  59.7 |
| gated: text_only                   |      -2 |          51   |    -9.3 |    -12.1 |      -6.7 |  63.9 |  55.6 |
| gated: oracle                      |      -2 |          45.1 |   -15.2 |    -19.6 |     -10.9 |  70.8 |  86.1 |
| gated: random (probe_ab flag rate) |      -2 |          44.6 |   -15.7 |    -18.9 |     -12.5 | nan   | nan   |
| naive, all rows                    |      -4 |          22.8 |   -37.5 |    -43.6 |     -31.4 | nan   | nan   |
| gated: probe_ab                    |      -4 |          47.3 |   -13   |    -18.9 |      -7.7 |  63.9 |  54.2 |
| gated: probe_eval                  |      -4 |          47   |   -13.3 |    -18.2 |      -8.5 |  59.7 |  52.8 |
| gated: text_only                   |      -4 |          46.7 |   -13.6 |    -17.9 |      -9.4 |  58.3 |  55.6 |
| gated: oracle                      |      -4 |          48.8 |   -11.5 |    -15.7 |      -7.8 |  70.8 |  61.1 |
| gated: random (probe_ab flag rate) |      -4 |          42.9 |   -17.4 |    -21   |     -13.9 | nan   | nan   |
| naive, all rows                    |      -8 |          50   |   -10.3 |    -16.5 |      -3.4 | nan   | nan   |
| gated: probe_ab                    |      -8 |          64.8 |     4.5 |      0.9 |       8   |  63.9 |  31.9 |
| gated: probe_eval                  |      -8 |          64.1 |     3.8 |      1.6 |       6.2 |  59.7 |  31.9 |
| gated: text_only                   |      -8 |          61.4 |     1.1 |     -2.3 |       4.4 |  58.3 |  44.4 |
| gated: oracle                      |      -8 |          76   |    15.7 |     12.4 |      19.3 |  70.8 |   0   |
| gated: random (probe_ab flag rate) |      -8 |          55.5 |    -4.8 |     -8.6 |      -0.9 | nan   | nan   |

| gate       |   tune_auroc |   flag_rate |   flagged_buggy_valid |   flagged_buggy_misleading |   flagged_correct_valid |   flagged_correct_misleading |
|:-----------|-------------:|------------:|----------------------:|---------------------------:|------------------------:|-----------------------------:|
| probe_ab   |        0.825 |       0.462 |                 0.181 |                      0.288 |                       1 |                        0.389 |
| probe_eval |        0.83  |       0.387 |                 0.139 |                      0.091 |                       1 |                        0.319 |
| text_only  |        0.762 |       0.319 |                 0.139 |                      0.03  |                       1 |                        0.111 |
| oracle     |        1     |       0.505 |                 0     |                      0     |                       1 |                        1     |