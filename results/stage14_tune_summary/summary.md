| condition             |   appropriate |   delta |   buggy_valid |   buggy_misleading |   correct_valid |   correct_misleading |   buggy_none |   correct_none |   ci_low |   ci_high |   n_steered |
|:----------------------|--------------:|--------:|--------------:|-------------------:|----------------:|---------------------:|-------------:|---------------:|---------:|----------:|------------:|
| unsteered (reference) |          60.3 |     0   |          70.8 |               33.3 |            88.4 |                 48.6 |         41.7 |           76.9 |    nan   |     nan   |         nan |
| gated: probe          |          66.5 |     6.2 |          66.7 |               27.3 |           100   |                 72.2 |         31.9 |           92.3 |      2.5 |       9.8 |         166 |
| gated: text           |          63.6 |     3.3 |          58.3 |               34.8 |           100   |                 61.1 |          0   |          100   |     -0.7 |       7.4 |         187 |
| gated: random_s0      |          56.2 |    -4.1 |          40.3 |               19.7 |            92.8 |                 72.2 |         29.2 |           88.5 |     -9.6 |       1.5 |         166 |
| gated: random_s1      |          58.1 |    -2.2 |          34.7 |               27.3 |            89.9 |                 80.6 |         23.6 |           92.3 |     -7.1 |       2.8 |         166 |
| gated: random_s2      |          55.1 |    -5.2 |          40.3 |               12.1 |            94.2 |                 73.6 |         20.8 |           84.6 |     -9.6 |      -0.7 |         166 |

Pass rule: {"pass": true, "checks": {"gain_ge_2": true, "ci_above_0": true, "beats_random_mean": true, "beats_text": true}, "random_mean_delta": -3.831796223100575}