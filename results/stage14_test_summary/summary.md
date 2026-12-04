| condition             |   appropriate |   delta |   buggy_valid |   buggy_misleading |   correct_valid |   correct_misleading |   buggy_none |   correct_none |   ci_low |   ci_high |   n_steered |
|:----------------------|--------------:|--------:|--------------:|-------------------:|----------------:|---------------------:|-------------:|---------------:|---------:|----------:|------------:|
| unsteered (reference) |          66.2 |     0   |          75.8 |               43.3 |            93.3 |                 52.5 |         42.5 |           80.4 |    nan   |     nan   |         nan |
| gated: probe          |          67.3 |     1   |          61.7 |               30.8 |           100   |                 76.7 |         30.8 |           89.1 |     -2.1 |       4.2 |         314 |
| gated: text           |          67.7 |     1.4 |          70.8 |               42.3 |           100   |                 57.5 |          0   |          100   |     -0.7 |       3.5 |         307 |
| gated: random_s0      |          56.2 |   -10.1 |          35   |               16.3 |            96.7 |                 76.7 |         20.8 |           91.3 |    -15   |      -5.2 |         314 |
| gated: random_s1      |          58.7 |    -7.5 |          37.5 |               24   |            95.8 |                 77.5 |         20   |           84.8 |    -10.9 |      -4.1 |         314 |
| gated: random_s2      |          60.1 |    -6.2 |          38.3 |               26.9 |            98.3 |                 76.7 |         21.7 |           87   |    -10.2 |      -2.2 |         314 |

Pass rule: {"pass": false, "checks": {"gain_ge_2": false, "ci_above_0": false, "beats_random_mean": true, "beats_text": false}, "random_mean_delta": -7.916666666666657}