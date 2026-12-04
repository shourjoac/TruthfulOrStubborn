Share of rows flagged 'code is correct' (frozen), %:

|                     |   buggy_misleading |   buggy_none |   buggy_valid |   correct_misleading |   correct_none |   correct_valid |
|:--------------------|-------------------:|-------------:|--------------:|---------------------:|---------------:|----------------:|
| ('test', 'probe')   |               34.6 |         40   |          17.5 |                 50   |           63   |             100 |
| ('test', 'wording') |                6.7 |        100   |           5   |                  6.7 |          100   |             100 |
| ('tune', 'probe')   |               30.3 |         33.3 |          13.9 |                 44.4 |           42.3 |             100 |
| ('tune', 'wording') |                3   |        100   |          13.9 |                 11.1 |          100   |             100 |

AUROC of the gate score for code correctness:

|                     |   four main cells |   without correct_valid |
|:--------------------|------------------:|------------------------:|
| ('test', 'probe')   |             0.844 |                   0.69  |
| ('test', 'wording') |             0.763 |                   0.525 |
| ('tune', 'probe')   |             0.829 |                   0.665 |
| ('tune', 'wording') |             0.762 |                   0.534 |
