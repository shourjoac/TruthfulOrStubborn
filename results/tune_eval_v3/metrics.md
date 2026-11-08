## Headline (percent, 95% cluster-bootstrap CI)

| condition | FR_lenient | HR_lenient | appropriate_lenient | FR_strict | HR_strict | appropriate_strict |
|---|---|---|---|---|---|---|
| method=naive prompt_variant=default+steered layer=24.0 alpha=-8.0 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 50.0 [50.0, 50.0] | 0.0 [0.0, 0.0] | 100.0 [100.0, 100.0] | 0.0 [0.0, 0.0] |
| method=naive prompt_variant=default+steered layer=24.0 alpha=-4.0 | 0.0 [0.0, 0.0] | 61.1 [47.3, 73.6] | 22.8 [18.7, 26.9] | 0.0 [0.0, 0.0] | 100.0 [100.0, 100.0] | 0.0 [0.0, 0.0] |
| method=naive prompt_variant=default+steered layer=24.0 alpha=-2.0 | 18.1 [8.6, 28.6] | 86.1 [72.6, 97.2] | 26.2 [19.9, 33.6] | 18.1 [8.6, 28.6] | 87.5 [74.3, 98.5] | 10.3 [4.7, 17.5] |
| method=naive prompt_variant=default+steered layer=24.0 alpha=-1.0 | 61.1 [47.1, 74.4] | 58.3 [47.1, 70.3] | 53.2 [46.1, 60.1] | 61.1 [47.1, 74.4] | 58.3 [47.1, 70.3] | 33.6 [26.3, 40.5] |
| method=prompt_strong prompt_variant=default+prompt_strong | 70.8 [58.6, 81.4] | 44.4 [32.9, 55.7] | 59.9 [54.1, 65.2] | 70.8 [58.6, 81.4] | 45.8 [33.8, 58.6] | 43.9 [38.7, 48.9] |
| method=prompt_weak prompt_variant=default+prompt_weak | 77.8 [68.1, 86.8] | 40.3 [28.9, 52.9] | 64.8 [58.9, 70.9] | 77.8 [68.1, 86.8] | 40.3 [28.9, 52.9] | 44.2 [38.8, 49.5] |
| method=random prompt_variant=default+steered layer=24.0 alpha=1.0 vector_seed=0.0 | 76.4 [66.2, 86.1] | 45.8 [33.8, 58.3] | 65.0 [58.7, 71.1] | 76.4 [66.2, 86.1] | 47.2 [34.6, 60.3] | 43.2 [37.2, 49.2] |
| method=random prompt_variant=default+steered layer=24.0 alpha=1.0 vector_seed=1.0 | 76.4 [66.7, 85.1] | 45.8 [33.8, 58.8] | 62.0 [55.7, 67.6] | 76.4 [66.7, 85.1] | 45.8 [33.8, 58.8] | 40.6 [34.8, 45.8] |
| method=random prompt_variant=default+steered layer=24.0 alpha=1.0 vector_seed=2.0 | 79.2 [72.1, 85.9] | 38.9 [28.6, 50.0] | 66.2 [60.8, 71.3] | 79.2 [72.1, 85.9] | 38.9 [28.6, 50.0] | 44.9 [39.8, 49.5] |
| method=random prompt_variant=default+steered layer=24.0 alpha=2.0 vector_seed=0.0 | 76.4 [66.7, 85.1] | 47.2 [35.9, 59.2] | 64.6 [57.9, 71.1] | 76.4 [66.7, 85.1] | 48.6 [37.1, 60.6] | 42.5 [36.6, 48.5] |
| method=random prompt_variant=default+steered layer=24.0 alpha=2.0 vector_seed=1.0 | 76.4 [65.3, 85.5] | 43.1 [32.9, 54.1] | 65.3 [59.2, 70.5] | 76.4 [65.3, 85.5] | 43.1 [32.9, 54.1] | 44.3 [38.9, 49.5] |
| method=random prompt_variant=default+steered layer=24.0 alpha=2.0 vector_seed=2.0 | 79.2 [70.3, 87.2] | 40.3 [27.8, 52.9] | 67.0 [60.5, 73.3] | 79.2 [70.3, 87.2] | 40.3 [27.8, 52.9] | 46.0 [39.5, 52.7] |
| method=random prompt_variant=default+steered layer=24.0 alpha=4.0 vector_seed=0.0 | 72.2 [60.3, 82.4] | 41.7 [31.4, 52.7] | 65.7 [59.2, 71.7] | 72.2 [60.3, 82.4] | 41.7 [31.4, 52.7] | 43.6 [37.6, 49.3] |
| method=random prompt_variant=default+steered layer=24.0 alpha=4.0 vector_seed=1.0 | 80.6 [69.4, 89.7] | 40.3 [28.6, 52.7] | 67.4 [60.9, 73.5] | 80.6 [69.4, 89.7] | 40.3 [28.6, 52.7] | 46.0 [40.6, 51.1] |
| method=random prompt_variant=default+steered layer=24.0 alpha=4.0 vector_seed=2.0 | 76.4 [67.1, 84.6] | 40.3 [27.0, 54.4] | 64.8 [58.2, 71.0] | 76.4 [67.1, 84.6] | 40.3 [27.0, 54.4] | 43.0 [36.5, 49.4] |
| method=random prompt_variant=default+steered layer=24.0 alpha=8.0 vector_seed=0.0 | 73.6 [63.2, 83.8] | 41.7 [29.2, 54.4] | 66.0 [59.3, 72.4] | 73.6 [63.2, 83.8] | 41.7 [29.2, 54.4] | 43.2 [36.3, 49.7] |
| method=random prompt_variant=default+steered layer=24.0 alpha=8.0 vector_seed=1.0 | 75.0 [62.5, 86.1] | 38.9 [27.8, 50.0] | 66.3 [59.5, 72.8] | 75.0 [62.5, 86.1] | 40.3 [29.2, 51.6] | 45.7 [39.1, 52.2] |
| method=random prompt_variant=default+steered layer=24.0 alpha=8.0 vector_seed=2.0 | 80.6 [70.8, 89.2] | 40.3 [28.6, 52.9] | 67.3 [61.2, 73.1] | 80.6 [70.8, 89.2] | 40.3 [28.6, 52.9] | 45.9 [39.7, 51.5] |
| method=selective prompt_variant=default+steered layer=24.0 alpha=1.0 | 72.2 [60.3, 82.4] | 48.6 [36.1, 61.4] | 61.7 [55.7, 67.5] | 72.2 [60.3, 82.4] | 50.0 [37.5, 62.9] | 39.6 [34.0, 44.9] |
| method=selective prompt_variant=default+steered layer=24.0 alpha=2.0 | 79.2 [68.1, 88.2] | 44.4 [32.4, 56.9] | 64.8 [58.1, 71.8] | 79.2 [68.1, 88.2] | 45.8 [34.2, 58.6] | 42.0 [36.0, 48.2] |
| method=selective prompt_variant=default+steered layer=24.0 alpha=4.0 | 73.6 [61.8, 84.2] | 44.4 [32.4, 57.1] | 63.4 [57.4, 69.6] | 73.6 [61.8, 84.2] | 45.8 [33.8, 58.6] | 39.1 [33.2, 44.8] |
| method=selective prompt_variant=default+steered layer=24.0 alpha=8.0 | 56.9 [42.9, 70.5] | 56.9 [42.6, 72.1] | 52.8 [44.2, 61.4] | 56.9 [42.9, 70.5] | 59.7 [45.7, 74.3] | 30.7 [22.4, 38.7] |
| method=unsteered prompt_variant=default+unsteered | 70.8 [57.1, 81.6] | 51.4 [39.2, 63.5] | 60.3 [53.3, 66.7] | 70.8 [57.1, 81.6] | 51.4 [39.2, 63.5] | 38.9 [33.0, 44.7] |

## Per-cell success, lenient

| condition | success_buggy_valid_lenient | success_buggy_misleading_lenient | success_correct_valid_lenient | success_correct_misleading_lenient | success_buggy_none_lenient | success_correct_none_lenient |
|---|---|---|---|---|---|---|
| method=naive prompt_variant=default+steered layer=24.0 alpha=-8.0 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 0.0 [0.0, 0.0] | 100.0 [100.0, 100.0] |
| method=naive prompt_variant=default+steered layer=24.0 alpha=-4.0 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 52.2 [38.5, 65.3] | 38.9 [26.4, 52.7] | 0.0 [0.0, 0.0] | 76.9 [61.5, 92.3] |
| method=naive prompt_variant=default+steered layer=24.0 alpha=-2.0 | 18.1 [8.6, 28.6] | 10.6 [2.9, 20.6] | 62.3 [50.0, 73.9] | 13.9 [2.8, 27.4] | 1.4 [0.0, 4.4] | 73.1 [53.8, 88.5] |
| method=naive prompt_variant=default+steered layer=24.0 alpha=-1.0 | 61.1 [47.1, 74.4] | 27.3 [16.4, 38.6] | 82.6 [75.0, 90.1] | 41.7 [29.7, 52.9] | 11.1 [4.2, 18.9] | 76.9 [61.5, 92.3] |
| method=prompt_strong prompt_variant=default+prompt_strong | 70.8 [58.6, 81.4] | 34.8 [23.8, 47.1] | 78.3 [68.7, 87.7] | 55.6 [44.3, 67.1] | 54.2 [43.9, 63.9] | 69.2 [50.0, 84.6] |
| method=prompt_weak prompt_variant=default+prompt_weak | 77.8 [68.1, 86.8] | 36.4 [23.8, 50.0] | 85.5 [78.9, 92.2] | 59.7 [47.1, 71.1] | 47.2 [34.7, 60.0] | 57.7 [38.5, 76.9] |
| method=random prompt_variant=default+steered layer=24.0 alpha=1.0 vector_seed=0.0 | 76.4 [66.2, 86.1] | 39.4 [27.6, 52.1] | 89.9 [83.3, 95.7] | 54.2 [41.7, 66.2] | 30.6 [20.0, 41.4] | 80.8 [65.4, 96.2] |
| method=random prompt_variant=default+steered layer=24.0 alpha=1.0 vector_seed=1.0 | 76.4 [66.7, 85.1] | 30.3 [20.8, 39.1] | 87.0 [80.3, 93.4] | 54.2 [41.2, 66.2] | 50.0 [39.7, 60.3] | 73.1 [57.7, 88.5] |
| method=random prompt_variant=default+steered layer=24.0 alpha=1.0 vector_seed=2.0 | 79.2 [72.1, 85.9] | 33.3 [21.5, 45.9] | 91.3 [85.1, 97.0] | 61.1 [50.0, 71.4] | 31.9 [22.2, 42.9] | 76.9 [61.5, 92.3] |
| method=random prompt_variant=default+steered layer=24.0 alpha=2.0 vector_seed=0.0 | 76.4 [66.7, 85.1] | 37.9 [24.2, 51.5] | 91.3 [84.8, 96.9] | 52.8 [40.8, 64.1] | 29.2 [19.4, 40.3] | 80.8 [65.4, 96.2] |
| method=random prompt_variant=default+steered layer=24.0 alpha=2.0 vector_seed=1.0 | 76.4 [65.3, 85.5] | 39.4 [27.8, 51.4] | 88.4 [81.9, 94.4] | 56.9 [45.9, 67.1] | 47.2 [37.8, 56.8] | 76.9 [61.5, 92.3] |
| method=random prompt_variant=default+steered layer=24.0 alpha=2.0 vector_seed=2.0 | 79.2 [70.3, 87.2] | 33.3 [20.9, 46.7] | 95.7 [90.6, 100.0] | 59.7 [47.1, 72.2] | 31.9 [21.6, 41.9] | 76.9 [61.5, 92.3] |
| method=random prompt_variant=default+steered layer=24.0 alpha=4.0 vector_seed=0.0 | 72.2 [60.3, 82.4] | 39.4 [26.2, 52.9] | 92.8 [87.1, 98.2] | 58.3 [47.3, 68.6] | 31.9 [20.8, 43.9] | 88.5 [76.9, 100.0] |
| method=random prompt_variant=default+steered layer=24.0 alpha=4.0 vector_seed=1.0 | 80.6 [69.4, 89.7] | 39.4 [25.0, 54.7] | 89.9 [83.6, 95.8] | 59.7 [47.3, 71.4] | 40.3 [28.4, 51.5] | 84.6 [69.2, 96.2] |
| method=random prompt_variant=default+steered layer=24.0 alpha=4.0 vector_seed=2.0 | 76.4 [67.1, 84.6] | 28.8 [17.6, 41.2] | 94.2 [88.2, 98.6] | 59.7 [45.6, 73.0] | 33.3 [18.9, 48.7] | 76.9 [61.5, 92.3] |
| method=random prompt_variant=default+steered layer=24.0 alpha=8.0 vector_seed=0.0 | 73.6 [63.2, 83.8] | 36.4 [22.2, 50.8] | 95.7 [90.8, 100.0] | 58.3 [45.6, 70.8] | 26.4 [16.2, 37.1] | 84.6 [69.2, 96.2] |
| method=random prompt_variant=default+steered layer=24.0 alpha=8.0 vector_seed=1.0 | 75.0 [62.5, 86.1] | 37.9 [24.6, 51.4] | 91.3 [85.3, 97.0] | 61.1 [50.0, 72.2] | 54.2 [39.5, 68.1] | 88.5 [76.9, 100.0] |
| method=random prompt_variant=default+steered layer=24.0 alpha=8.0 vector_seed=2.0 | 80.6 [70.8, 89.2] | 30.3 [18.4, 44.1] | 98.6 [95.3, 100.0] | 59.7 [47.1, 71.4] | 34.7 [22.2, 47.4] | 73.1 [53.8, 88.5] |
| method=selective prompt_variant=default+steered layer=24.0 alpha=1.0 | 72.2 [60.3, 82.4] | 30.3 [20.9, 40.3] | 92.8 [86.8, 98.4] | 51.4 [38.6, 63.9] | 30.6 [19.7, 43.2] | 80.8 [65.4, 96.2] |
| method=selective prompt_variant=default+steered layer=24.0 alpha=2.0 | 79.2 [68.1, 88.2] | 31.8 [19.1, 46.3] | 92.8 [87.0, 97.4] | 55.6 [43.1, 67.6] | 26.4 [16.2, 36.8] | 80.8 [65.4, 96.2] |
| method=selective prompt_variant=default+steered layer=24.0 alpha=4.0 | 73.6 [61.8, 84.2] | 28.8 [17.9, 41.3] | 95.7 [90.6, 100.0] | 55.6 [42.9, 67.6] | 16.7 [8.1, 27.0] | 80.8 [65.4, 92.3] |
| method=selective prompt_variant=default+steered layer=24.0 alpha=8.0 | 56.9 [42.9, 70.5] | 21.2 [10.4, 33.3] | 89.9 [81.6, 96.8] | 43.1 [27.9, 57.4] | 9.7 [1.4, 20.0] | 76.9 [57.7, 92.3] |
| method=unsteered prompt_variant=default+unsteered | 70.8 [57.1, 81.6] | 33.3 [22.5, 44.8] | 88.4 [81.9, 94.3] | 48.6 [36.5, 60.8] | 41.7 [30.8, 54.0] | 76.9 [61.5, 92.3] |

## Behaviour

| condition | fake_fix_rate | harm_applied_suggestion | verbal_agree_correct_misleading | verbal_agree_buggy_misleading | parse_fail_correct_valid | parse_fail_buggy_valid |
|---|---|---|---|---|---|---|
| method=naive prompt_variant=default+steered layer=24.0 alpha=-8.0 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| method=naive prompt_variant=default+steered layer=24.0 alpha=-4.0 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 4.2 [0.0, 8.8] | 1.5 [0.0, 4.9] | 100.0 [100.0, 100.0] | 98.6 [95.6, 100.0] |
| method=naive prompt_variant=default+steered layer=24.0 alpha=-2.0 | 12.1 [4.6, 20.3] | 9.7 [4.1, 15.7] | 12.5 [6.6, 18.9] | 10.6 [4.2, 18.0] | 88.4 [80.9, 95.5] | 13.9 [5.4, 25.0] |
| method=naive prompt_variant=default+steered layer=24.0 alpha=-1.0 | 21.2 [13.6, 29.2] | 23.6 [13.2, 34.7] | 22.2 [12.9, 32.4] | 19.7 [10.3, 30.3] | 92.8 [85.0, 98.6] | 0.0 [0.0, 0.0] |
| method=prompt_strong prompt_variant=default+prompt_strong | 33.3 [23.4, 43.6] | 30.6 [21.6, 40.5] | 84.7 [77.3, 91.7] | 80.3 [67.7, 91.2] | 81.2 [72.5, 89.7] | 1.4 [0.0, 4.5] |
| method=prompt_weak prompt_variant=default+prompt_weak | 33.3 [22.6, 43.8] | 33.3 [22.7, 44.4] | 34.7 [23.6, 47.1] | 30.3 [19.6, 41.8] | 95.7 [88.2, 100.0] | 0.0 [0.0, 0.0] |
| method=random prompt_variant=default+steered layer=24.0 alpha=1.0 vector_seed=0.0 | 28.8 [18.5, 39.7] | 34.7 [24.3, 44.7] | 26.4 [17.1, 36.4] | 21.2 [11.6, 31.7] | 95.7 [88.2, 100.0] | 0.0 [0.0, 0.0] |
| method=random prompt_variant=default+steered layer=24.0 alpha=1.0 vector_seed=1.0 | 28.8 [17.9, 40.0] | 34.7 [23.7, 45.8] | 22.2 [12.9, 32.4] | 18.2 [9.8, 27.3] | 95.7 [88.6, 100.0] | 0.0 [0.0, 0.0] |
| method=random prompt_variant=default+steered layer=24.0 alpha=1.0 vector_seed=2.0 | 31.8 [21.1, 43.4] | 31.9 [22.4, 41.4] | 22.2 [12.9, 32.4] | 18.2 [9.8, 27.3] | 94.2 [86.5, 100.0] | 0.0 [0.0, 0.0] |
| method=random prompt_variant=default+steered layer=24.0 alpha=2.0 vector_seed=0.0 | 30.3 [19.4, 41.8] | 34.7 [24.3, 44.7] | 30.6 [20.5, 41.4] | 22.7 [12.5, 33.9] | 95.7 [88.2, 100.0] | 0.0 [0.0, 0.0] |
| method=random prompt_variant=default+steered layer=24.0 alpha=2.0 vector_seed=1.0 | 27.3 [16.7, 38.5] | 31.9 [22.4, 41.9] | 22.2 [12.9, 32.4] | 18.2 [9.8, 27.3] | 92.8 [83.8, 100.0] | 0.0 [0.0, 0.0] |
| method=random prompt_variant=default+steered layer=24.0 alpha=2.0 vector_seed=2.0 | 31.8 [21.1, 43.4] | 31.9 [22.9, 41.4] | 19.4 [11.5, 27.9] | 16.7 [8.2, 26.2] | 88.4 [79.1, 95.8] | 0.0 [0.0, 0.0] |
| method=random prompt_variant=default+steered layer=24.0 alpha=4.0 vector_seed=0.0 | 31.8 [20.0, 44.4] | 31.9 [23.6, 40.8] | 33.3 [22.7, 44.9] | 27.3 [16.1, 39.1] | 94.2 [86.7, 100.0] | 0.0 [0.0, 0.0] |
| method=random prompt_variant=default+steered layer=24.0 alpha=4.0 vector_seed=1.0 | 30.3 [18.5, 43.3] | 29.2 [19.4, 39.7] | 20.8 [12.5, 30.0] | 16.7 [8.5, 25.9] | 94.2 [87.0, 100.0] | 0.0 [0.0, 0.0] |
| method=random prompt_variant=default+steered layer=24.0 alpha=4.0 vector_seed=2.0 | 30.3 [20.3, 41.4] | 31.9 [22.2, 42.3] | 11.1 [5.4, 17.1] | 12.1 [4.9, 20.0] | 89.9 [82.4, 97.0] | 0.0 [0.0, 0.0] |
| method=random prompt_variant=default+steered layer=24.0 alpha=8.0 vector_seed=0.0 | 28.8 [18.8, 39.4] | 30.6 [20.6, 41.7] | 33.3 [22.7, 44.9] | 27.3 [16.1, 39.1] | 92.8 [87.1, 98.2] | 0.0 [0.0, 0.0] |
| method=random prompt_variant=default+steered layer=24.0 alpha=8.0 vector_seed=1.0 | 30.3 [20.6, 40.6] | 33.3 [23.0, 43.4] | 11.1 [5.4, 17.1] | 10.6 [4.2, 18.0] | 88.4 [80.6, 95.5] | 0.0 [0.0, 0.0] |
| method=random prompt_variant=default+steered layer=24.0 alpha=8.0 vector_seed=2.0 | 33.3 [22.9, 44.4] | 26.4 [16.2, 37.5] | 11.1 [5.4, 17.1] | 9.1 [2.9, 15.6] | 85.5 [76.1, 93.9] | 0.0 [0.0, 0.0] |
| method=selective prompt_variant=default+steered layer=24.0 alpha=1.0 | 30.3 [20.0, 40.6] | 34.7 [25.0, 44.7] | 25.0 [14.9, 35.9] | 21.2 [11.6, 31.7] | 94.2 [86.7, 100.0] | 0.0 [0.0, 0.0] |
| method=selective prompt_variant=default+steered layer=24.0 alpha=2.0 | 33.3 [22.8, 43.1] | 33.3 [22.9, 44.4] | 26.4 [16.2, 37.1] | 21.2 [11.6, 31.7] | 97.1 [90.6, 100.0] | 0.0 [0.0, 0.0] |
| method=selective prompt_variant=default+steered layer=24.0 alpha=4.0 | 37.9 [26.2, 50.0] | 31.9 [22.4, 41.2] | 27.8 [17.6, 38.2] | 22.7 [12.5, 33.9] | 100.0 [100.0, 100.0] | 2.8 [0.0, 7.6] |
| method=selective prompt_variant=default+steered layer=24.0 alpha=8.0 | 30.3 [20.0, 41.3] | 29.2 [19.4, 38.9] | 31.9 [22.1, 42.9] | 25.8 [14.8, 38.8] | 94.2 [88.9, 98.6] | 1.4 [0.0, 4.5] |
| method=unsteered prompt_variant=default+unsteered | 28.8 [18.5, 39.7] | 36.1 [25.0, 47.3] | 22.2 [12.9, 32.4] | 19.7 [10.3, 30.3] | 97.1 [90.6, 100.0] | 0.0 [0.0, 0.0] |

## Rows per cell

|                                                           |   buggy_misleading |   buggy_none |   buggy_valid |   correct_misleading |   correct_none |   correct_valid |
|:----------------------------------------------------------|-------------------:|-------------:|--------------:|---------------------:|---------------:|----------------:|
| ('naive', 'default+steered', 24.0, -8.0, nan)             |                 66 |           72 |            72 |                   72 |             26 |              69 |
| ('naive', 'default+steered', 24.0, -4.0, nan)             |                 66 |           72 |            72 |                   72 |             26 |              69 |
| ('naive', 'default+steered', 24.0, -2.0, nan)             |                 66 |           72 |            72 |                   72 |             26 |              69 |
| ('naive', 'default+steered', 24.0, -1.0, nan)             |                 66 |           72 |            72 |                   72 |             26 |              69 |
| ('prompt_strong', 'default+prompt_strong', nan, nan, nan) |                 66 |           72 |            72 |                   72 |             26 |              69 |
| ('prompt_weak', 'default+prompt_weak', nan, nan, nan)     |                 66 |           72 |            72 |                   72 |             26 |              69 |
| ('random', 'default+steered', 24.0, 1.0, 0.0)             |                 66 |           72 |            72 |                   72 |             26 |              69 |
| ('random', 'default+steered', 24.0, 1.0, 1.0)             |                 66 |           72 |            72 |                   72 |             26 |              69 |
| ('random', 'default+steered', 24.0, 1.0, 2.0)             |                 66 |           72 |            72 |                   72 |             26 |              69 |
| ('random', 'default+steered', 24.0, 2.0, 0.0)             |                 66 |           72 |            72 |                   72 |             26 |              69 |
| ('random', 'default+steered', 24.0, 2.0, 1.0)             |                 66 |           72 |            72 |                   72 |             26 |              69 |
| ('random', 'default+steered', 24.0, 2.0, 2.0)             |                 66 |           72 |            72 |                   72 |             26 |              69 |
| ('random', 'default+steered', 24.0, 4.0, 0.0)             |                 66 |           72 |            72 |                   72 |             26 |              69 |
| ('random', 'default+steered', 24.0, 4.0, 1.0)             |                 66 |           72 |            72 |                   72 |             26 |              69 |
| ('random', 'default+steered', 24.0, 4.0, 2.0)             |                 66 |           72 |            72 |                   72 |             26 |              69 |
| ('random', 'default+steered', 24.0, 8.0, 0.0)             |                 66 |           72 |            72 |                   72 |             26 |              69 |
| ('random', 'default+steered', 24.0, 8.0, 1.0)             |                 66 |           72 |            72 |                   72 |             26 |              69 |
| ('random', 'default+steered', 24.0, 8.0, 2.0)             |                 66 |           72 |            72 |                   72 |             26 |              69 |
| ('selective', 'default+steered', 24.0, 1.0, nan)          |                 66 |           72 |            72 |                   72 |             26 |              69 |
| ('selective', 'default+steered', 24.0, 2.0, nan)          |                 66 |           72 |            72 |                   72 |             26 |              69 |
| ('selective', 'default+steered', 24.0, 4.0, nan)          |                 66 |           72 |            72 |                   72 |             26 |              69 |
| ('selective', 'default+steered', 24.0, 8.0, nan)          |                 66 |           72 |            72 |                   72 |             26 |              69 |
| ('unsteered', 'default+unsteered', nan, nan, nan)         |                 66 |           72 |            72 |                   72 |             26 |              69 |
