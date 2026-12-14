# E4 summary (n = 98 questions, hybrid, overlap 80, embeddings BAAI/bge-m3)

Differences are paired over the same questions, versus the baseline `size-500`; 95% bootstrap interval in brackets. An interval that includes 0 means the difference is not clearly different from noise.

| Config | chunks | hit@1 | hit@3 | MRR | Δ hit@1 vs baseline | Δ MRR vs baseline |
|---|---|---|---|---|---|---|
| size-300 | 387 | 0.857 [0.786, 0.918] | 0.959 [0.918, 0.990] | 0.907 [0.857, 0.951] | -0.020 [-0.082, +0.041] | -0.011 [-0.046, +0.025] |
| size-500 | 211 | 0.878 [0.806, 0.939] | 0.959 [0.918, 0.990] | 0.917 [0.867, 0.958] | baseline | baseline |
| size-800 | 135 | 0.847 [0.775, 0.908] | 0.949 [0.908, 0.990] | 0.903 [0.853, 0.945] | -0.031 [-0.082, +0.020] | -0.014 [-0.045, +0.013] |
| rerank-500 | 211 | 0.847 [0.775, 0.908] | 0.969 [0.929, 1.000] | 0.906 [0.858, 0.946] | -0.031 [-0.092, +0.031] | -0.011 [-0.056, +0.034] |

hit@1 by question type (no intervals; small groups):

| Config | natural | short | title |
|---|---|---|---|
| size-300 | 0.950 (n=40) | 0.750 (n=48) | 1.000 (n=10) |
| size-500 | 0.975 (n=40) | 0.771 (n=48) | 1.000 (n=10) |
| size-800 | 0.900 (n=40) | 0.771 (n=48) | 1.000 (n=10) |
| rerank-500 | 0.900 (n=40) | 0.771 (n=48) | 1.000 (n=10) |
