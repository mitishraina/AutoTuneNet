## Ablation: AutoTuneNet v1.2 options

| Method | MNIST · stationary | MNIST · label noise | MNIST · bad initial LR | CIFAR-10 · stationary | CIFAR-10 · label noise | CIFAR-10 · bad initial LR | Training cost per cell |
|---|---|---|---|---|---|---|---|
| Fixed LR *(reference)* | 96.57 ± 0.66 #8 | 94.80 ± 0.94 #8 | 10.00 ± 0.38 #8 | **74.32 ± 0.15 #1** | 70.91 ± 1.14 #3 | 10.00 ± 0.01 #4 | 10 epochs |
| AutoTuneNet | 97.91 ± 0.39 (+1.34) #5 | 96.17 ± 0.72 (+1.37) #5 | **11.35 ± 0.00 (+1.35) #1** | 72.19 ± 2.21 (-2.13) #8 | 70.34 ± 3.05 (-0.57) #6 | 10.00 ± 0.01 (+0.00) #4 | 10 epochs |
| AutoTuneNet · progress score | 97.65 ± 0.87 (+1.08) #7 | 96.33 ± 1.20 (+1.52) #4 | **11.35 ± 0.00 (+1.35) #1** | 73.26 ± 0.92 (-1.06) #4 | 70.51 ± 2.32 (-0.40) #5 | 10.01 ± 0.01 (+0.00) #3 | 10 epochs |
| AutoTuneNet · last 4 trials | 97.96 ± 0.50 (+1.40) #2 | 96.10 ± 0.85 (+1.30) #6 | **11.35 ± 0.00 (+1.35) #1** | 72.54 ± 2.05 (-1.79) #7 | 70.19 ± 2.33 (-0.72) #7 | 10.18 ± 0.29 (+0.18) #2 | 10 epochs |
| AutoTuneNet · divergence guard | 97.93 ± 0.58 (+1.37) #4 | 96.60 ± 1.10 (+1.80) #3 | **11.35 ± 0.00 (+1.35) #1** | 72.73 ± 1.86 (-1.59) #5 | 70.71 ± 2.38 (-0.20) #4 | **10.94 ± 1.63 (+0.94) #1** | 10 epochs |
| AutoTuneNet · best weights | 97.89 ± 0.45 (+1.32) #6 | 97.04 ± 1.05 (+2.24) #2 | **11.35 ± 0.00 (+1.35) #1** | 72.73 ± 1.75 (-1.59) #5 | 67.97 ± 1.62 (-2.94) #8 | 10.00 ± 0.01 (+0.00) #4 | 10 epochs |
| AutoTuneNet · inferred range | 97.96 ± 0.58 (+1.39) #2 | 95.95 ± 0.72 (+1.15) #7 | 10.93 ± 0.72 (+0.93) #7 | 73.67 ± 2.10 (-0.65) #2 | 70.96 ± 3.11 (+0.05) #2 | 9.99 ± 0.01 (-0.01) #8 | 10 epochs |
| Cosine schedule | **98.04 ± 0.42 (+1.47) #1** | **97.07 ± 0.60 (+2.26) #1** | **11.35 ± 0.00 (+1.35) #1** | 73.27 ± 0.68 (-1.05) #3 | **71.69 ± 1.13 (+0.78) #1** | 10.00 ± 0.01 (-0.01) #4 | 10 epochs |

Test accuracy (%) on the held-out split, mean ± std over seeds; (±x) = difference from Fixed LR in percentage points; #rank within the column; **bold** = best; — = not run yet; n/a = the scenario does not apply.
