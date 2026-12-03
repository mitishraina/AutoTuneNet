## Support matrix

| Method | MNIST · LR 3× too high | MNIST · LR 10× too high | CIFAR-10 · LR 3× too high | CIFAR-10 · LR 10× too high | Training cost per cell |
|---|---|---|---|---|---|
| Fixed LR *(reference)* | 37.97 ± 49.17 #6 | 10.00 ± 0.38 #6 | 68.77 ± 2.40 #2 | 37.23 ± 13.07 #2 | 10 epochs |
| AutoTuneNet | 39.86 ± 50.30 (+1.89) #3 | **11.35 ± 0.00 (+1.35) #1** | 62.39 ± 3.67 (-6.38) #5 | 28.08 ± 5.28 (-9.15) #5 | 10 epochs |
| AutoTuneNet · divergence guard | 39.81 ± 50.22 (+1.84) #4 | **11.35 ± 0.00 (+1.35) #1** | 62.93 ± 3.04 (-5.84) #4 | 26.97 ± 5.59 (-10.26) #6 | 10 epochs |
| AutoTuneNet · no warmup | **40.28 ± 50.11 (+2.31) #1** | **11.35 ± 0.00 (+1.35) #1** | 57.60 ± 3.22 (-11.17) #6 | 29.70 ± 8.93 (-7.53) #4 | 10 epochs |
| Cosine schedule | 40.24 ± 50.04 (+2.27) #2 | **11.35 ± 0.00 (+1.35) #1** | 66.99 ± 2.18 (-1.78) #3 | 35.53 ± 15.97 (-1.71) #3 | 10 epochs |
| ReduceLROnPlateau | 39.47 ± 50.24 (+1.50) #5 | 10.76 ± 1.02 (+0.76) #5 | **69.35 ± 1.41 (+0.58) #1** | **41.66 ± 9.19 (+4.43) #1** | 10 epochs |

Test accuracy (%) on the held-out split, mean ± std over seeds; (±x) = difference from Fixed LR in percentage points; #rank within the column; **bold** = best; — = not run yet; n/a = the scenario does not apply.
