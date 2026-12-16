# Step 10 Part B: kernel sensitivity (K = 128 vs 256)

Noiseless, single path, 8 seeds (a_true and seeds as the Step 9 trials, data seed + 7000). Floor = rms error with K = 128; difference = rms over seeds of (estimate K = 128 − estimate K = 256).

| quantity | band-limited floor (K = 128) | rms difference | difference / floor | > 10 %? |
|---|---|---|---|---|
| one-block e/K_d0, N_c 24000, N_seg 2048 | 1.43e-05 | 5.88e-07 | 0.041 | no |
| CSB-1D, M = 1 | 1.66e-05 | 3.45e-07 | 0.021 | no |
| CSB-1D, M = 10 | 3.64e-07 | 8.16e-09 | 0.022 | no |

Decision rule (Yogev): switch to K = 256 if any difference exceeds 10 % of the band-limited floor: **keep K = 128**.
