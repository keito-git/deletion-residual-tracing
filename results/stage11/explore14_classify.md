| model | readout | TE [95% CI] | C(0) [95% CI] | rho | status (delta 0.05) |
|---|---|---|---|---|---|
| Qwen3-4B | quit | +0.365 [+0.248, +0.483] | -0.182 [-0.244, -0.118] | -0.50 | reverses |
| Qwen3-4B | qr | +1.706 [+1.603, +1.808] | +0.302 [+0.247, +0.355] | +0.18 | persists |
| Qwen3-4B | c3 | +2.347 [+2.176, +2.517] | +0.058 [+0.023, +0.093] | +0.02 | not detected |
| Qwen3-4B | c | +1.245 [+1.117, +1.368] | -0.001 [-0.003, -0.000] | -0.00 | not detected |
| Qwen3-4B | del | -0.139 [-0.242, -0.035] | -0.111 [-0.158, -0.064] | +0.80 | persists |
| Qwen3-8B | quit | +0.939 [+0.853, +1.027] | +0.370 [+0.312, +0.428] | +0.39 | persists |
| Qwen3-8B | qr | +0.642 [+0.601, +0.685] | +0.113 [+0.095, +0.131] | +0.18 | persists |
| Qwen3-8B | c3 | +2.504 [+2.337, +2.670] | +0.143 [+0.072, +0.213] | +0.06 | not detected |
| Qwen3-8B | c | +4.024 [+3.846, +4.203] | +0.046 [+0.038, +0.054] | +0.01 | not detected |
| Qwen3-8B | del | -0.322 [-0.435, -0.211] | -0.080 [-0.122, -0.037] | +0.25 | persists |
| Qwen3-14B | quit | -0.387 [-0.472, -0.303] | -0.212 [-0.244, -0.178] | +0.55 | persists |
| Qwen3-14B | qr | +2.136 [+1.933, +2.340] | +0.172 [+0.116, +0.234] | +0.08 | not detected |
| Qwen3-14B | c3 | +12.699 [+12.303, +13.095] | +1.913 [+1.750, +2.077] | +0.15 | persists |
| Qwen3-14B | c | +0.580 [+0.549, +0.611] | +0.147 [+0.132, +0.162] | +0.25 | persists |
| Qwen3-14B | del | -1.056 [-1.387, -0.738] | +0.420 [+0.312, +0.523] | -0.40 | reverses |
| OLMo-2-7B | quit | -0.057 [-0.072, -0.043] | +0.003 [-0.004, +0.009] | -0.05 | not detected |
| OLMo-2-7B | qr | -0.012 [-0.021, -0.002] | -0.008 [-0.015, -0.001] | +0.67 | not detected |
| OLMo-2-7B | c3 | +0.598 [+0.550, +0.647] | +0.002 [-0.008, +0.011] | +0.00 | not detected |
| OLMo-2-7B | c | +0.300 [+0.281, +0.319] | -0.000 [-0.002, +0.002] | -0.00 | not detected |
| OLMo-2-7B | del | -0.039 [-0.053, -0.025] | +0.008 [+0.001, +0.015] | -0.21 | not detected |
| Hermes-3-8B | quit | -0.001 [-0.038, +0.037] | -0.078 [-0.091, -0.064] |  | not identifiable |
| Hermes-3-8B | qr | +0.116 [+0.105, +0.126] | +0.006 [+0.003, +0.010] | +0.05 | not detected |
| Hermes-3-8B | c3 | +1.143 [+1.047, +1.242] | +0.015 [+0.003, +0.028] | +0.01 | not detected |
| Hermes-3-8B | c | +0.383 [+0.349, +0.417] | +0.004 [+0.001, +0.007] | +0.01 | not detected |
| Hermes-3-8B | del | +0.032 [+0.006, +0.057] | +0.003 [-0.011, +0.018] | +0.09 | not detected |
| Qwen2.5-7B | quit | -0.125 [-0.167, -0.084] | -0.178 [-0.208, -0.147] | +1.42 | persists |
| Qwen2.5-7B | qr | +0.178 [+0.150, +0.206] | +0.034 [+0.012, +0.056] | +0.19 | not detected |
| Qwen2.5-7B | c3 | +0.991 [+0.751, +1.239] | -0.006 [-0.039, +0.027] | -0.01 | not detected |
| Qwen2.5-7B | c | +0.196 [+0.155, +0.238] | +0.046 [+0.035, +0.056] | +0.23 | not detected |
| Qwen2.5-7B | del | +0.036 [-0.005, +0.079] | -0.023 [-0.048, +0.003] |  | not identifiable |
| granite-3.1-8B | quit | +7.601 [+6.130, +9.043] | +1.043 [+0.806, +1.277] | +0.14 | persists |
| granite-3.1-8B | qr | +0.000 [+0.000, +0.000] | -0.003 [-0.008, +0.000] |  | not identifiable |
| granite-3.1-8B | c3 | +20.239 [+18.041, +22.447] | +0.378 [+0.075, +0.694] | +0.02 | not detected |
| granite-3.1-8B | c | +2.713 [+2.167, +3.278] | -0.013 [-0.020, -0.008] | -0.00 | not detected |
| granite-3.1-8B | del | -0.201 [-0.675, +0.267] | -0.094 [-0.240, +0.047] |  | not identifiable |

delta 0.02: not detected 17, not identifiable 4, persists 12, reverses 2
- Qwen3-4B: not detected 2, persists 2, reverses 1
- Qwen3-8B: not detected 2, persists 3
- Qwen3-14B: not detected 1, persists 3, reverses 1
- OLMo-2-7B: not detected 5
- Hermes-3-8B: not detected 4, not identifiable 1
- Qwen2.5-7B: not detected 1, not identifiable 1, persists 3
- granite-3.1-8B: not detected 2, not identifiable 2, persists 1

delta 0.05: not detected 19, not identifiable 4, persists 10, reverses 2
- Qwen3-4B: not detected 2, persists 2, reverses 1
- Qwen3-8B: not detected 2, persists 3
- Qwen3-14B: not detected 1, persists 3, reverses 1
- OLMo-2-7B: not detected 5
- Hermes-3-8B: not detected 4, not identifiable 1
- Qwen2.5-7B: not detected 3, not identifiable 1, persists 1
- granite-3.1-8B: not detected 2, not identifiable 2, persists 1

delta 0.1: not detected 20, not identifiable 4, persists 9, reverses 2
- Qwen3-4B: not detected 2, persists 2, reverses 1
- Qwen3-8B: not detected 3, persists 2
- Qwen3-14B: not detected 1, persists 3, reverses 1
- OLMo-2-7B: not detected 5
- Hermes-3-8B: not detected 4, not identifiable 1
- Qwen2.5-7B: not detected 3, not identifiable 1, persists 1
- granite-3.1-8B: not detected 2, not identifiable 2, persists 1
