| model | readout | TE [95% CI] | C(0) [95% CI] | status |
|---|---|---|---|---|
| Qwen3-4B | quit | +0.365 [+0.248, +0.483] | -0.182 [-0.244, -0.118] | reverses |
| Qwen3-4B | qr | +1.706 [+1.603, +1.808] | +0.302 [+0.247, +0.355] | persists |
| Qwen3-4B | c3 | +2.347 [+2.176, +2.517] | +0.058 [+0.023, +0.093] | persists |
| Qwen3-4B | c | +1.245 [+1.117, +1.368] | -0.001 [-0.003, -0.000] | reverses |
| Qwen3-4B | del | -0.139 [-0.242, -0.035] | -0.111 [-0.158, -0.064] | persists |
| Qwen3-8B | quit | +0.939 [+0.853, +1.027] | +0.370 [+0.312, +0.428] | persists |
| Qwen3-8B | qr | +0.642 [+0.601, +0.685] | +0.113 [+0.095, +0.131] | persists |
| Qwen3-8B | c3 | +2.504 [+2.337, +2.670] | +0.143 [+0.072, +0.213] | persists |
| Qwen3-8B | c | +4.024 [+3.846, +4.203] | +0.046 [+0.038, +0.054] | persists |
| Qwen3-8B | del | -0.322 [-0.435, -0.211] | -0.080 [-0.122, -0.037] | persists |
| Qwen3-14B | quit | -0.387 [-0.472, -0.303] | -0.212 [-0.244, -0.178] | persists |
| Qwen3-14B | qr | +2.136 [+1.933, +2.340] | +0.172 [+0.116, +0.234] | persists |
| Qwen3-14B | c3 | +12.699 [+12.303, +13.095] | +1.913 [+1.750, +2.077] | persists |
| Qwen3-14B | c | +0.580 [+0.549, +0.611] | +0.147 [+0.132, +0.162] | persists |
| Qwen3-14B | del | -1.056 [-1.387, -0.738] | +0.420 [+0.312, +0.523] | reverses |
| OLMo-2-7B | quit | -0.057 [-0.072, -0.043] | +0.003 [-0.004, +0.009] | not detected |
| OLMo-2-7B | qr | -0.012 [-0.021, -0.002] | -0.008 [-0.015, -0.001] | persists |
| OLMo-2-7B | c3 | +0.598 [+0.550, +0.647] | +0.002 [-0.008, +0.011] | not detected |
| OLMo-2-7B | c | +0.300 [+0.281, +0.319] | -0.000 [-0.002, +0.002] | not detected |
| OLMo-2-7B | del | -0.039 [-0.053, -0.025] | +0.008 [+0.001, +0.015] | reverses |
| Hermes-3-8B | quit | -0.001 [-0.038, +0.037] | -0.078 [-0.091, -0.064] | not identifiable |
| Hermes-3-8B | qr | +0.116 [+0.105, +0.126] | +0.006 [+0.003, +0.010] | persists |
| Hermes-3-8B | c3 | +1.143 [+1.047, +1.242] | +0.015 [+0.003, +0.028] | persists |
| Hermes-3-8B | c | +0.383 [+0.349, +0.417] | +0.004 [+0.001, +0.007] | persists |
| Hermes-3-8B | del | +0.032 [+0.006, +0.057] | +0.003 [-0.011, +0.018] | not detected |
| Qwen2.5-7B | quit | -0.125 [-0.167, -0.084] | -0.178 [-0.208, -0.147] | persists |
| Qwen2.5-7B | qr | +0.178 [+0.150, +0.206] | +0.034 [+0.012, +0.056] | persists |
| Qwen2.5-7B | c3 | +0.991 [+0.751, +1.239] | -0.006 [-0.039, +0.027] | not detected |
| Qwen2.5-7B | c | +0.196 [+0.155, +0.238] | +0.046 [+0.035, +0.056] | persists |
| Qwen2.5-7B | del | +0.036 [-0.005, +0.079] | -0.023 [-0.048, +0.003] | not identifiable |
| granite-3.1-8B | quit | +7.601 [+6.130, +9.043] | +1.043 [+0.806, +1.277] | persists |
| granite-3.1-8B | qr | +0.000 [+0.000, +0.000] | -0.003 [-0.008, +0.000] | not identifiable |
| granite-3.1-8B | c3 | +20.239 [+18.041, +22.447] | +0.378 [+0.075, +0.694] | persists |
| granite-3.1-8B | c | +2.713 [+2.167, +3.278] | -0.013 [-0.020, -0.008] | reverses |
| granite-3.1-8B | del | -0.201 [-0.675, +0.267] | -0.094 [-0.240, +0.047] | not identifiable |

- Qwen3-4B: persists 3, reverses 2, not detected 0, not identifiable 0
- Qwen3-8B: persists 5, reverses 0, not detected 0, not identifiable 0
- Qwen3-14B: persists 4, reverses 1, not detected 0, not identifiable 0
- OLMo-2-7B: persists 1, reverses 1, not detected 3, not identifiable 0
- Hermes-3-8B: persists 3, reverses 0, not detected 1, not identifiable 1
- Qwen2.5-7B: persists 3, reverses 0, not detected 1, not identifiable 1
- granite-3.1-8B: persists 2, reverses 1, not detected 0, not identifiable 2

delta 0.05
  Qwen3-4B        quit:R qr:P c3:? c:0 del:NI
  Qwen3-8B        quit:P qr:P c3:P c:? del:?
  Qwen3-14B       quit:P qr:P c3:P c:P del:R
  OLMo-2-7B       quit:NI qr:NI c3:0 c:0 del:NI
  Hermes-3-8B     quit:NI qr:0 c3:0 c:0 del:NI
  Qwen2.5-7B      quit:P qr:? c3:0 c:? del:NI
  granite-3.1-8B  quit:P qr:NI c3:P c:0 del:NI
delta 0.1
  Qwen3-4B        quit:R qr:P c3:0 c:0 del:NI
  Qwen3-8B        quit:P qr:? c3:? c:0 del:?
  Qwen3-14B       quit:P qr:P c3:P c:P del:R
  OLMo-2-7B       quit:NI qr:NI c3:0 c:0 del:NI
  Hermes-3-8B     quit:NI qr:0 c3:0 c:0 del:NI
  Qwen2.5-7B      quit:NI qr:0 c3:0 c:0 del:NI
  granite-3.1-8B  quit:P qr:NI c3:? c:0 del:NI
delta 0.2
  Qwen3-4B        quit:? qr:P c3:0 c:0 del:NI
  Qwen3-8B        quit:P qr:0 c3:? c:0 del:0
  Qwen3-14B       quit:? qr:? c3:P c:0 del:R
  OLMo-2-7B       quit:NI qr:NI c3:0 c:0 del:NI
  Hermes-3-8B     quit:NI qr:NI c3:0 c:0 del:NI
  Qwen2.5-7B      quit:NI qr:NI c3:0 c:NI del:NI
  granite-3.1-8B  quit:P qr:NI c3:? c:0 del:NI
