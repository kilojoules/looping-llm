# Definitive matrix summary

### iterperm  (train k<=8; seeds report mean±std)

| config | trained acc | unseen acc | unseen oracle | n |
|---|---|---|---|---|
| vanilla | 0.232±0.018 | 0.09±0.011 | — | 3 |
| cot | 1.0±0.0 | 0.021±0.029 | — | 3 |
| rec_learned | 0.981±0.027 | 0.004±0.005 | 0.95±0.07 | 3 |
| rec_functional | 0.972±0.04 | 0.014±0.02 | 0.873±0.176 | 3 |
| rec_struct | 0.125±0.0 | 0.004±0.005 | 0.953±0.064 | 3 |
| rec_anytime | 0.675±0.24 | 0.043±0.03 | 0.054±0.037 | 3 |

**D4 (iterperm):** unseen oracle(computation)=0.95 vs learned-halt(control)=0.004 → computation extrapolates, control does not
**D6 (iterperm):** trained oracle rec_learned=0.98 vs rec_anytime=0.683 → anytime corrupts computation

### parity  (train k<=10; seeds report mean±std)

| config | trained acc | unseen acc | unseen oracle | n |
|---|---|---|---|---|
| vanilla | 0.644±0.064 | 0.499±0.002 | — | 3 |
| rec_learned | 0.849±0.087 | 0.487±0.016 | 0.544±0.013 | 3 |
| rec_functional | 0.962±0.029 | 0.506±0.009 | 0.551±0.026 | 3 |
| rec_struct | 0.602±0.008 | 0.501±0.002 | 0.549±0.011 | 3 |
| rec_anytime | 0.799±0.048 | 0.506±0.005 | 0.512±0.008 | 3 |

**D4 (parity):** unseen oracle(computation)=0.544 vs learned-halt(control)=0.487 → inconclusive
**D6 (parity):** trained oracle rec_learned=0.962 vs rec_anytime=0.914 → no clear corruption

### s5  (train k<=8; seeds report mean±std)

| config | trained acc | unseen acc | unseen oracle | n |
|---|---|---|---|---|
| vanilla | 0.589±0.064 | 0.324±0.003 | — | 3 |
| rec_learned | 0.577±0.035 | 0.375±0.012 | 0.401±0.021 | 3 |
| rec_functional | 0.712±0.079 | 0.36±0.011 | 0.381±0.038 | 3 |
| rec_struct | 0.392±0.012 | 0.288±0.003 | 0.411±0.036 | 3 |
| rec_anytime | 0.593±0.078 | 0.37±0.014 | 0.369±0.021 | 3 |

**D4 (s5):** unseen oracle(computation)=0.401 vs learned-halt(control)=0.375 → inconclusive
**D6 (s5):** trained oracle rec_learned=0.742 vs rec_anytime=0.724 → no clear corruption
