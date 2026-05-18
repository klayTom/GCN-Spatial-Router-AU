# Spatial Routing Summary

| Case | Active Regions | Baseline Target Higher | Stage1 Target Higher | Target Gain Higher | Baseline Leakage Lower | Stage1 Leakage Lower | Leakage Drop Higher |
|---|---:|---:|---:|---:|---:|---:|---:|
| AU12_4_0 | mouth | 0.1833 | 0.3573 | 0.1740 | 0.3531 | 0.2231 | 0.1300 |
| AU1_4_0 | brow | 0.1630 | 0.3132 | 0.1502 | 0.3012 | 0.2393 | 0.0619 |
| AU1_4_0_AU12_4_0 | brow+mouth | 0.3457 | 0.4851 | 0.1394 | 0.6543 | 0.5149 | 0.1394 |
| AU25_4_0 | mouth | 0.1833 | 0.3637 | 0.1804 | 0.3531 | 0.2190 | 0.1341 |
| AU4_4_0_AU15_4_0_AU17_4_0 | brow+mouth | 0.3457 | 0.4896 | 0.1439 | 0.6543 | 0.5104 | 0.1439 |

Positive target gain means Stage1 concentrates more AU response in the anatomically expected region.
Positive leakage drop means Stage1 reduces response in the anatomically unrelated region.

## Full Metrics

| Case | Model | Target Higher | Leakage Lower | Upper Face | Lower Face | Brow | Eye | Nose | Mouth |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AU12_4_0 | baseline | 0.1833 | 0.3531 | 0.3531 | 0.3012 | 0.1630 | 0.1975 | 0.1204 | 0.1833 |
| AU12_4_0 | stage1 | 0.3573 | 0.2231 | 0.2231 | 0.5002 | 0.0935 | 0.1356 | 0.1497 | 0.3573 |
| AU1_4_0 | baseline | 0.1630 | 0.3012 | 0.3531 | 0.3012 | 0.1630 | 0.1975 | 0.1204 | 0.1833 |
| AU1_4_0 | stage1 | 0.3132 | 0.2393 | 0.5049 | 0.2393 | 0.3132 | 0.2134 | 0.1105 | 0.1317 |
| AU1_4_0_AU12_4_0 | baseline | 0.3457 | 0.6543 | 0.3531 | 0.3012 | 0.1630 | 0.1975 | 0.1204 | 0.1833 |
| AU1_4_0_AU12_4_0 | stage1 | 0.4851 | 0.5149 | 0.3654 | 0.3833 | 0.2166 | 0.1637 | 0.1195 | 0.2688 |
| AU25_4_0 | baseline | 0.1833 | 0.3531 | 0.3531 | 0.3012 | 0.1630 | 0.1975 | 0.1204 | 0.1833 |
| AU25_4_0 | stage1 | 0.3637 | 0.2190 | 0.2190 | 0.5099 | 0.0917 | 0.1332 | 0.1534 | 0.3637 |
| AU4_4_0_AU15_4_0_AU17_4_0 | baseline | 0.3457 | 0.6543 | 0.3531 | 0.3012 | 0.1630 | 0.1975 | 0.1204 | 0.1833 |
| AU4_4_0_AU15_4_0_AU17_4_0 | stage1 | 0.4896 | 0.5104 | 0.3324 | 0.4181 | 0.1932 | 0.1524 | 0.1270 | 0.2968 |
