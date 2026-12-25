# Arduino UNO Hardware Benchmark Log (Section 5.4)

Board: **Arduino UNO (ATmega328P @ 16 MHz, no FPU)**, model tables stored in flash (`PROGMEM`).
Protocol: Host streams the 5 raw descriptors over 115200-baud UART across all 960 test frames of the six main ATR-MIRSDT sequences; the board measures on-device `predict()` latency via `micros()`.

## 1. 32-Rule Model (`data19`, `model_data19.h`, 1.6 KB flash tables)

| Sequence | Test frames | Mean inference (ms) | P95 (ms) | Max (ms) | Serial round-trip (ms) |
|---|---:|---:|---:|---:|---:|
| data1 | 77 | 13.67 | 13.78 | 13.79 | 22.02 |
| data4 | 156 | 13.72 | 14.18 | 14.21 | 22.28 |
| data7 | 77 | 13.31 | 14.18 | 14.32 | 22.02 |
| data14 | 282 | 13.98 | 14.16 | 14.17 | 22.49 |
| data19 | 272 | 13.89 | 14.46 | 14.51 | 22.55 |
| data22 | 96 | 13.82 | 14.19 | 14.24 | 22.46 |

- **Mean inference time**: **13.73 ms** (41% of a 30 fps / 33.3 ms frame budget)
- **Numerical agreement with `float32` NumPy on `data19`**: $\max \|\hat{\mathbf{y}}_{\text{UNO}} - \hat{\mathbf{y}}_{\text{NumPy}}\|_2 = 6.6 \times 10^{-5}\text{ px}$

## 2. 68-Rule Model (`data7`, `model_data7.h`, 3.3 KB flash tables)

| Sequence | Test frames | Mean inference (ms) | P95 (ms) | Max (ms) | Serial round-trip (ms) |
|---|---:|---:|---:|---:|---:|
| data1 | 77 | 33.18 | 33.30 | 33.53 | 41.57 |
| data4 | 156 | 32.10 | 32.34 | 32.38 | 40.68 |
| data7 | 77 | 32.96 | 33.38 | 33.56 | 41.77 |
| data14 | 282 | 31.06 | 31.13 | 31.21 | 39.53 |
| data19 | 272 | 32.31 | 33.27 | 33.51 | 41.00 |
| data22 | 96 | 31.09 | 31.52 | 31.78 | 39.67 |

- **Mean inference time**: **32.11 ms** (96% of a 30 fps / 33.3 ms frame budget)
- **Numerical agreement with `float32` NumPy on `data7`**: $\max \|\hat{\mathbf{y}}_{\text{UNO}} - \hat{\mathbf{y}}_{\text{NumPy}}\|_2 = 6.9 \times 10^{-5}\text{ px}$
