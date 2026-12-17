# Benchmarks
The following benchmarks were performed on an Intel i7-4790K running 8 threads. The source data used is available in the ```Hams/*``` directory.
The input files were generated with ```HamGen.py``` and ```makeOperators.py```. 
The command line to run the benchmarks is: ```./cppAnsatzSynth filepath ./Hams/H4/L1/H4 optimise writeproperties```

Note that exact energies and number of iterations will depend on the machine. This is due to differences in threading and floating point not being associative.
Results are repeatable between runs however. Observed variation 14th decimal place between runs.

Each iteration consists of a full hessian evaluation along with backtracking. Approximate times are shown as each step requires a slightly different time due to backtracking.

| System  |  Time per Iteration | Number of Hessian evaluations | Number of Energy Evaluations | Number of operators |Minima Found| Full CI Energy |
|---|---|---|---|---|---|---|
|H4 L1 | <1ms   | 13  | 31   | 15 |-2.838345804245581|-3.044331269649872|
|H4 L5 | 2ms    | 25  | 92   |75  |-3.044331269649872|-3.044331269649872|
|H6 L1 | 3ms    | 23  | 59   |25  |-4.759840743255419|-5.149112835060145|
|H6 L5 | 10ms   | 73  | 318  |125 |-5.128399182822014|-5.149112835060145|
|H8 L1 | 10ms   | 42  | 114  |35  |-6.86589572269726 |-7.432896539075386|
|H8 L5 | 50ms   | 582 | 2332 |175 |-7.387496054171396|-7.432896539075386|
|H10 L1| 200ms  | 97  | 250  |45  |-9.1161583379142  |-9.850065633544068|
|H10 L5| 2000ms | 365 | 1650 |225 |-9.364927648773898|-9.850065633544068|
|H12 L1| 17s-30s |  |  |55| | |
|H12 L5| 90s | | |275| | |

Since one does not always want a full hessian. The time for an evolution of the statevector and also calculation of the gradient are listed below

| System  |  Time for statevector evolution | Time for Gradient |
|---|---|---|
|H4 L1 | <1ms   | <1ms | 
|H4 L5 | <1ms    | <1ms|
|H6 L1 | <1ms    | 1ms |
|H6 L5 | <1ms   | 1ms  |
|H8 L1 | <1ms   | 2ms  |
|H8 L5 | <1ms   | 3ms  |
|H10 L1| 1ms    | 20ms |
|H10 L5| 6ms | 30ms    |
|H12 L1| 25ms | 4000ms |
|H12 L5| 120ms| 4000ms |

Note that the majority of the time is spent in applying the Hamiltonian to a statevector and not statevector evolution. 

The same benchmarks were also repeated on a cluster with 2x Intel(R) Xeon(R) Gold 6248 CPU @ 2.50GHz and 40 threads. 

| System  |  Time per Iteration | Number of Hessian evaluations | Number of Energy Evaluations | Number of operators |Minima Found| Full CI Energy |
|---|---|---|---|---|---|---|
|H4 L1 |  <1ms  | 13 | 31| 15 |-2.838345804245581|-3.044331269649872|
|H4 L5 | <1ms   |23 | 78 |75  |3.044331269649872|-3.044331269649872|
|H6 L1 |  1ms   | 23|  59  |25  |-4.759840743255421|-5.149112835060145|
|H6 L5 | 10ms |177|745|125 |-5.141181237148116|-5.149112835060145|
|H8 L1 | 10ms |41|111|35  |-6.865895722697262|-7.432896539075386|
|H8 L5 | 30ms |474|1828|175 |-7.350426753771566|-7.432896539075386|
|H10 L1| 80ms |96  |266|45  |-9.116158337914195|-9.850065633544068|
|H10 L5| 600ms | 365 |1626|225 |-9.307068450398951|-9.850065633544068|
|H12 L1| 4s | 94 |261|55|-11.47368113870397 | |
|H12 L5| 26s |441|1781|275|-12.07083152763985 | |
|H14 L1| 125s |118 |316|65| -13.92332526864589| |
|H14 L5| 700s|204 |1040 |325|-14.11616902044942 | |

And 

| System  |  Time for statevector evolution | Time for Gradient |
|---|---|---|
|H4 L1 | <1ms   | <1ms | 
|H4 L5 | <1ms    | <1ms|
|H6 L1 | <1ms    | <1ms |
|H6 L5 | <1ms   | 9ms |
|H8 L1 | <1ms   | 4ms |
|H8 L5 | <1ms   | 8ms |
|H10 L1|  2ms   | 10ms |
|H10 L5| 10ms | 24ms |
|H12 L1| 34ms | 650ms |
|H12 L5| 150ms | 950ms |
|H14 L1| 640ms | 22s |
|H14 L5| 3200ms | 28s |

The significant jump in time from H10 to H12 when calculating the derivative is partially due to the Hamiltonian being computed on the fly vs pre-stored.

## Second-quantised Hamiltonian apply (AVX-512)

Time for one `HamiltonianMatrix::apply` on the on-the-fly (second-quantised) path, new AVX-512 kernel versus `origin/main` at `ca8d076` built the same way (Release, GCC 15.2, `-march=native`). Machine: 16 cores of a container on an AVX-512 (F/VL/BW/DQ/VPOPCNTDQ) workstation, `OMP_NUM_THREADS=16` unless stated. Systems are `Hams/*/L1` with the S_z compressor at half filling (N = compressed dimension). H10 is forced onto the second-quantised path in both builds; H12 and H14 use it anyway. Times are medians after one warm-up; the matrix-matrix table uses 3 to 5 repetitions from a single session. Results agree with `origin/main` to the printed checksum precision.

Matrix-vector, real vectors (W=1) and complex vectors (W=2, `COMPLEX_MODE=ON`). "PR #4" is the original `vectorisedHamiltonian` branch (W=1 only; it does not compile in complex mode). Entries are median (min-max) over 21 (H10), 11 (H12, 16 threads) or 5 repetitions; speed-ups are ratios of medians.

| System | N | Threads | W=1 main | W=1 PR #4 | W=1 new | new vs main | new vs PR #4 | W=2 main | W=2 new | new vs main |
|---|---|---|---|---|---|---|---|---|---|---|
|H10| 63504 | 16 | 27.4ms (17.3-37.5) | 12.5ms (6.6-18.5) | 12.3ms (9.3-14.8) | 2.2x | 1.0x | 29.5ms (19.9-38.4) | 15.1ms (9.9-17.4) | 2.0x |
|H12| 853776 | 16 | 611ms (506-661) | 227ms (177-283) | 194ms (176-221) | 3.1x | 1.17x | 588ms (575-647) | 279ms (263-291) | 2.1x |
|H12| 853776 | 1 | 6.15s (6.13-6.18) | 2.41s (2.41-2.42) | 2.37s (2.36-2.38) | 2.6x | 1.02x | 8.54s (8.15-8.65) | 3.73s (3.72-3.74) | 2.3x |
|H14| 11778624 | 16 | 14.03s (13.93-14.08) | 6.68s (6.66-6.71) | 6.45s (6.38-6.47) | 2.2x | 1.04x | 19.27s (18.91-20.01) | 10.05s (9.98-10.14) | 1.9x |

Single-threaded, an earlier version of the kernel that masked the `compressPerm` gather to the valid lanes was about 4% slower than PR #4 (2.51s); gathering all 8 lanes, as PR #4 does, gives the 2.37s shown (medians of 2363-2367ms over three interleaved rounds against PR #4's 2399-2412ms). The other W=1 rows were measured with the masked version. At 16 threads it is as fast or faster, probably because of the 8-aligned per-thread ranges (one range per thread instead of `NUM_CORES` ranges plus a remainder). Times at 16 threads vary between sessions, especially for small systems: H12 W=1 on `origin/main` measured 456ms in an earlier session.

Matrix-matrix (`apply` on a ColMajor R x N matrix, as used by `evolveHessian` with R = unique parameters + 1, e.g. 23/28/33 for H10/H12/H14 L1 and 131/160/189 for L5). "R x vec" is R times the new matrix-vector time.

| System | R | Real main | Real new | Speed-up | Real R x vec | Complex main | Complex new | Speed-up | Complex R x vec |
|---|---|---|---|---|---|---|---|---|---|
|H10| 8   | 30.5ms | 23.5ms | 1.3x | 78ms  | 33.0ms | 25.1ms | 1.3x | 120ms |
|H10| 23  | 38.4ms | 25.5ms | 1.5x | 223ms | 51.2ms (37.8-53.4) | 41.5ms (29.8-43.5) | 1.2x | 345ms |
|H10| 32  | 38.1ms | 30.4ms | 1.3x | 311ms | 50.3ms | 43.1ms | 1.2x | 480ms |
|H10| 128 | 90.8ms | 72.7ms | 1.2x | 1.24s | 272ms  | 252ms  | 1.08x | 1.92s |
|H10| 131 | 95.9ms | 86.4ms | 1.1x | 1.27s | 299ms  | 276ms  | 1.08x | 1.97s |
|H12| 8   | 777ms  | 515ms  | 1.5x | 1.52s | 1.23s  | 651ms  | 1.9x | 2.09s |
|H12| 28  | 1.62s  | 1.03s  | 1.6x | 5.33s | 2.62s  | 2.12s  | 1.2x | 7.32s |
|H12| 32  | 1.64s  | 1.08s  | 1.5x | 6.09s | 2.98s  | 2.54s  | 1.2x | 8.36s |
|H12| 128 | 7.35s  | 6.60s  | 1.1x | 24.4s | 17.9s  | 17.0s  | 1.05x | 33.5s |
|H12| 160 | 10.1s  | 9.28s  | 1.09x | 30.5s | 23.8s  | 22.9s  | 1.04x | 41.8s |
|H12 (1 thread)| 28 | 16.0s | 10.6s | 1.5x | 70.9s | 19.7s | 13.1s | 1.5x | 105s |
|H14| 8   | 30.9s  | 17.4s  | 1.8x | 51.5s | 45.6s  | 26.1s  | 1.7x | 82.7s |

Matrix-vector gains come from processing 8 basis states per operator with gathers and masked FMAs. For matrix-matrix the gain shrinks with R: each connected state adds a whole row of R (2R for complex) values, so large R is limited by memory traffic rather than by the matrix-element computation. Applying H to all R vectors at once remains 1.8x to 17x faster than R separate matrix-vector calls. A first measurement of complex H10 R=23 gave 0.98x; repeated with 21 repetitions (shown, and a second run with medians 48.8ms vs 41.2ms) the new code is 1.2x faster, so that result was noise.
