# Benchmarks
The following benchmarks were performed on an AMD Ryzen 9 9950X3D (AVX-512) running 16 threads (16 cores available in a container), built in Release with GCC 15.2 and `-march=native`. The source data used is available in the ```Hams/*``` directory.
The input files were generated with ```HamGen.py``` and ```makeOperators.py```. 
The command line to run the benchmarks is: ```./cppAnsatzSynth filepath ./Hams/H4/L1/H4 optimise writeproperties```

Note that exact energies and number of iterations will depend on the machine. This is due to differences in threading and floating point not being associative.
Results are repeatable between runs however. Observed variation 14th decimal place between runs.

Each iteration consists of a full hessian evaluation along with backtracking. Approximate times are shown as each step requires a slightly different time due to backtracking.
The time per iteration is the median of the `Time (ms)` values printed by `optimise` for each iteration; where repeated runs differed noticeably, the range of the per-run medians is shown. The evaluation counts are the final `Energy Evals` and `Hess Evals` values printed by `optimise`, the minimum is the `Elec. Energy` of the optimised path from `writeproperties`, and the Full CI energy is the lowest eigenvalue printed by `writeproperties` (dense diagonalisation, printed to 10 significant figures, below 5000 states; power iteration below 100000 states; not computed above that). Systems up to H10 have the Hamiltonian fully constructed as a sparse matrix, H12 and above apply it on the fly (second quantised).

| System  |  Time per Iteration | Number of Hessian evaluations | Number of Energy Evaluations | Number of operators |Minima Found| Full CI Energy |
|---|---|---|---|---|---|---|
|H4 L1 | <1ms   | 13  | 31   | 15 |-2.838345804245581|-3.04433127|
|H4 L5 | 4ms    | 26  | 91   |75  |-3.044331269649872|-3.04433127|
|H6 L1 | 1ms    | 23  | 59   |25  |-4.759840743255421|-5.149113001|
|H6 L5 | 4ms    | 161 | 675  |125 |-5.14172063969214 |-5.149113001|
|H8 L1 | 3ms    | 42  | 129  |35  |-6.865895722697262|-7.432896857|
|H8 L5 | 70ms-140ms | 419 | 1783 |175 |-7.358225689122189|-7.432896857|
|H10 L1| 50ms   | 93  | 255  |45  |-9.116158337914198|-9.850065604430419|
|H10 L5| 310ms  | 232 | 1053 |225 |-9.286121567190197|-9.850065604430419|
|H12 L1| 1.8s-2.1s | 97 | 241 |55| -11.47368113870398| |
|H12 L5| 15s | 431 | 1902 |275| -11.81742761855528 | |

H14 was not run on this machine: an H14 L1 iteration takes 80s-100s, so a full optimisation would take several hours.

Since one does not always want a full hessian. The time for an evolution of the statevector and also calculation of the gradient are listed below. These are the medians of the `FusedEvolve Time taken` and `DerivTimeTaken (ms)` values logged during the run above (requires `LOGTIMINGS` in `globals.h`; the logging itself makes no measurable difference to the time per iteration).

| System  |  Time for statevector evolution | Time for Gradient |
|---|---|---|
|H4 L1 | <1ms   | <1ms | 
|H4 L5 | <1ms   | <1ms |
|H6 L1 | <1ms   | <1ms |
|H6 L5 | <1ms   | <1ms |
|H8 L1 | <1ms   | <1ms |
|H8 L5 | <1ms   | 5ms  |
|H10 L1| <1ms   | 9ms  |
|H10 L5| 3ms    | 13ms |
|H12 L1| 12ms   | 220ms-280ms |
|H12 L5| 61ms   | 316ms |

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
