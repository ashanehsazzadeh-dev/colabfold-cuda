# Fastest-reference re-timing (Anthropic uplifting kit f4f62fa, route C venvs), 512 tokens, 1 seq, 4 passes, 200 steps, 1 sample

Running log, in the order measured: every arm tried, including superseded ones (marked PROVISIONAL or explained in
the notes column). REPRODUCE.md says how each was run; the final value per model and GPU is the last non-provisional row.
| model | GPU | arm | warm fold s | end-to-end s (compile cache warm) | notes |
|---|---|---|---|---|---|
| Boltz-2 | A100 | stock (kit env, cuEq on) | 16.31 (1st) | - | page own 14.97 / 57.6 |
| Boltz-2 | A100 | kit exact | 9.23 | - | |
| Boltz-2 | A100 | kit fast | 3.49 | 29.7 | 28/28 levers on |
| Boltz-2 | GH200 | stock (kit env, cuEq on) | 14.18 (2nd) | - | page own 12.13 / 30.4 |
| Boltz-2 | GH200 | kit exact | 4.51 | - | |
| Boltz-2 | GH200 | kit fast | 1.53 | 15.5 | all levers on |
| Chai-1 | A100 | stock (kit env), 1st fold of a process | 75.5-80.2 | 104-108 | page own 50.42 (2nd fold) / 100.8 |
| Chai-1 | A100 | kit exact | 19.10 | - | |
| Chai-1 | A100 | kit fast (eager step) | 10.40 | 68.0 | compiled lever skipped: no cc80 AOTI packages |
| Chai-1 | A100 | kit fast + `run.sh warm` AOTI packages | 10.38 | 68.2-68.8 | compiled on; same time |
| Chai-1 | GH200 | stock (kit env), 1st fold | 43.98-44.36 | 56.0-56.5 | page own 23.69 / 52.5 |
| Chai-1 | GH200 | kit fast (x86-only sm90a .so missing) | 17.17 | 56.4-57.6 | PROVISIONAL: rebuilding kit kernels for aarch64 |
| Chai-1 | GH200 | kit exact | FAILED | - | flash_transition_sm90a.so x86-only; rebuilding |
| Boltz-2 | GH200 | kit fast (ARM-built sm90a kernels) | 1.43 | - | |
| Boltz-2 | GH200 | kit exact (ARM-built kernels) | 4.56 | - | |
| Chai-1 | GH200 | kit exact (ARM-built kernels) | 8.02 | - | |
| Chai-1 | GH200 | kit fast (ARM kernels; compiled step failed: gcc 11 lacks armv9 -march) | 14.08 | 54.9-55.1 | re-running with g++-12 |
| IntelliFold-2 | A100 | own PyTorch + fast_layernorm + DeepSpeed evo attention (both built/loaded) | 100.88 | first fold 615.8 | page own 113.1 |
| Chai-1 | A100 | kit fast + 1-sample AOTI package (compile=on:aoti) | 9.42 | 67.4-67.7 | FINAL A100 kit row; 5-sample warm packages never matched 1-sample folds |
| Chai-1 | GH200 | kit fast, ARM kernels, g++-12, dynamo compile per process | 3.76 | 93.3-95.1 | AOTI 1-sample packages next |
| RF3 | A100 | own code + cuEquivariance 0.14 (SHOULD_USE_CUEQUIVARIANCE=True) | 23.48 | 105.1 process (2 folds) | page own 35.18 |
| RF3 | A100 | kit fast (same harness: validation_step timer) | 3.13 | 100.0 process (2 folds) | fpf_tg skipped probe_zero:fpf_v2 - check |
| RF3 | A100 | kit exact | 7.06 | 97.8 process | |
| OpenDDE v1 | A100 | own 1.1.0 + cuEq trimul/triatt + fast_layernorm (built, loaded) + bf16 | 25.97 | 157.9 process (2 folds) | page own 27.4 (had LAYERNORM_TYPE=torch); OpenDDE-Kernel is v2-only per its docs |
| Chai-1 | GH200 | kit fast + 1-sample AOTI (ARM kernels, g++-12) | 3.99 | 39.9-40.0 | FINAL GH200 kit row |
| RF3 | GH200 | kit fast | 2.14 | 54.1 process (2 folds) | fpf_xln, fpf_tg, confhoist skipped probe_zero - check |
| OpenDDE v1 | A100 | kit fast (1.1.1) | 10.79 | - | |
| OpenDDE v1 | A100 | kit exact | 15.17 | - | |
| OpenDDE v1 | A100 | kit off = stock 1.1.1 + bf16 + fast_layernorm | 26.76 | - | agrees with own 25.97 |
| RF3 | GH200 | kit exact | 4.04 | 37.1 process | |
| RF3 | A100 | stock at kit pin (foundry 4010e3e2) + cuEq 0.11.1, SHOULD_USE_CUEQUIVARIANCE=True | 23.27 | 108.4 process | |
| RF3 | GH200 | stock at kit pin + cuEq 0.11.1 (ARM), flag True | 20.20 | 61.7 process | page own 23.16 |
