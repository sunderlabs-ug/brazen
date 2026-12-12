# Benchmark data

## README figures

The [12 December 2026 contact report](contact-20261212.md) covers the four robot
tasks, numerical agreement and [how to regenerate the charts](contact-20261212.md#reproduction).
The [wall timings](contact-20261212.json) and [Metal profile](profile-20261212.json)
are provisional because of high system load.

The [Apple GPU comparison](apple-gpu-20261212-refresh.md) covers Brazen `9cc48a4`,
mujoco-mac-metal and batched MLX. Both the [separate trials](apple-gpu-20261212-refresh.json)
and [alternating humanoid runs](apple-gpu-20261212-refresh-paired.json) exceeded
the load threshold.

The [paired humanoid measurements](apple-gpu-20261212-kernels.md) compare the
kernels at `b4a341f` and `99a98dd`. The [raw data](apple-gpu-20261212-kernels.json) include
both the high-load session and the repeat that passed the load check.

## Earlier measurements

- [Contact workloads, 30 November](bench-20261130.json) supplies the data for the
  [technical report](../../docs/technical-report.tex). It records aggregate agreement and per-trial wall and
  GPU timings. The bundled scenes contain the initial states.
- [Contact workloads, 2 December](contact-20261202.json) reruns the same four workloads and
  full CPU thread sweep at 16,384 environments. CPU performance fell under higher observed
  load. Use both records when interpreting the ratios.
- [Metal profile, 2 December](profile-20261202.json) records per-dispatch GPU times from the
  first physics step and an end-to-end GPU time over a full control interval.
- [Apple GPU sweep, 30 November](apple-gpu-20261130.json) combines the two runs of
  `bench/h2h/run_all.py`. Tracebacks and process IDs are omitted. The harness marks rows
  provisional if the measured load exceeds its threshold. Empty timing cells indicate that
  an engine or batch size did not complete successfully. The adapter versions are pinned
  in `bench/h2h/setup_engines.sh`.
- [Apple GPU comparison, 2 December](apple-gpu-20261202.json) is the report's three-model
  GPU comparison at 16,384 environments. All completed rows met the harness load
  threshold. To reproduce it, add the following arguments to `bench/h2h/run_all.py`:
  `--engines brazen mmm luc luc:fused --workloads pendulum cartpole humanoid --sizes 16384`.
- [Apple GPU comparison, 12 December](apple-gpu-20261212.md) compares updated Brazen
  and `fa14815` against the pinned MPS and MLX ports. The [data](apple-gpu-20261212.json)
  retain trial times, peak load and agreement checks.
- [Solver update, 12 December](apple-gpu-20261212-solver.md) records the second
  optimization pass, alternating builds, a new head-to-head and hardware
  measurements. The [recheck](apple-gpu-20261212-recheck.json) passed the load
  threshold. The [earlier timings](apple-gpu-20261212-solver.json) are provisional.
- [Fused Euler update, 12 December](apple-gpu-20261212-fused.md) compares
  the first fused humanoid solver with batched MLX in alternating trials.
- [Apple GPU scaling, 12 December](apple-gpu-20261212-scaling.md) covers the
  [standard sweep](apple-gpu-20261212-scaling.json) for Brazen `7f769ff`, [alternating
  trials with cooperative MLX](apple-gpu-20261212-cooperative.json) and
  [intermediate planar results](apple-gpu-20261212-planar.json).
- [Native Metal and MLX, 2 December](native-paths-20261202.json) records interleaved
  trials before and after the Metal changes. The MLX policy-loop runs compare NumPy
  transfers with shared Metal buffers on the optimized checkout. Metal timings use GPU
  command buffer time. Policy-loop timings include host overhead and MLX execution.
- [Menagerie scan, 30 November](menagerie-20261130.json) records the outcome per model
  directory. The original scan did not save the Menagerie commit. Results can change as
  the model collection changes.

Run these commands from the repository root to regenerate the earlier tables.

```sh
python bench/table.py bench/results/bench-20261130.json
python bench/table.py bench/results/contact-20261202.json
python bench/h2h/report.py bench/results/apple-gpu-20261130.json
```
