# Wind turbine MPC with a learned wind forecast

Model predictive control (MPC) of one 5 MW wind turbine, and a fair test of one question:

> **Does a machine-learned wind forecast make the MPC better than an MPC that simply assumes the wind stays as it is?**

It runs on a laptop in 30 to 60 minutes (2 CPU cores). The numbers in the tables are copied from files in `results/`, which `scripts/run_all.py` writes. A few numbers in the text are derived by hand or read from figures, and I say so where that happens.

## The short answer

All changes are on the same wind series, 8 seeds x 5 mean wind speeds. Brackets are 95% intervals over the 8 seeds (explained below the table).

| | Energy | Tower fatigue proxy | Pitch travel | Power variability |
|---|---|---|---|---|
| **Oracle** (perfect 8 s preview) vs MPC without preview | **+0.93%** [0.76, 1.09] | **-28.5%** [-32.9, -24.1] | -0.29 deg/s | -14.1% |
| **Ridge** (linear learned forecast) vs MPC without preview | +0.06% [-0.03, 0.15], not distinguishable from 0 | -5.0% [-6.0, -4.0] | +0.43 deg/s | +10.8% [1.5, 20.0] |
| **Boosted trees** vs MPC without preview | -0.08% [-0.17, 0.02], not distinguishable from 0 | -1.5% [-2.9, -0.02] | +0.73 deg/s | +13.8% [2.4, 25.2] |

How to read the intervals: each seed gives one number (its mean over the 5 wind speeds). The same seed produces almost the same wind shape at every mean speed (correlation 0.9 or more), so the 8 seeds, not the 40 runs, are the independent units. The interval is a t interval over those 8 numbers. It covers wind-seed variation at five fixed speeds only. It does not cover model error.

Plain reading:

- **Preview is worth a lot if it is accurate.** In this model, perfect 8 s wind knowledge gives about 1% more energy and about 28% less tower fatigue proxy than the MPC without preview. This is for this MPC design and these weights, and the oracle is not a real sensor (see Limitations).
- **A forecast learned from the turbine's own past wind estimates recovers little of that.**
  - Ridge: the energy gain is about 7% of the oracle's gain, but the interval includes zero (roughly 0 to 16%). The tower gain is about 18% of the oracle's gain (rough range 12% to 25% from the interval ends). These ratios are my arithmetic. Ridge buys this with busier actuators.
  - Boosted trees: no energy gain, a small tower gain, and the busiest actuators of all.
- **This is a null-to-small result for the learned part.** I report it as it is. The value of this repo is a clean, honest test, not a win.
- **MPC with wind preview is well studied** (for example Schlipf et al. 2013, see References). This repo does not claim a new method.

## How the project works

Figure 1 shows what talks to what. Figure 2 shows what one MPC step does. Figure 3 shows how the comparison is kept fair.

![Figure 1: the closed loop](docs/fig_control_loop.svg)

![Figure 2: one MPC step](docs/fig_mpc_step.svg)

![Figure 3: training, tuning and test winds](docs/fig_protocol.svg)

### The five controllers

| Name | What it knows | Role |
|---|---|---|
| Baseline | Only the measured rotor speed. Simplified, ROSCO-inspired torque law and gain-scheduled PI pitch. | The standard way to run this turbine |
| MPC + persistence | Past wind estimates; assumes the wind stays at the recent 2 s average | **The MPC without any learned part.** The fair reference for the learned forecasters |
| MPC + ridge | Past wind estimates, linear model trained on simulated winds | Learned forecaster 1 |
| MPC + boosted trees | Same inputs, gradient boosted trees | Learned forecaster 2 |
| MPC + oracle | The true wind (interval means) for the next 8 s | Upper limit for this design. No real sensor gives this |

### How to read the answer

1. **Oracle vs persistence** is the most a forecast could add to this MPC. It is large, so forecasting is worth studying.
2. **Learned vs persistence** is what the learned part actually adds. This is the headline of the repo.
3. **Anything vs baseline** is the value of MPC itself. It depends on how good the baseline is, so read it with care.

## Results in detail

### Against the baseline controller

![Figure 4: MPC against the baseline](results/fig_vs_baseline.png)

*Figure 4. Change against the baseline on the same wind series (pitch travel: difference in deg/s). Dots are means over 5 wind speeds with equal weight. Bars are 95% t intervals over the 8 seeds.*

| Controller | Energy (%) | Tower fatigue proxy (%) | Pitch travel (deg/s) | Power variability (%) |
|---|---|---|---|---|
| MPC + persistence | +0.15 [0.06, 0.25] | +14.97 [8.97, 20.98] | +0.33 [0.32, 0.34] | +23.60 [14.46, 32.74] |
| MPC + ridge | +0.22 [0.15, 0.28] | +8.95 [3.57, 14.33] | +0.76 [0.71, 0.82] | +34.50 [20.65, 48.34] |
| MPC + boosted trees | +0.08 [-0.03, 0.19] | +13.12 [6.76, 19.48] | +1.06 [0.98, 1.13] | +37.11 [22.26, 51.96] |
| MPC + oracle | +1.08 [0.95, 1.20] | -18.95 [-21.86, -16.04] | +0.04 [0.03, 0.05] | +7.07 [-3.14, 17.27] |

For these MPC weights, tower fatigue was worse than the baseline's in every setting I tried without good preview, and the actuators are busier. Only the oracle beats the baseline on both energy and tower load (-19% against the baseline, and -28.5% against the MPC without preview). The tuning grid only had two tower weights (30 and 300) and the tuning rule did not look at tower load when nothing qualified, so a better tuned MPC could do better here.

### What a better forecast adds (the headline)

![Figure 5: value of the forecast](results/fig_value_of_forecast.png)

*Figure 5. Same layout as Figure 4, but the reference is MPC + persistence.*

| Forecaster | Energy (%) | Tower fatigue proxy (%) | Pitch travel (deg/s) | Power variability (%) |
|---|---|---|---|---|
| Ridge | +0.06 [-0.03, 0.15] | -5.02 [-6.00, -4.04] | +0.43 [0.37, 0.49] | +10.75 [1.46, 20.04] |
| Boosted trees | -0.08 [-0.17, 0.02] | -1.48 [-2.93, -0.02] | +0.73 [0.64, 0.81] | +13.75 [2.35, 25.15] |
| Oracle (limit) | +0.93 [0.76, 1.09] | -28.48 [-32.90, -24.07] | -0.29 [-0.31, -0.27] | -14.13 [-20.35, -7.90] |

### The picture depends on the wind speed

The averages above hide differences between speeds. Percent change, 95% t interval over the 8 seeds of each speed (`results/summary.md`):

| Energy | 8 m/s | 10 m/s | 11.4 m/s | 13 m/s | 16 m/s |
|---|---|---|---|---|---|
| Ridge vs persistence | -0.08 [-0.26, +0.11] | +0.02 [-0.06, +0.10] | -0.04 [-0.26, +0.18] | +0.15 [+0.01, +0.28] | +0.25 [+0.07, +0.43] |
| Boosted trees vs persistence | -0.21 [-0.37, -0.05] | -0.15 [-0.30, -0.01] | -0.18 [-0.43, +0.07] | -0.03 [-0.25, +0.19] | +0.20 [+0.03, +0.37] |
| Oracle vs persistence | +0.20 [+0.14, +0.25] | +0.83 [+0.55, +1.10] | +1.76 [+1.32, +2.20] | +1.34 [+0.83, +1.84] | +0.51 [+0.16, +0.86] |
| Oracle vs baseline | +0.45 [+0.16, +0.75] | +0.60 [+0.43, +0.77] | +1.03 [+0.86, +1.20] | +1.37 [+1.26, +1.48] | +1.93 [+1.75, +2.10] |
| Persistence vs baseline | +0.26 [-0.03, +0.54] | -0.22 [-0.38, -0.06] | -0.72 [-1.04, -0.39] | +0.04 [-0.40, +0.47] | +1.41 [+1.14, +1.68] |

| Tower fatigue proxy | 8 m/s | 10 m/s | 11.4 m/s | 13 m/s | 16 m/s |
|---|---|---|---|---|---|
| Ridge vs persistence | -0.03 [-1.91, +1.85] | -4.75 [-7.69, -1.81] | -1.56 [-5.25, +2.13] | -7.41 [-8.86, -5.96] | -11.36 [-14.01, -8.70] |
| Boosted trees vs persistence | +0.49 [-1.54, +2.52] | -2.79 [-5.91, +0.33] | +3.07 [-1.68, +7.82] | -1.05 [-4.82, +2.72] | -7.09 [-9.27, -4.91] |
| Oracle vs persistence | -6.41 [-9.34, -3.48] | -16.32 [-19.34, -13.29] | -29.48 [-36.18, -22.78] | -40.72 [-45.18, -36.26] | -49.49 [-59.10, -39.88] |
| Oracle vs baseline | +4.44 [+1.73, +7.15] | -7.99 [-14.86, -1.12] | -22.83 [-33.13, -12.54] | -31.41 [-33.44, -29.37] | -36.97 [-43.84, -30.10] |
| Persistence vs baseline | +11.73 [+7.20, +16.25] | +9.89 [+3.54, +16.24] | +9.10 [+1.81, +16.40] | +16.30 [+9.88, +22.71] | +27.86 [+12.85, +42.88] |

- Near rated wind (10 to 11.4 m/s) the MPC without good preview is **worse than the baseline** on energy.
- Preview helps most near and above rated wind. At 8 m/s the oracle even makes tower fatigue worse than the baseline (+4.4%).
- Learned forecasts help the tower mainly at 13 and 16 m/s. Below that the intervals are wide or include zero.
- The 16 m/s energy gain of all MPCs (1.4% to 1.9%) is **not** only the value of MPC. At 16 m/s the baseline delivers 489.6 kWh in a run, which is 2.1% less than 5 MW for the whole 360 s analysed (500 kWh), and that shortfall is all while its rotor speed is below rated (a reviewer's check on the baseline, not in `results/`). Widening the baseline's Region 2.5 ramp recovered about 0.6 points of the gap in that check, so about a third of the gain comes from one baseline setting I did not tune. I did not test a better-tuned baseline further.

### The learned forecasts are better, but not by enough

![Figure 6: forecast error](results/fig_forecast_error.png)

*Figure 6. Root mean squared error of the interval-mean wind forecast against how far ahead it looks, on the test winds (5 speeds x 8 seeds). Persistence is the mean of the last 4 estimates (2 s).*

Mean squared error against persistence (`results/forecast_error.csv`): ridge is about 44% lower at 0.25 s ahead and about 15% lower at 7.75 s; boosted trees are about 20% and 14% lower. In RMSE, as drawn in Figure 6, that is about 25% and 8% (ridge) and about 10% and 7% (trees). My arithmetic from the MSE table.

- Ridge and boosted trees are almost the same beyond about 1.5 s. A linear predictor is already near the best possible for a Gaussian signal, and the simulated wind is Gaussian. That is a likely reason, which I did not test.
- The bigger limit is the information. The forecasters see only past point-wind estimates. Nothing upwind is measured.
- Forecast error (MSE) is not enough to judge forecasts for control. Boosted trees have almost the same MSE as ridge but drive the pitch and power clearly harder. My guess is that its forecast is jagged across the horizon, because the lead time is an input. I did not test that.

### One example run

![Figure 7: time traces](results/fig_time_traces.png)

*Figure 7. All five controllers on one test wind: 13 m/s mean, seed 2000, the same 420 s wind as in `results/eval_runs.csv`, shown from 100 to 220 s.*

What the figure shows (read by eye):

- The oracle MPC keeps rotor speed within about 1% of rated, power close to 5 MW, and the tower smooth.
- MPC + persistence lets the rotor slow to about 5% below rated three times (near 120, 150 and 180 s).
- MPC + ridge and boosted trees stay within about 3% of rated speed, but their pitch and power are jagged, with power swinging by about 0.2 MW on a 1 to 2 s rhythm for most of the window.
- In the last 15 s the wind falls to about 11.4 m/s (just above rated). The persistence, ridge and boosted-tree MPCs then swing power between about 3.5 and 5.4 MW. That is a weakness of my controller design, shown here instead of hidden in an average.
- The baseline holds rotor speed near rated, but its power sags to about 4.7 MW in the three lulls near 120, 150 and 180 s.

### Overspeed and solver failures

| Controller | Mean of max overspeed (% of rated speed) | Worst run (%) | Solver failures |
|---|---|---|---|
| Baseline | 2.456 | 5.303 | 0 |
| MPC + persistence | 1.661 | 3.207 | 0 |
| MPC + ridge | 0.850 | 1.861 | 0 |
| MPC + boosted trees | 0.817 | 2.261 | 0 |
| MPC + oracle | 0.363 | 0.620 | 0 |

Pooled over all 40 runs per controller, every MPC variant has less overspeed than the baseline. This is not true at every speed (at 8 m/s MPC + persistence is slightly worse than the baseline). The baseline does overspeed below rated wind (up to 3.7% in a worst run at 10 m/s).

Solver status "optimal_inaccurate" was accepted as a solution. The 200 shipped runs did not count how often it happened. A counter (`mpc_inaccurate`) now exists for reruns. In one re-run test cell (10 m/s, seed 2000, five controllers) it was 0.

## Robustness check: two plant constants I could not confirm

Two constants in my model might differ from the NREL 5 MW reference: the torque rate limit (I use 4e4 N m/s on the high-speed shaft, a value whose source I could not verify, and a quoted NREL baseline value is 15,000) and the tower first mode (0.346 Hz in my model; the published value is about 0.32 Hz, which I could not confirm from the report). Stage 5 of `run_all.py` re-runs four controllers on a plant with the torque rate set to 15,000 and, separately, with the tower stiffness changed to give 0.324 Hz. The MPC weights were **not** retuned. Mean wind 11.4 and 16 m/s, seeds 2000 to 2003, change against the baseline (%):

| Plant | Energy: persistence | Energy: ridge | Energy: oracle | Tower: persistence | Tower: ridge | Tower: oracle |
|---|---|---|---|---|---|---|
| Default plant (same runs) | +0.39 [+0.08, +0.70] | +0.35 [-0.02, +0.73] | +1.37 [+1.14, +1.60] | +26.56 [+16.40, +36.72] | +19.36 [+12.91, +25.80] | -27.86 [-44.09, -11.64] |
| Torque rate 15,000 N m/s | +0.38 [+0.05, +0.71] | +0.34 [-0.04, +0.72] | +1.37 [+1.14, +1.59] | +27.13 [+16.79, +37.48] | +19.59 [+12.81, +26.38] | -27.95 [-44.19, -11.72] |
| Tower mode 0.324 Hz | +0.35 [+0.05, +0.65] | +0.33 [-0.02, +0.69] | +1.36 [+1.14, +1.58] | +21.18 [+11.28, +31.07] | +11.85 [+5.05, +18.66] | -29.91 [-46.72, -13.10] |

The conclusions do not change in this small check. A full re-tune and a full rerun with the published constants would still be the right next step.

## The model and the controllers

### Turbine model (`src/windmpc/turbine.py`, `plant.py`)

- NREL 5 MW reference turbine, simplified to **3 dynamic states**: rotor speed, and the first tower fore-aft mode (position and velocity). Torque and pitch are two more states (rate-limited actuators), so the plant has 5 states in total.
- Rotor power and thrust come from the Cp and Ct tables of the ROSCO toolbox (Apache 2.0, copy in `data/nrel5mw/`). Peak Cp in this table is 0.4659 at tip speed ratio 7.5, lower than the 0.482 in the original NREL report. With this table, steady state at 11.4 m/s gives only 4.94 MW (a reviewer's calculation, not in `results/`), so the real rated wind is about 11.5 m/s. The 11.4 m/s bin is where every MPC loses the most energy.
- Rated values: 5 MW electrical, 1.26711 rad/s rotor speed, drivetrain inertia 43.7e6 kg m2 on the low-speed shaft, gear ratio 97, efficiency 0.944, torque rate limit 4e4 N m/s on the high-speed shaft (source not confirmed, see robustness check), pitch rate limit 10 deg/s (ROSCO value; the NREL report uses 8 deg/s from memory).
- Tower first mode: modal mass 4.04e5 kg and stiffness 1.91e6 N/m from the NREL ElastoDyn tower files, which gives 0.346 Hz and 1% damping. The published first fore-aft frequency is about 0.32 Hz. I did not reconcile the difference (see robustness check).

### Baseline (`baseline.py`)

- Simplified and ROSCO-inspired, not the ROSCO code. Torque: K x speed squared in Region 2 (K = 2.1088e6 N m s2/rad2 on the low-speed shaft), a straight ramp from 90% of rated speed to rated torque (Region 2.5), constant power in Region 3. ROSCO describes its Region 2.5 transition differently (PI-driven), and I have no wind estimator, speed filter or tower damper.
- Pitch: gain-scheduled PI on speed error (natural frequency 0.6 rad/s, damping 0.7), integrator clamping.
- It sees only the measured rotor speed. The MPC sees exact rotor speed, tower position, tower velocity, pitch and torque.

### MPC (`mpc.py`)

- One real-time-iteration step every 0.5 s with a horizon of 16 steps (8 s): roll the nonlinear model forward, linearise around that path (analytic Cp slopes), solve one quadratic program with CVXPY and CLARABEL, apply the first move.
- It rewards **aerodynamic** power through a separable concave quadratic model of the Cp spline. The cross term between tip speed ratio and pitch is dropped, so the model is concave by construction and not conservative everywhere. There is no terminal value for rotor kinetic energy. The speed-reference term (`w_speed`) patches the drifting that this caused.
- Penalties: overspeed (weight 3000), tower velocity (`w_tower`), torque and pitch rates, a soft speed reference (`w_speed`) and a soft speed floor. Hard limits: torque, pitch and their rates. Soft limits: the 5 MW cap (exact penalty on the linearised power, so real excursions above 5 MW happen, see Figure 7; no peak-power metric was recorded) and the speed ceiling.
- Chosen weights: `w_tower = 30`, `w_speed = 30`, `w_rate_beta = 0.3` (others in `MPCConfig`).
- The MPC uses a **point forecast only**. A stochastic MPC that uses the forecast uncertainty might use learned forecasts better. I did not try that.
- The MPC's internal model is the plant itself, and the actuator model differs slightly. The MPC assumes a linear ramp over 0.5 s, the plant rate-limits per 0.1 s step. For small moves the plant leads the model by up to about 0.25 s. This may contribute to the power chatter. I did not test it.

### Wind and forecasters (`wind.py`, `forecast.py`)

- Single-point Kaimal turbulence (IEC 61400-1 class B, reference intensity 0.14, length scale 340.2 m), made with a spectral method, then smoothed with a first-order filter with time constant radius / wind speed to mimic averaging over the rotor. That filter is my modelling assumption, not validated against measured data. It lowers the turbulence the controllers see: the standard deviation on the test winds is about 1.2 m/s at 8 m/s and 1.9 m/s at 16 m/s, against about 1.6 and 2.5 m/s before the filter (a reviewer's measurement). Less turbulence also means less to gain from preview.
- The controllers get a wind estimate: the 0.5 s interval mean plus white noise of 0.2 m/s (assumption).
- Forecasters predict the interval-mean wind for the next 16 intervals from the last 24 noisy estimates. Ridge is a linear model on the recent deviations from the mean plus three summary features (level, trend, spread). The boosted trees (scikit-learn `HistGradientBoostingRegressor`) are one model with the lead time as an input. Both are trained on **simulated** winds (24 seeds x 7 mean speeds, 6 to 20 m/s). The test winds only go up to 16 m/s.

### Metrics (`sim.py`)

- **Energy**: electrical energy plus the change in rotor kinetic energy (times the efficiency 0.944), in kWh, so slowing the rotor does not look like free energy.
- **Tower fatigue proxy**: rainflow counting of tower-top position, damage-equivalent sum with Wohler exponent 4, first mode only. A proxy, not a load calculation. I did not test other exponents.
- Overspeed, tower motion, pitch travel, torque travel, power standard deviation, solver failures. The first 60 s of every run are skipped (360 s analysed).

## Experimental protocol

Fixed before the test winds were run (Figure 3). I cannot prove the order: this folder was not under version control while I worked. The files in `results/history_v1/` and the timestamps of the result files are the only trace.

| Set | Winds | Used for |
|---|---|---|
| Training | seeds 100 to 123, mean speeds 6, 8, 10, 12, 14, 17, 20 m/s, 900 s each | Training ridge and boosted trees only |
| Tuning | seeds 1000 to 1002, mean speeds 9, 11.4, 14 m/s, 300 s each | Choosing MPC weights, with the persistence MPC so tuning cannot favour the learned forecasters |
| Test | seeds 2000 to 2007, mean speeds 8, 10, 11.4, 13, 16 m/s, 420 s each | Everything in the Results section |

The weight rule (`choose_weights` in `experiments.py`): keep settings with at least +0.5% energy against the baseline and overspeed at most 0.1 percentage points above the baseline's; among them take the lowest tower fatigue proxy; if none qualifies, take the highest energy gain. **No setting qualified.** Every setting failed both tests (best energy gain 0.24%, overspeed excess at least 0.26 points; `results/tuning_summary.csv`, Figure 8), so the fallback chose the highest energy gain (`w_tower = 30`, `w_speed = 30`).

![Figure 8: weight tuning](results/fig_tuning_tradeoff.png)

*Figure 8. Each dot is one weight setting on the tuning winds (MPC + persistence against the baseline). The four settings with a tower weight of 300 lose 2.8% to 5.6% energy.*

### What went wrong on the way (kept on purpose)

1. **First rule was broken.** My first tuning rule required overspeed no larger than the baseline's. A strict zero tolerance was impossible, so I allowed 0.1 percentage points. This was done on tuning data only, before any test wind ran.
2. **The tuning grid has an oracle ancestry.** The first tuning (files in `results/history_v1/`) used the **oracle** MPC on 6 weight settings and chose `w_tower = 30`, `w_rate_beta = 0.3`. The final tuning used the persistence MPC but kept `w_rate_beta = 0.3` fixed and only searched `w_tower` in {30, 300} and the new `w_speed`. So the starting point carried over from oracle tuning. If anything this favours the oracle, not the learned forecasters. 14 weight settings were tried in total (6 + 8).
3. **A smoke test exposed hunting.** A short test with the first MPC showed that, without accurate wind information, rotor speed drifted and oscillated, and the tower fatigue proxy was 40 to 70% worse than the baseline's (I did not keep that output). The oracle did not show it. Comparing forecasters on that controller would have measured the drift, not forecast quality. So I added the soft speed reference (`w_speed`) and moved tuning to the persistence MPC. This happened after I had seen oracle results on the tuning winds, before the final test winds were simulated. The smoke test (`--quick`) used test seeds 2000 and 2001, which are also in the final test set.
4. **A hung job.** A first full run hung (a known problem when forking processes after OpenMP is used). I switched to the `spawn` start method and added per-run checkpointing.
5. **Test set size.** For compute time I reduced the planned test set (6 speeds x 10 seeds, 480 s) to 5 speeds x 8 seeds, 420 s. This was decided before any test run.
6. **Statistics corrected after review.** My first intervals were bootstrap intervals that resampled seeds separately at each wind speed. A reviewer pointed out that seeds are shared across speeds, which made the intervals too narrow. They are now t intervals over per-seed numbers. Two results that looked significant before (ridge and boosted trees against persistence on energy) now include zero.

## Limitations (read this before relying on the numbers)

- **Simplified plant.** 3 dynamic states plus two actuators. No blade flexibility, drivetrain torsion, yaw, shear, wakes or floating platform. A full OpenFAST study could change the ranking.
- **No model mismatch and perfect state feedback.** The MPC's model is the simulated plant. It gets exact rotor speed, tower position and velocity, pitch and torque. The baseline only sees rotor speed. This favours the MPC, and the oracle most of all.
- **Simulated Gaussian wind at one point.** Real wind has gusts, non-Gaussian changes, shear and direction change. A learned forecaster might do better or worse on real data. No measured wind was used. Learned forecasters are trained and tested on the same simulator with the same noise.
- **The oracle is not a real sensor.** It sees the exact future interval-mean wind with no noise. A lidar gives a noisy, partial preview, and this repo does not model one. The oracle numbers are an upper limit for this MPC and these weights, not a prediction.
- **The wind estimate noise (0.2 m/s) is an assumption.** Real estimates are noisier and can be biased.
- **The baseline is my simplified re-implementation, not ROSCO**, and I did not tune it further. At 16 m/s part of the MPC gain is a baseline weakness (see above).
- **The MPC is not thoroughly tuned.** 14 weight settings in total, on 3 wind speeds and 3 seeds, no setting met the energy target, and the tower trade-off was not explored. Power chatter and speed wandering are still visible in Figure 7.
- **The fatigue number is a proxy** on tower-top position only. No blade or drivetrain loads.
- **Small test set.** 8 seeds x 5 speeds, 420 s per run (360 s analysed), not the usual 600 s. Wind speeds above 16 m/s were not tested. The intervals cover wind-seed variation only and there is no correction for the many comparisons made.
- **Two plant constants are unconfirmed** (torque rate, tower frequency). A small robustness check is above. No full rerun with the published values was done.
- **Not real-time code.** About 20 to 40 ms per control step in Python on my machine (not recorded in `results/`). That says nothing about a turbine controller.
- **Environment.** Results were produced on Linux with Python 3.13 and the versions in `requirements-lock.txt`. Windows is expected to work (spawn start method, `run_all.ps1`) but I have not run it there. A rerun may differ from the shipped numbers in the last digits.

## Reproduce

Needs Python. Tested with 3.13. 3.11 and newer should work; I have not tried older versions. In Visual Studio Code on Windows: File > Open Folder, choose this folder, Terminal > New Terminal, then:

```powershell
.\run_all.ps1 -Quick     # smoke test, a few minutes, writes to results_quick\
.\run_all.ps1            # the full study, 30 to 60 minutes on 2 cores, writes to results_rerun\
.\run_all.ps1 -Jobs 4    # more parallel workers
```

The full run writes to `results_rerun\`, so the shipped `results\` stay untouched and you can compare the two. If PowerShell blocks the script, run `Set-ExecutionPolicy -Scope Process Bypass` first. On Linux or macOS use `./run_all.sh` (and `./run_all.sh --quick`, `JOBS=4 ./run_all.sh`). By hand:

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest -q
.venv\Scripts\python scripts\run_all.py --results results_rerun
```

`scripts/run_all.py` flags: `--quick` (small test, always writes to `results_quick`), `--jobs N`, `--results DIR`, and `--force` (redo every stage and delete the resume files; without it a stage whose output file exists is skipped, with a message saying so). An interrupted evaluation resumes from `*_checkpoint.jsonl`.

The tests (31, about 15 seconds without other load) check, among other things: the Cp table and rated power; the ROSCO torque constant; the tower frequency lies in the published range; first and second power derivatives and the aerodynamic derivatives against finite differences; the baseline holding steady state; actuator limits in the plant and in the commands the MPC itself issues; energy balance; rainflow counting against the ASTM E1049 example; learned forecasters against persistence on held-out seeds; the weight-choosing rule and the interval function on synthetic data; and resuming a run from a checkpoint with a cut last line. They do not run the full study, the figures, or the PowerShell script.

## Repository layout

```
README.md, LICENSE, NOTICE
run_all.ps1, run_all.sh     set up, test, run
requirements.txt            loose versions used by the wrappers
requirements-lock.txt       exact versions behind the shipped results
pyproject.toml
src/windmpc/turbine.py      turbine constants, Cp/Ct spline, aerodynamic derivatives
src/windmpc/plant.py        plant, RK4 step, rate-limited actuators
src/windmpc/baseline.py     simplified ROSCO-inspired baseline controller
src/windmpc/mpc.py          linear time-varying MPC (CVXPY)
src/windmpc/wind.py         Kaimal wind, rotor-averaging filter
src/windmpc/forecast.py     oracle, persistence, ridge, boosted-tree forecasters
src/windmpc/sim.py          closed-loop simulation, metrics, rainflow
src/windmpc/experiments.py  protocol: training, tuning rule, intervals, parallel runner
src/windmpc/report.py       figures
scripts/run_all.py          the whole pipeline (5 stages)
tests/                      31 tests
docs/                       methodology diagrams (Figures 1 to 3), docs/qa_reports/ the three review reports
results/                    outputs of the shipped run; results/history_v1/ is the discarded first tuning
data/nrel5mw/               ROSCO Cp/Ct table and licence
```

## How this repository was made

This project was developed with the assistance of AI tools and the references cited below. AI was used as a supporting resource during development, research, and implementation. However, the technical decisions, questions, analysis, and interpretation of results are my own and remain my responsibility to explain and defend. The code is intended to be transparent, readable, reproducible, and independently verifiable rather than blindly trusted. I take ownership of understanding the implementation, validating its outputs, and justifying the conclusions drawn from it.

## References

- Jonkman, J., Butterfield, S., Musial, W., Scott, G. (2009). *Definition of a 5-MW Reference Wind Turbine for Offshore System Development*. NREL/TP-500-38060. National Renewable Energy Laboratory, Golden, CO. https://doi.org/10.2172/947422
- Abbas, N. J., Zalkind, D. S., Pao, L., Wright, A. (2022). A reference open-source controller for fixed and floating offshore wind turbines. *Wind Energy Science* 7, 53-73. https://doi.org/10.5194/wes-7-53-2022 (ROSCO, source of the Cp/Ct table).
- Schlipf, D., Schlipf, D. J., Kühn, M. (2013). Nonlinear model predictive control of wind turbines using LIDAR. *Wind Energy* 16(7), 1107-1129. https://doi.org/10.1002/we.1533
- Diehl, M., Bock, H. G., Schlöder, J. P. (2005). A real-time iteration scheme for nonlinear optimization in optimal feedback control. *SIAM Journal on Control and Optimization* 43(5), 1714-1736. https://doi.org/10.1137/S0363012902400713 (one Newton-type iteration per sampling instant; I use the idea, not the full scheme).
- IEC 61400-1, Wind turbines, Part 1: Design requirements (Kaimal spectrum and class B turbulence intensity; edition 3 or later).
- ASTM E1049-85 (reapproved 2017), Standard Practices for Cycle Counting in Fatigue Analysis (rainflow counting).

## Licence

Code: MIT (`LICENSE`). The Cp/Ct table is from ROSCO under Apache 2.0 (`NOTICE`, `data/nrel5mw/LICENSE-ROSCO-Apache-2.0`).
