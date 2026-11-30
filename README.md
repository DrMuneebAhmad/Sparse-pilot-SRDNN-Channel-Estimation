# Sparse-Pilot Channel Estimation with Super-Resolution and Denoising

A MATLAB and Python demonstration of sparse-pilot channel estimation with super-resolution (SR) and denoising networks (DnN), inspired by Ahmad et al., *Computer Networks* (2023).

The repository illustrates the paper's channel-image idea. Noisy pilot estimates are expanded to a full time–frequency image, a learned reconstruction stage refines that image, and a second learned stage reduces the remaining error.

It contains **two models**:

| Model | Framework | Parameters | Where |
|---|---|---:|---|
| **Compact SRDnN** (original) | NumPy / base MATLAB, weights embedded as source arrays | 1,898 | `srdnn_demo.py`, `srdnn_channel_demo.m` |
| **Improved SRDnN** (new) | PyTorch | 76,644 | `train_srdnn_improved.py`, `evaluate_improved.py` |

On the same 2,000 held-out channel grids, the improved model is **1.0–1.4 dB better** than the compact model at every pilot SNR (21–28% lower MSE). Its gap to the exact-statistics LMMSE bound narrows from 1.2–2.2 dB to 0.17–0.73 dB.

## Connection to the published paper

**M. Ahmad, T. Shakeel, and S. Y. Shin**, “Image super resolution based channel estimation for future wireless communication,” *Computer Networks*, vol. 237, article 110057, 2023. DOI: [10.1016/j.comnet.2023.110057](https://doi.org/10.1016/j.comnet.2023.110057).

Both models follow the paper's main idea: the complex time–frequency channel response is treated as an image estimated from sparse pilots, followed by learned reconstruction and denoising. Both learned stages are trained sequentially against clean simulated channels.

This is a **paper-inspired concept demonstration** written and trained from scratch. It is not the original implementation, and it does not reproduce the paper's numbers. The channel settings, grid, network architectures, and SNR conditioning are choices made for this repository. The experiment isolates one effective scalar channel link. The paper's full massive-MIMO/NOMA system, beamforming, waveform comparison, SIC, and symbol-error evaluation are outside this demo.

| Paper concept | Demonstration |
|---|---|
| Channel response represented as an image | A 33×17 complex time–frequency channel grid |
| Sparse pilot observations | A 9×5 lattice of noisy LS estimates |
| Super-resolution reconstruction | Bilinear expansion followed by a learned SR network (compact CNN, or SRCNN in the improved model) |
| Denoising after reconstruction | A separately trained residual CNN applied to the SR output (DnCNN-style in the improved model) |
| Supervised channel estimation | Clean simulated channel values provide continuous regression targets |
| Classical reference estimators | Bilinear LS and exact-statistics LMMSE |

## Files

| File | Purpose |
|---|---|
| `srdnn_channel_demo.m` | MATLAB: channel generation, pilots, compact model estimation, NMSE evaluation |
| `plot_srdnn_results.m` | MATLAB plots and editable `.fig` output |
| `srdnn_model.m` | Compact model weights and configuration as MATLAB source arrays |
| `srdnn_demo.py` | Python evaluation and plots for the compact model |
| `train_srdnn.py` | Channel generator, interpolation, and NumPy training of the compact model |
| `srdnn_weights.py` | Compact model weights and configuration as Python source arrays |
| `train_srdnn_improved.py` | **New.** PyTorch definition and three-stage training of the improved SRDnN |
| `evaluate_improved.py` | **New.** Evaluates compact and improved models side by side on the same test set |
| `plot_improved.py` | **New.** NMSE comparison, reconstruction example, and training-curve figures |
| `models/improved_srdnn.pt` | **New.** Trained improved-model weights and training log |
| `models/sr_stage.pt` | **New.** SR-stage checkpoint used to start DnN training |
| `results_improved/` | **New.** CSV, NPZ, and PNG/PDF results of the improved evaluation |

## Quick start

### Compact model — Python

```bash
python -m pip install numpy scipy matplotlib
python srdnn_demo.py                          # 2,000 test grids -> results_python/
python srdnn_demo.py --frames 100 --no-plots  # quick check
```

### Compact model — MATLAB

```matlab
out = srdnn_channel_demo;               % 2,000 test grids, figures in results/
out = srdnn_channel_demo(100, false);   % quick check, no figures
```

Evaluation uses base MATLAB only; no toolboxes are needed. The MATLAB-compatible code was run in GNU Octave 9.4.0; native MATLAB was not tested. MATLAB/Octave and NumPy draw different random samples from the same seed, so their test sets differ slightly. The improved model is currently Python-only.

### Improved model — Python / PyTorch

```bash
python -m pip install numpy scipy matplotlib torch
python evaluate_improved.py                   # uses models/improved_srdnn.pt -> results_improved/
python plot_improved.py results_improved      # figures
```

To retrain from scratch (≈15–20 minutes on 2 CPU cores):

```bash
python train_srdnn_improved.py 4000 3000 1500   # SR steps, DnN steps, joint fine-tune steps
```

The improved results were produced with Python 3.13, NumPy 2.5.3, SciPy 1.18.1, Matplotlib 3.11.2, and PyTorch 2.15.0 (CPU).

## Simulation settings (shared by both models)

| Setting | Value |
|---|---|
| Simulated link | One effective scalar, frequency-selective Rayleigh link |
| Channel image | 33 subcarriers × 17 time indices |
| Frequency-response reference length | 64 samples |
| Number of channel taps | 4 |
| Tap delays | `[0, 1, 3, 6]` samples |
| Relative tap powers | `[0, -3, -6, -9]` dB, normalized to unit total power |
| Temporal tap model | Stationary proper complex Gaussian AR(1) |
| Temporal correlation coefficient | 0.97 |
| Pilot subcarriers, MATLAB indexing | `1:4:33` |
| Pilot time indices, MATLAB indexing | `1:4:17` |
| Pilot count and fraction | 45 of 561 grid points; 8.0214% |
| Pilot symbol | 1 |
| Pilot SNR | `[0, 5, 10, 15, 20, 25]` dB |
| Observation noise | Independent proper complex Gaussian |
| Complex noise variance | `10^(-pilot_SNR_dB/10)` |
| Population mean channel power | 1 |
| Held-out test set | 2,000 independent channel grids, seed 31003 |

These are discrete simulation settings. No physical speed, carrier frequency, standardized propagation profile, or measured deployment is claimed.

The channel is generated as

$$
H[f,t]=\sum_{\ell=1}^{4}g_\ell[t]\exp\left(-j\frac{2\pi f d_\ell}{64}\right),
\qquad f=0,\ldots,32.
$$

For normalized tap power $p_\ell$ and $\rho=0.97$,

$$
g_\ell[0]\sim\mathcal{CN}(0,p_\ell),\qquad
g_\ell[t]=\rho g_\ell[t-1]+\sqrt{1-\rho^2}\,w_\ell[t],
\quad w_\ell[t]\sim\mathcal{CN}(0,p_\ell).
$$

Initial states and innovations are independent across taps and channel grids. Multipath delays give frequency correlation, and the AR process gives temporal correlation.

## Data and regression labels

All data are synthetic, drawn from the channel law above. No measured dataset, external image dataset, original-paper dataset, or original-paper weights are used.

At pilot positions the simulator produces

$$
Y_p=H_pX_p+N_p,\qquad X_p=1,\qquad Z_p=Y_p/X_p=H_p+N_p.
$$

The 45 noisy pilot estimates are bilinearly expanded to all 561 grid positions, giving the input image $X$. Boundary pilots are included, so no extrapolation is needed. The clean channel $H$ is the regression target; it is used for training labels and test-error calculation only, never as an estimator input. Both models also receive the known pilot SNR as side information.

| Stage | Input | Learns | Output |
|---|---|---|---|
| Super-resolution | Expanded pilot image $X$ (+ SNR in the improved model) | correction $H-X$ | $A=X+f_{\mathrm{SR}}(X)$ |
| Denoising | SR output $A$ + SNR | correction $H-A$ | $\widehat H=A+f_{\mathrm{DnN}}(A,\mathrm{SNR})$ |

The interpolation performs the resolution increase; the SR network learns a correction to the interpolated values. Bilinear interpolation assumes local linear variation, while the true channel has complex-exponential frequency structure and correlated time evolution. Learning can reduce the interpolation error, but it does not create new observations.

## Compact SRDnN (original model)

Each stage is a three-layer residual CNN implemented as patch extraction and matrix multiplication, so it runs in base MATLAB and NumPy:

| Operation | SR stage | Denoising stage |
|---|---|---|
| Local input | 5×5 patch: 25 real values | 5×5 patch plus one SNR feature: 26 values |
| First convolution | 24 features, ReLU | 24 features, ReLU |
| Second convolution | 12 features, 1×1, ReLU | 12 features, 1×1, ReLU |
| Reconstruction convolution | One scalar correction, 1×1 | One scalar correction, 1×1 |
| Skip connection | Add correction to input | Add correction to SR image |
| Trainable parameters | 937 | 961 |

Real and imaginary parts are processed **separately** with shared weights. Training: SR at 25 dB only (6,000 Adam updates), DnN at 0–25 dB (8,000 updates), 16 grids from a fixed pool of 6,000 per update, 1,024 sampled pixels per update. Retrain with `python train_srdnn.py`; the result is written to `models/compact_srdnn_weights.mat` and can be evaluated with `--weights` (Python) or the fourth argument of `srdnn_channel_demo` (MATLAB).

## Improved SRDnN (new model)

### Limitations of the compact model that motivated the changes

1. **SR stage trained only at 25 dB.** At 0–10 dB it is worse than plain bilinear interpolation because it amplifies noise it never saw in training.
2. **5×5 receptive field.** With a pilot spacing of 4, each output sees only about two pilots per axis, while the channel is correlated across the whole 17-symbol grid.
3. **Real and imaginary parts processed independently**, so their joint structure is not used.
4. **Very small capacity (1,898 parameters) and a fixed 6,000-grid training pool.**

### What changed

| | Compact SRDnN | Improved SRDnN |
|---|---|---|
| Input | Re and Im separately | Joint 2-channel Re+Im image plus an SNR map (3 input channels) |
| SR network | One 5×5 layer → 1×1 → 1×1, 24/12 features | **SRCNN**: 9×9 → 1×1 → 5×5, 64/32 features (receptive field 13×13) |
| Denoising network | Same as SR plus an SNR bias | **DnCNN-style**: 8 conv 3×3 layers, 32 features, BatchNorm, residual learning |
| SR training SNR | 25 dB only | Uniform 0–25 dB |
| Training data | Fixed pool of 6,000 grids | Fresh synthetic channels every step |
| Training schedule | SR → DnN | SR → DnN (SR frozen) → joint end-to-end fine-tune |
| Border handling | Replicate edges | Replicate edges |
| Parameters | 1,898 | 76,644 (SR 19,298 + DnN 57,346) |

### Training settings

| Setting | Value |
|---|---|
| Batch | 64 fresh complex channel grids per step |
| Training SNR | Uniform 0–25 dB per grid, both stages |
| Loss | MSE between estimated and true channel (Re and Im) |
| Optimizer | Adam, cosine learning-rate decay to 2% of the initial value |
| Stage 1: SR | 4,000 steps, learning rate 1e-3 |
| Stage 2: DnN (SR frozen) | 3,000 steps, learning rate 1e-3 |
| Stage 3: joint fine-tune | 1,500 steps, learning rate 2e-4 |
| Validation | 600 grids (channel seed 31002), SNR 0–25 dB, every 250 steps; best checkpoint kept |
| Seeds | Training stream 41001, PyTorch 41000, validation noise 41002; test seed 31003 is never used in training |

The DnN uses BatchNorm and Kaiming initialization, as in DnCNN. A first attempt without them produced a "dead" denoiser that output the same constant correction at every SNR. The supplied `models/improved_srdnn.pt` was trained by reusing the SR stage from that first run (`models/sr_stage.pt`) and retraining the DnN and joint stages: `python train_srdnn_improved.py 0 3000 1500 1`. A from-scratch run of the command in *Quick start* follows the same recipe; its last digits may differ.

## Baselines and error calculation

Every estimator sees the same pilot measurements. All SNR points reuse the same test channels and unit-noise samples, with the noise scaled to the requested variance.

- **Bilinear LS:** interpolate the noisy pilot LS estimates.
- **SR only / SR + DnN:** apply the first, or both, learned stages (compact or improved).
- **Known-covariance LMMSE:** uses the exact channel covariance and noise variance of this simulation.

With covariance $R=R_t\otimes R_f$ (subcarrier index varying fastest), the LMMSE estimator is

$$
\widehat h_{\mathrm{LMMSE}}=R_{hp}(R_{pp}+\sigma_n^2I)^{-1}z_p.
$$

For this Gaussian channel and Gaussian noise it is the conditional mean and minimizes ensemble MSE, so it is a **lower bound** that no learned model is expected to beat. Its theoretical MSE per grid point is

$$
\frac{\operatorname{tr}(R)-\operatorname{tr}\left[R_{hp}(R_{pp}+\sigma_n^2I)^{-1}R_{ph}\right]}{561}.
$$

The reported ensemble NMSE is

$$
\mathrm{NMSE}=\frac{\sum_n\|\widehat H_n-H_n\|_F^2}{\sum_n\|H_n\|_F^2},\qquad
\mathrm{NMSE}_{\mathrm{dB}}=10\log_{10}(\mathrm{NMSE}).
$$

Errors include all grid points, pilots included, and both real and imaginary parts. Lower (more negative) is better. Standard errors are computed across independent test frames and condition on the trained model; they do not measure variation across training runs.

## Results

All values are NMSE in dB on the same 2,000 held-out grids (NumPy test seed 31003). Each estimate has a standard error of about 0.06 dB or less.

| Pilot SNR | Bilinear LS | Compact SR only | Compact SR + DnN | Improved SR only | **Improved SR + DnN** | Known-cov. LMMSE |
|---:|---:|---:|---:|---:|---:|---:|
| 0 dB | −2.640 | −2.286 | −5.586 | −6.609 | **−7.021** | −7.746 |
| 5 dB | −6.845 | −6.556 | −8.303 | −9.267 | **−9.589** | −10.253 |
| 10 dB | −10.002 | −9.887 | −10.520 | −11.518 | **−11.700** | −12.261 |
| 15 dB | −11.793 | −11.878 | −12.060 | −13.048 | **−13.109** | −13.516 |
| 20 dB | −12.559 | −12.763 | −12.843 | −13.859 | **−13.861** | −14.111 |
| 25 dB | −12.832 | −13.086 | −13.140 | −14.171 | **−14.173** | −14.338 |

| Pilot SNR | Improved vs compact SR + DnN | MSE reduction | Remaining gap to LMMSE |
|---:|---:|---:|---:|
| 0 dB | 1.43 dB | 28.1% | 0.73 dB |
| 5 dB | 1.29 dB | 25.6% | 0.66 dB |
| 10 dB | 1.18 dB | 23.8% | 0.56 dB |
| 15 dB | 1.05 dB | 21.5% | 0.41 dB |
| 20 dB | 1.02 dB | 20.9% | 0.25 dB |
| 25 dB | 1.03 dB | 21.2% | 0.17 dB |

Observations:

- Most of the gain comes from the SR stage. Training it over the full SNR range, with an SNR input, a larger receptive field, and joint Re/Im processing, removes the low-SNR noise amplification of the compact SR stage.
- The DnN stage adds 0.41 dB at 0 dB, 0.32 dB at 5 dB, and 0.18 dB at 10 dB, and almost nothing above 15 dB, where the remaining error is reconstruction-limited rather than noise-limited.
- Relative to bilinear interpolation, the improved cascade reduces MSE by 32.4% at 10 dB and 25.9% at 20 dB (compact cascade: 11% and 6%).

![Reconstruction example at 10 dB](results_improved/reconstruction_example.png)

*First test frame at 10 dB pilot SNR (real part). Frame NMSE: bilinear −14.13 dB, compact SR + DnN −15.17 dB, improved SR + DnN −16.31 dB, LMMSE −16.94 dB. The ensemble NMSE above is the performance measure; this frame is illustrative.*

### Compact-model reference results in GNU Octave

These values come from the earlier 2,000-frame Octave evaluation of the embedded compact weights. Octave draws a different test set from the NumPy one above, so the values differ in the second decimal.

| Pilot SNR | Bilinear LS | Compact SR only | Compact SR + DnN | Known-covariance LMMSE |
|---:|---:|---:|---:|---:|
| 0 dB | −2.659 dB | −2.301 dB | −5.621 dB | −7.819 dB |
| 5 dB | −6.878 dB | −6.582 dB | −8.347 dB | −10.324 dB |
| 10 dB | −10.056 dB | −9.932 dB | −10.575 dB | −12.336 dB |
| 15 dB | −11.868 dB | −11.942 dB | −12.126 dB | −13.591 dB |
| 20 dB | −12.643 dB | −12.838 dB | −12.918 dB | −14.185 dB |
| 25 dB | −12.919 dB | −13.165 dB | −13.219 dB | −14.411 dB |

The compact implementation was checked against independently implemented SciPy spatial correlations on shared fixtures, with a maximum absolute complex difference of about $4.4\times10^{-14}$.

## Limitations

- All results are for this controlled synthetic channel distribution, grid, and pilot layout. Changing them requires retraining; generalization to other channels is not shown.
- Both models assume the pilot SNR is known.
- The exact-statistics LMMSE remains better at every SNR. The learned models are useful when the channel statistics are unknown or mismatched, which this demo does not test.
- Uncertainty across training runs is not measured; results are for one trained model each.
- The improved model has no MATLAB inference code yet.

## Conclusion

A learned reconstruction-and-denoising cascade improves sparse-pilot channel estimates over bilinear interpolation on held-out synthetic channels. Following the paper's SRDnN structure more closely — SRCNN-style super-resolution, DnCNN-style denoising, joint Re/Im processing, and training across the full SNR range — gains a further 1.0–1.4 dB and brings the estimator within 0.2–0.7 dB of the optimal known-statistics LMMSE. These are results of this demonstration, not the published paper's reported gains.
