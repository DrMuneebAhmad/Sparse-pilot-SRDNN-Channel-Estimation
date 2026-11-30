# Sparse-Pilot Channel Estimation with Super-Resolution and Denoising

A MATLAB and Python demonstration of sparse-pilot channel estimation using compact super-resolution and denoising networks, inspired by Ahmad et al., *Computer Networks* (2023).

The repository illustrates the paper's central channel-image concept with a newly trained, small model: expand noisy pilot estimates to a complete time–frequency image, refine that image using a learned reconstruction stage, and apply a second learned stage to reduce estimation error. The code includes fixed trained weights as source arrays, so evaluation runs without downloading a dataset, loading a separate model file, or retraining.

## Connection to the published paper

**M. Ahmad, T. Shakeel, and S. Y. Shin**, “Image super resolution based channel estimation for future wireless communication,” *Computer Networks*, vol. 237, article 110057, 2023. DOI: [10.1016/j.comnet.2023.110057](https://doi.org/10.1016/j.comnet.2023.110057).

The connection is the treatment of a complex time–frequency channel response as an image estimated from sparse pilots, followed by learned reconstruction and denoising. Real and imaginary values are processed separately, and the two stages are trained sequentially against clean simulated channels.

This is a **paper-inspired concept demonstration**, using newly written code and newly trained weights. It is not the original MATLAB implementation or a numerical reproduction of the paper. The channel settings, grid, compact CNN architecture, residual connections, and SNR-conditioned denoiser are specified choices for this repository. The experiment isolates one effective scalar channel link; the paper's complete massive-MIMO/NOMA system, beamforming, waveform comparison, SIC, and symbol-error evaluation are outside this demo.

| Paper concept | Demonstration |
|---|---|
| Channel response represented as an image | A 33×17 complex time–frequency channel grid |
| Sparse pilot observations | A 9×5 lattice of noisy LS estimates |
| Super-resolution reconstruction | Bilinear expansion followed by a learned spatial correction |
| Denoising after reconstruction | A separately trained residual CNN applied to the SR output |
| Supervised channel estimation | Clean simulated channel values provide continuous regression targets |
| Classical reference estimators | Bilinear LS and exact-statistics LMMSE |

The public author preprint was also consulted: [author-posted record](https://ssrn.com/abstract=4378338). Equation numbering and exposition may differ between that version and the publisher version.

## Files

| File | Purpose |
|---|---|
| `srdnn_channel_demo.m` | MATLAB channel generation, pilot observations, estimation, and NMSE evaluation |
| `plot_srdnn_results.m` | MATLAB plots and editable `.fig` output |
| `srdnn_model.m` | Fixed trained weights and configuration as MATLAB source arrays |
| `srdnn_demo.py` | Python evaluation and plotting |
| `train_srdnn.py` | Synthetic training data, regression labels, and two-stage NumPy training |
| `srdnn_weights.py` | The same fixed trained weights and configuration as Python source arrays |
| `README.md` | Settings, equations, data provenance, training, interpretation, and paper connection |

The download contains only these source files and this README. Result files, figures, and optional retrained weights are created when the programs run.

## Run in MATLAB

Set this folder as the MATLAB current folder and run:

```matlab
out = srdnn_channel_demo;
```

The default evaluates 2,000 new channel grids at six pilot SNR values and creates two figures. It saves CSV/MAT numerical results and PNG/PDF/FIG plots in `results`.

For a shorter numerical check without figures:

```matlab
out = srdnn_channel_demo(100, false);
```

To select an output folder:

```matlab
out = srdnn_channel_demo(2000, true, 'my_results');
```

Evaluation and network inference use base MATLAB; no Deep Learning, Communications, or Image Processing Toolbox is required. Training is provided in Python. The numerical MATLAB-compatible program was executed using GNU Octave 9.4.0; native MATLAB execution and MATLAB figure rendering were not tested. MATLAB and Octave can produce different random samples from the same seed, so the exact table below refers to the recorded Octave run.

## Run in Python

Python 3.12 was used, with these package versions:

```bash
python -m pip install numpy==2.3.5 scipy==1.17.0 matplotlib==3.10.8
python srdnn_demo.py
```

The default evaluates 2,000 new channel grids and writes numerical results and both figures to `results_python`.

```bash
python srdnn_demo.py --frames 100 --no-plots
python srdnn_demo.py --frames 2000 --out my_python_results
```

The two languages use the same channel distribution, estimators, and embedded learned parameters. Their random generators differ, so independently generated test results need not be identical. Network outputs agree to numerical precision when both languages receive identical channel/noise fixtures.

## Simulation settings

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
| Main held-out test size | 2,000 independent channel grids |
| Test seed | 31003; NumPy and MATLAB/Octave use different generators |

These are discrete simulation settings. No physical speed, carrier frequency, standardized propagation profile, or deployment measurement is claimed.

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

The initial state and innovations are independent across taps and channel grids. This gives frequency correlation from the multipath delays and temporal correlation from the AR process.

## How data and regression labels are made

All data are generated synthetically from the stated channel law. No measured dataset, external image dataset, original-paper dataset, or original-paper weights are used.

For each channel grid, the simulator knows its clean channel $H$. At pilot positions it produces

$$
Y_p=H_pX_p+N_p,\qquad X_p=1,\qquad Z_p=Y_p/X_p=H_p+N_p.
$$

The continuous clean channel values are the supervision. There are no classification labels such as “good channel” and “bad channel.” Real and imaginary targets are processed separately using the same real-valued network weights.

The input image $X$ is obtained by bilinearly expanding the 45 noisy pilot estimates to all 561 grid positions. Boundary pilot positions are included, so this expansion does not extrapolate beyond the pilot lattice.

| Training stage | Input | Regression target for the predicted correction | Final stage output |
|---|---|---|---|
| Super-resolution | Expanded pilot image $X$ | $H-X$ | $A=X+f_{\mathrm{SR}}(X)$ |
| Denoising | Frozen SR output $A$, plus known pilot SNR | $H-A$ | $\widehat H=A+f_{\mathrm{DnN}}(A,\mathrm{SNR})$ |

The optimizer minimizes squared error between predicted and true corrections. Because the input is added back, this is equivalent to minimizing the final reconstructed channel error for the sampled training pixels. The clean channel is used for training labels and for test-error calculation; it is never supplied as an estimator input during testing. The denoiser does receive the known simulation SNR, an explicit side-information assumption.

| Split | Independent complex channel grids | Role |
|---|---:|---|
| Training | 6,000 | Fit network parameters |
| Validation | 240 | Select the best checkpoint |
| Main evaluation | 2,000 | Report held-out estimation performance |

Training and validation use separate channel seeds, 31001 and 31002. The stage-specific random generators use 32001 and 32002 for initialization, sampling, and noise. Each update selects training grids and generates fresh pilot noise. The split is made at the whole-channel-grid level, before extracting patches, so patches of a test grid do not enter training. The test set does not select checkpoints.

## Where super-resolution happens

In `srdnn_channel_demo.m`, the pilot lattice is expanded by `upsample`, and the result is passed to **`super_resolution_stage`**. In `srdnn_demo.py`, the corresponding operations are `interpolate` and **`super_resolution_stage`**.

The expansion increases the image size from 9×5 measurements to a 33×17 grid. The learned SR stage then refines that expanded image using 5×5 spatial neighborhoods. The resolution increase itself is performed by interpolation; the CNN learns a correction to the interpolated values. This makes the distinction between deterministic expansion and learned reconstruction explicit.

Bilinear interpolation assumes local linear variation. A multipath channel's frequency response contains complex exponential structure, and its time evolution is correlated. Training can teach a local reconstruction rule that reduces errors left by the fixed interpolation rule. It does not create new independent observations or guarantee recovery of arbitrary unobserved channel details.

## Where denoising happens

Both evaluation files next call **`denoising_stage`** on the SR output. This second network is trained after the SR network has been frozen, so it learns to correct the errors present at that particular stage. It also receives `pilot_SNR_dB/25` as a constant conditioning feature.

Interpolation propagates pilot noise into neighboring grid points. A reconstruction network trained at high SNR can also amplify noise when used at lower SNR. The denoiser learns how spatially related channel values and the stated noise level can help reduce the total reconstruction error. Its target corrects both noise-related errors and remaining reconstruction errors; it is not restricted to removing independent white noise.

The clean channel and its noise component are not available to the denoiser during inference. It predicts its correction from the SR image and known SNR alone.

## Network architecture and training

Each stage is a three-layer residual CNN represented by patch extraction and ordinary matrix multiplications:

| Operation | SR stage | Denoising stage |
|---|---|---|
| Local input | 5×5 patch: 25 real values | 5×5 patch plus one SNR feature: 26 values |
| First convolution | 24 features, ReLU | 24 features, ReLU |
| Second convolution | 12 features, 1×1, ReLU | 12 features, 1×1, ReLU |
| Reconstruction convolution | One scalar correction, 1×1 | One scalar correction, 1×1 |
| Skip connection | Add correction to input image | Add correction to SR image |
| Border handling | Replicate edge values | Replicate edge values |
| Trainable parameters | 937 | 961 |

Weights are shared across image positions and between real and imaginary processing. The denoiser's SNR feature acts as a noise-level-dependent first-layer bias. No batch normalization is used. The total model has 1,898 learned parameters.

| Training setting | Value |
|---|---|
| SR training SNR | 25 dB |
| Denoiser training SNR | Uniformly sampled from 0 to 25 dB |
| SR/DnN optimizer updates | 6,000 / 8,000 |
| Complex training grids selected per update | 16 |
| Real/imaginary pixel patches sampled per update | 1,024 |
| Loss | Mean squared correction error |
| Optimizer | Handwritten Adam in NumPy |
| Initial learning rate | 0.001 |
| Learning-rate change | Multiply by 0.35 after 75% of updates |
| Adam moments and epsilon | 0.9, 0.999, and $10^{-8}$ |
| Validation frequency | Every 400 updates, plus the first update |
| Checkpoint criterion | Lowest validation complex-image MSE |
| Supplied SR/DnN checkpoint updates | 6,000 / 7,600 |

Training uses float32 inputs/parameters; the fixed learned coefficients are exported as double-precision source arrays for evaluation. Small runtime-dependent changes are possible during retraining. Evaluation of the supplied fixed model requires no training.

To retrain:

```bash
python train_srdnn.py
```

This creates `models/compact_srdnn_weights.mat`, containing the new weights, configuration, and training histories. It does not replace the embedded fixed source weights automatically. Evaluate the retrained model explicitly:

```bash
python srdnn_demo.py --weights models/compact_srdnn_weights.mat
```

```matlab
out = srdnn_channel_demo(2000, true, 'results_retrained', ...
    fullfile('models','compact_srdnn_weights.mat'));
```

The training constants are defined near the top of `train_srdnn.py`. The supplied fixed weights were trained for the listed grid, pilot layout, channel law, and SNR range. Changes to those assumptions require retraining and consistent evaluation settings; the current results do not establish generalization to them.

## Why the two-stage idea can help

Under squared-error training, an ideal unconstrained regression function would approach the conditional mean of the target given its inputs. The small networks here approximate local reconstruction rules from training examples. SR uses spatial structure to correct interpolation errors; the second stage learns a further correction suited to the frozen SR output and noise condition. Finite model capacity, limited data, and distribution changes can prevent improvement, so performance must be measured on held-out channels.

The SR stage alone is trained at 25 dB. In the recorded evaluation it is slightly worse than bilinear interpolation at 0–10 dB, illustrating noise amplification under a training/test SNR mismatch. The denoiser improves the cascade in that range. Its extra contribution becomes small at high SNR, where missing channel variations and reconstruction limitations become relatively more important.

## Baselines and error calculation

All four estimators see the same pilot measurements. All SNR points reuse the same test channels and unit-noise samples, with noise scaled to the requested variance.

- **Bilinear LS:** interpolate the noisy pilot LS estimates.
- **Compact SR only:** apply the first learned stage to the expanded pilot image.
- **Compact SR + DnN:** apply both learned stages.
- **Known-covariance LMMSE:** use the exact channel covariance and noise variance of this simulation.

For vectorized channel $h$, with the subcarrier index varying fastest, the covariance is $R=R_t\otimes R_f$. The LMMSE estimator is

$$
\widehat h_{\mathrm{LMMSE}}=
R_{hp}(R_{pp}+\sigma_n^2I)^{-1}z_p.
$$

Its theoretical mean squared error per grid point is

$$
\frac{\operatorname{tr}(R)-
\operatorname{tr}\left[R_{hp}(R_{pp}+\sigma_n^2I)^{-1}R_{ph}\right]}{561}.
$$

For the specified Gaussian channel and Gaussian pilot noise, this exact-statistics LMMSE solution is also the conditional mean and minimizes ensemble MSE. The learned cascade is not expected to outperform that optimal matched reference. It can still improve on interpolation, which does not use the full channel prior.

The reported ensemble NMSE is

$$
\mathrm{NMSE}=\frac{\sum_n\|\widehat H_n-H_n\|_F^2}
{\sum_n\|H_n\|_F^2},\qquad
\mathrm{NMSE}_{\mathrm{dB}}=10\log_{10}(\mathrm{NMSE}).
$$

Errors include all grid points, including pilots, and use both real and imaginary components. Lower NMSE, or more negative NMSE in dB, is better. True test-channel power is used only in this evaluation metric, not to normalize estimator inputs.

The theoretical curve is MSE, equal to population NMSE because population channel power is one. The finite test set's mean channel power can differ slightly from one. Python's shaded 95% intervals use independent-frame standard errors of the error-to-energy ratio and condition on the supplied trained model; they do not quantify uncertainty across training runs or channel distributions. MATLAB writes the same standard-error field in its numerical output.

## Recorded reference results

These values came from the previously verified 2,000-frame GNU Octave evaluation using the fixed weights embedded here. New NumPy or native MATLAB random draws can change the last digits and finite-sample estimates.

| Pilot SNR | Bilinear LS | Compact SR only | Compact SR + DnN | Known-covariance LMMSE |
|---:|---:|---:|---:|---:|
| 0 dB | −2.659 dB | −2.301 dB | −5.621 dB | −7.819 dB |
| 5 dB | −6.878 dB | −6.582 dB | −8.347 dB | −10.324 dB |
| 10 dB | −10.056 dB | −9.932 dB | −10.575 dB | −12.336 dB |
| 15 dB | −11.868 dB | −11.942 dB | −12.126 dB | −13.591 dB |
| 20 dB | −12.643 dB | −12.838 dB | −12.918 dB | −14.185 dB |
| 25 dB | −12.919 dB | −13.165 dB | −13.219 dB | −14.411 dB |

The cascade reduced MSE relative to bilinear interpolation by 11.26% at 10 dB and 6.14% at 20 dB. These are conditional results for this controlled channel distribution and compact model, not the published paper's numerical gains. The reconstruction figure shows the first test frame at 10 dB, selected by its fixed index; its real-part display is illustrative, while the ensemble NMSE is the performance measure.

Before packaging, the numerical implementation was checked against independently implemented SciPy spatial correlations on shared fixtures and a separate 3,000-channel Monte Carlo run. The fixture maximum absolute complex difference was approximately $4.4\times10^{-14}$. The source-array weight export preserves the supplied learned coefficients. Numerical equivalence is checked on identical inputs; matching seed numbers alone does not create identical inputs across languages.

The supported conclusion is that a compact learned reconstruction-and-denoising cascade can improve sparse-pilot channel estimates over bilinear interpolation on held-out synthetic channels. This repository demonstrates that concept and its limitations without claiming the paper's original architecture, complete system simulation, or reported performance gains.
