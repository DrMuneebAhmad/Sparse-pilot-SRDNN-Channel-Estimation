# Improved SRDnN – what changed and results

Base: `sparse-pilot-srdnn-channel-estimation` (paper-inspired demo of Ahmad, Shakeel & Shin,
*Computer Networks* 237, 110057, 2023 – SR network + Denoising network, "SRDnN").
Same channel law, 33×17 grid, 45 pilots (8%), SNR 0–25 dB, test seed 31003 (2,000 grids).

## Problems found in the original code
1. **SR stage trained only at 25 dB** – at 0–10 dB it is *worse* than plain bilinear interpolation (noise amplification).
2. **Receptive field 5×5** – with pilot spacing 4 each output sees only ~2 pilots per axis; the channel is correlated over the whole 17-symbol grid.
3. **Real and imaginary parts processed separately** with shared scalar weights – cross-correlation between Re/Im is lost.
4. **Tiny networks (1,898 params) and fixed 6,000-grid pool** with 1,024 pixels per update.

## Improvements (`train_srdnn_improved.py`)
| | Original | Improved |
|---|---|---|
| Input | Re, Im separately | 2-channel Re+Im image + SNR map |
| SR net | 1 hidden 5×5 layer, 24/12 units | SRCNN 9×9 → 1×1 → 5×5, 64/32 filters |
| DnN net | same as SR + SNR bias | DnCNN-style, 8 conv3×3, 32 filters, BatchNorm, residual |
| SR training SNR | 25 dB only | 0–25 dB uniform |
| Data | fixed 6,000 grids | fresh channels every step |
| Training | SR → DnN | SR → DnN (SR frozen) → joint fine-tune |
| Parameters | 1,898 | 76,644 |

Note: a first run without BatchNorm/Kaiming init produced a "dead" DnCNN (constant output); the
final model uses BatchNorm + Kaiming init, after which the DnN contributes up to 0.4 dB at low SNR.

## Results – NMSE (dB), 2,000 held-out grids
| SNR | Bilinear LS | Original SR+DnN | **Improved SR+DnN** | Gain | LMMSE (bound) |
|---:|---:|---:|---:|---:|---:|
| 0 | −2.64 | −5.59 | **−7.02** | 1.43 dB | −7.75 |
| 5 | −6.84 | −8.30 | **−9.59** | 1.29 dB | −10.25 |
| 10 | −10.00 | −10.52 | **−11.70** | 1.18 dB | −12.26 |
| 15 | −11.79 | −12.06 | **−13.11** | 1.05 dB | −13.52 |
| 20 | −12.56 | −12.84 | **−13.86** | 1.02 dB | −14.11 |
| 25 | −12.83 | −13.14 | **−14.17** | 1.03 dB | −14.34 |

MSE reduction vs original cascade: 21–28%. Gap to the exact-statistics LMMSE shrinks from
1.2–2.2 dB to 0.17–0.73 dB. Standard error of each NMSE value ≈ 0.06 dB or less.

## Run
```bash
pip install numpy scipy matplotlib torch
python train_srdnn_improved.py 4000 3000 1500   # ~15 min on 2 CPU cores
python evaluate_improved.py                     # writes results_improved/
python plot_improved.py results_improved
```
`models/improved_srdnn.pt` holds the trained weights used for the table above.
