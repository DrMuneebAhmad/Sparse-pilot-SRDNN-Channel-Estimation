"""Plots for the original-vs-improved SRDnN comparison."""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch

d = Path(sys.argv[1] if len(sys.argv) > 1 else 'results_improved')
r = np.load(d/'results.npz', allow_pickle=True)
snr, nmse, se, theory, names = r['snr'], r['nmse'], r['se'], r['theory'], list(r['names'])
db = 10*np.log10(nmse)
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.edgecolor': '#bbbbbb',
                     'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2})

# ---- Figure 1: NMSE vs SNR ----
show = [(0, 'Bilinear LS', '#9c9c9c', 'o', '-'),
        (2, 'Original SR + DnN', '#f47230', 's', '-'),
        (4, 'Improved SR + DnN', '#257de0', 'D', '-'),
        (5, 'Known-covariance LMMSE (bound)', INK, '^', '--')]
fig, ax = plt.subplots(figsize=(9, 5.8))
fig.subplots_adjust(left=.1, right=.96, bottom=.15, top=.87)
for k, lab, col, m, ls in show:
    lo, hi = 10*np.log10(np.maximum(nmse[:, k]-1.96*se[:, k], 1e-9)), 10*np.log10(nmse[:, k]+1.96*se[:, k])
    ax.fill_between(snr, lo, hi, color=col, alpha=.12, lw=0)
    ax.plot(snr, db[:, k], color=col, ls=ls, lw=2, marker=m, ms=8, mfc='white', mew=2, label=lab)
for x, y0, y1 in zip(snr, db[:, 2], db[:, 4]):
    ax.annotate(f'{y0-y1:.2f} dB\nbetter', (x, (y0+y1)/2), xytext=(8, 0), textcoords='offset points',
                ha='left', va='center', fontsize=8, color='#1757ac')
ax.set(xlabel='Pilot SNR (dB)', ylabel='NMSE (dB)  —  lower is better', xticks=snr)
ax.grid(True, color=GRID); ax.spines[['top', 'right']].set_visible(False)
ax.legend(loc='upper right', fontsize=9, frameon=False)
fig.text(.1, .94, 'Channel estimation NMSE: original vs improved SRDnN', weight='bold', fontsize=13, color=INK)
fig.text(.1, .905, '2,000 held-out test grids (same seed, channels and noise for every method) · 33×17 grid, 45 pilots (8%)',
         fontsize=9, color=INK2)
for ext in ('png', 'pdf'):
    fig.savefig(d/f'nmse_original_vs_improved.{ext}', dpi=180)
plt.close(fig)

# ---- Figure 2: reconstruction example at 10 dB ----
h, est = r['ex_h'], r['ex_est']
sel = [(0, 'Bilinear LS'), (2, 'Original SR + DnN'), (4, 'Improved SR + DnN'), (5, 'Known-cov. LMMSE')]
fig, axes = plt.subplots(2, 3, figsize=(12, 7.6), layout='constrained')
sparse = np.full(h.shape, np.nan); sparse[::4, ::4] = r['ex_p'].real
imgs = [(h.real, 'True channel Re(H)'), (sparse, 'Noisy pilots (45)')] + \
       [(est[k].real, n + f'\nframe NMSE {10*np.log10(np.sum(abs(est[k]-h)**2)/np.sum(abs(h)**2)):.2f} dB') for k, n in sel]
lim = np.nanmax(abs(h.real))*1.1
for ax, (im, t) in zip(axes.flat, imgs[:2] + imgs[2:]):
    pass
axes_list = list(axes.flat)
order = [imgs[0], imgs[1], imgs[2], imgs[3], imgs[4], imgs[5]]
for ax, (im, t) in zip(axes_list, order):
    m = ax.imshow(im, origin='lower', aspect='auto', cmap='RdBu_r', vmin=-lim, vmax=lim,
                  extent=[.5, 17.5, .5, 33.5], interpolation='nearest')
    ax.set_title(t, fontsize=10.5); ax.set(xlabel='Time index', ylabel='Subcarrier')
fig.colorbar(m, ax=axes, shrink=.8, label='Re(H)')
fig.suptitle('First test frame at 10 dB pilot SNR', weight='bold')
for ext in ('png', 'pdf'):
    fig.savefig(d/f'reconstruction_example.{ext}', dpi=170)
plt.close(fig)

# ---- Figure 3: training curves ----
log = torch.load(Path(__file__).parent/'models/improved_srdnn.pt')['log']
fig, ax = plt.subplots(figsize=(8, 4.4)); fig.subplots_adjust(left=.12, right=.97, bottom=.15, top=.85)
off, cols, labs = 0, {'sr': '#257de0', 'both': '#f47230'}, []
seg = []
for e in log:
    if not seg or seg[-1][0] != e['stage'] or e['step'] < seg[-1][1][-1][0]:
        seg.append((e['stage'], []))
    seg[-1][1].append((e['step'], e['val_complex_mse']))
names_seg = ['Stage 1: SR', 'Stage 2: DnN (SR frozen)', 'Stage 3: joint fine-tune']
pal = ['#257de0', '#f47230', '#00b894']
for i, (st, pts) in enumerate(seg):
    x = np.array([p[0] for p in pts]) + off; y = 10*np.log10([p[1] for p in pts])
    ax.plot(x, y, color=pal[i % 3], lw=2, label=names_seg[i] if i < 3 else None); off = x[-1]
ax.set(xlabel='Training step (cumulative)', ylabel='Validation MSE (dB)')
ax.grid(True, color=GRID); ax.spines[['top', 'right']].set_visible(False); ax.legend(frameon=False)
fig.text(.12, .91, 'Improved SRDnN – validation MSE (600 grids, SNR 0–25 dB)', weight='bold')
fig.savefig(d/'training_curves.png', dpi=170); plt.close(fig)
print('plots written to', d)
