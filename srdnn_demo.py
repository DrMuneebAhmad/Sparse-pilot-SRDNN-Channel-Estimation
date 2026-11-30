"""Sparse-pilot SR/denoising demo inspired by Ahmad et al., Computer Networks (2023).
DOI: 10.1016/j.comnet.2023.110057.
Evaluate the supplied compact demo model or explicitly supplied retrained weights.
"""
from pathlib import Path
import argparse
import csv
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np
from scipy.io import loadmat, savemat
from scipy.linalg import cho_factor, cho_solve
from srdnn_weights import get_model
from train_srdnn import channels, interpolate, patches


def residual_cnn(net, image, snr_db=None):
    result = np.zeros(image.shape, complex)
    for component in (0, 1):
        part = image.real if component == 0 else image.imag
        x = patches(part)
        if snr_db is not None:
            x = np.vstack([x, np.full((1, x.shape[1]), snr_db/25)])
        a = np.maximum(0, net['W1']@x+net['b1'])
        b = np.maximum(0, net['W2']@a+net['b2'])
        correction = (net['W3']@b+net['b3']).reshape(image.shape)
        result += (part+correction)*(1 if component == 0 else 1j)
    return result


def super_resolution_stage(net, expanded_pilots):
    """Refine the bilinearly expanded image using a learned spatial correction."""
    return residual_cnn(net, expanded_pilots)


def denoising_stage(net, sr_image, snr_db):
    """Correct the SR output with a learned noise-level-conditioned residual."""
    return residual_cnn(net, sr_image, snr_db)


def load_model(path=None):
    if path is None:
        return get_model()
    data = loadmat(path, simplify_cells=True)
    for stage in ('sr', 'den'):
        for key, value in data[stage].items():
            a = np.asarray(value, dtype=float)
            if key == 'W3':
                a = a.reshape(1, -1)
            elif key.startswith('b'):
                a = a.reshape(-1, 1)
            data[stage][key] = a
    return data


def evaluate(n_frames=2000, output_dir='results_python', make_plots=True, weights=None):
    if n_frames < 2:
        raise ValueError('Use at least two test frames.')
    model = load_model(weights)
    c = model['config']
    nf, nt = int(c['nf']), int(c['nt'])
    fp, tp = np.asarray(c['fp'], int)-1, np.asarray(c['tp'], int)-1
    snrs = np.asarray(c['snr_db'], float).reshape(-1)
    basis = np.exp(-2j*np.pi*np.arange(nf)[:, None]*np.asarray(c['delays'])[None, :]/c['nfft'])
    rf = basis@np.diag(c['pdp'])@basis.conj().T
    rt = c['rho']**abs(np.arange(nt)[:, None]-np.arange(nt)[None, :])
    covariance = np.kron(rt, rf)
    pilot_ids = (fp[:, None]+nf*tp[None, :]).reshape(-1, order='F')
    rhp = covariance[:, pilot_ids]
    rpp = covariance[np.ix_(pilot_ids, pilot_ids)]
    rng = np.random.default_rng(int(c['test_seed']))
    h = channels(rng, n_frames)
    shape = (n_frames, len(fp), len(tp))
    noise = (rng.normal(size=shape)+1j*rng.normal(size=shape))/np.sqrt(2)
    energy = np.mean(abs(h)**2, axis=(1, 2))
    frame_error = np.zeros((n_frames, len(snrs), 4))
    theory = np.zeros(len(snrs))
    example = {}
    names = ['Bilinear LS', 'Compact SR only', 'Compact SR + DnN', 'Known-covariance LMMSE']
    for j, snr in enumerate(snrs):
        variance = 10.**(-snr/10)
        z = h[:, fp][:, :, tp]+np.sqrt(variance)*noise
        expanded = interpolate(z)
        wiener = cho_solve(cho_factor(rpp+variance*np.eye(len(pilot_ids)), lower=True), rhp.conj().T).conj().T
        theory[j] = (np.trace(covariance)-np.trace(wiener@rhp.conj().T)).real/(nf*nt)
        for first in range(0, n_frames, 32):
            stop = min(first+32, n_frames)
            x = expanded[first:stop]
            # Super-resolution: refine the full grid expanded from sparse pilots.
            sr = super_resolution_stage(model['sr'], x)
            # Denoising: use spatial structure and known pilot SNR to correct the SR output.
            denoised = denoising_stage(model['den'], sr, snr)
            zvec = z[first:stop].transpose(0, 2, 1).reshape(stop-first, -1)
            lmmse = (zvec@wiener.T).reshape(stop-first, nt, nf).transpose(0, 2, 1)
            estimates = (x, sr, denoised, lmmse)
            for k, estimate in enumerate(estimates):
                frame_error[first:stop, j, k] = np.mean(abs(estimate-h[first:stop])**2, axis=(1, 2))
            if j == 2 and first == 0:
                example = {'h': h[0], 'pilots': z[0], 'snr_db': snr,
                           'estimates': np.stack([estimate[0] for estimate in estimates], axis=2)}
        print(f'Pilot SNR {snr:2g} dB: NMSE [bilinear, SR, SR+DnN, LMMSE] = '
              f'{np.round(10*np.log10(frame_error[:, j].mean(axis=0)/energy.mean()), 3)} dB', flush=True)
    nmse = frame_error.mean(axis=0)/energy.mean()
    se = (frame_error-energy[:, None, None]*nmse).std(axis=0, ddof=1)/np.sqrt(n_frames)/energy.mean()
    result = {'config': {**c, 'n_test': n_frames}, 'snr_db': snrs,
              'estimator_names': np.array(names, dtype=object).reshape(1, -1),
              'nmse': nmse, 'mse': frame_error.mean(axis=0), 'nmse_standard_error': se,
              'frame_error': frame_error, 'frame_energy': energy,
              'lmmse_theory_mse': theory, 'example': example,
              'sample_mean_channel_power': energy.mean(), 'pilot_fraction': len(pilot_ids)/(nf*nt)}
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    savemat(destination/'srdnn_results.mat', {'out': result})
    with (destination/'nmse_results.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['snr_db', 'estimator', 'nmse', 'nmse_db', 'nmse_standard_error', 'mse', 'lmmse_theory_mse'])
        for j, snr in enumerate(snrs):
            for k, name in enumerate(names):
                writer.writerow([snr, name, nmse[j, k], 10*np.log10(nmse[j, k]), se[j, k],
                                 result['mse'][j, k], theory[j]])
    if make_plots:
        plot_results(result, destination)
    return result


def plot_results(o, destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11})
    colors = ['#7f8c8d', '#dc8e1c', '#087e8b', '#3458a4']
    names = o['estimator_names'].reshape(-1)
    fig, ax = plt.subplots(figsize=(8.8, 5.7))
    fig.subplots_adjust(left=.115, right=.975, bottom=.18, top=.88)
    for k, marker in enumerate(['o', 's', 'D', '^']):
        value, se = o['nmse'][:, k], o['nmse_standard_error'][:, k]
        ax.fill_between(o['snr_db'], np.maximum(1e-8, value-1.96*se), value+1.96*se,
                        color=colors[k], alpha=.12, linewidth=0)
        ax.semilogy(o['snr_db'], value, color=colors[k], marker=marker, lw=1.5, ms=8,
                    markerfacecolor='white', label=names[k])
    ax.semilogy(o['snr_db'], o['lmmse_theory_mse'], 'k:', lw=1.1,
                label='LMMSE theoretical MSE (unit mean power)')
    ax.set(xlabel='Pilot SNR (dB)', ylabel='Ensemble NMSE (linear units)', xticks=o['snr_db'])
    ax.set_title('Sparse-pilot channel estimation: held-out results', loc='left', weight='bold', pad=12)
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, which='both', alpha=.2)
    fig.text(.115, .035, f'33 × 17 grid | 45 pilots (8.0%) | {len(o["frame_energy"]):,} test frames | shaded: 95% CIs', fontsize=9)
    for ext in ('png', 'pdf'):
        fig.savefig(destination/f'paper3_channel_nmse.{ext}', dpi=200)
    plt.close(fig)
    example = o['example']
    h = example['h']
    sparse = np.full(h.shape, np.nan)
    sparse[np.ix_(np.asarray(o['config']['fp'], int)-1,
                  np.asarray(o['config']['tp'], int)-1)] = example['pilots'].real
    images = [h.real, sparse]+[example['estimates'][:, :, k].real for k in range(4)]
    limit = max(float(np.nanmax(abs(image))) for image in images)
    fig, axes = plt.subplots(2, 3, figsize=(11.4, 7.5), layout='constrained')
    for i, (ax, image, title) in enumerate(zip(axes.flat, images, ['True channel, Re(H)', 'Noisy pilots, Re(H+n)']+list(names))):
        im = ax.imshow(image, origin='lower', aspect='auto', cmap='RdBu_r', vmin=-limit, vmax=limit,
                       extent=[.5, 17.5, .5, 33.5], interpolation='nearest')
        if i >= 2:
            value = 10*np.log10(np.sum(abs(example['estimates'][:, :, i-2]-h)**2)/np.sum(abs(h)**2))
            title += f'\nFrame NMSE: {value:.2f} dB'
        ax.set_title(title, fontsize=11)
        ax.set(xlabel='Time index', ylabel='Subcarrier index', xticks=[1, 5, 9, 13, 17], yticks=[1, 9, 17, 25, 33])
    fig.colorbar(im, ax=axes, shrink=.84, label='Real channel response (shared scale)')
    fig.suptitle('First test frame at 10 dB pilot SNR', weight='bold')
    for ext in ('png', 'pdf'):
        fig.savefig(destination/f'paper3_channel_reconstruction.{ext}', dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frames', type=int, default=2000)
    parser.add_argument('--out', default='results_python')
    parser.add_argument('--weights', type=Path, help='Optional MAT file from train_srdnn.py; default uses embedded fixed weights.')
    parser.add_argument('--no-plots', action='store_true')
    args = parser.parse_args()
    evaluate(args.frames, args.out, not args.no_plots, args.weights)
