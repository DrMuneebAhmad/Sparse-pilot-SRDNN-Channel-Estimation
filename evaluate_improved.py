"""Evaluate original compact SRDnN vs improved SRDnN on the SAME held-out test set
(seed 31003, identical channels and noise as srdnn_demo.py)."""
from pathlib import Path
import csv
import numpy as np
import torch
from scipy.linalg import cho_factor, cho_solve
from srdnn_weights import get_model
from srdnn_demo import super_resolution_stage, denoising_stage
from train_srdnn import channels, interpolate
from train_srdnn_improved import SRDnN, to_tensor, SNR_MAX

NAMES = ['Bilinear LS', 'Original SR only', 'Original SR + DnN',
         'Improved SR only', 'Improved SR + DnN', 'Known-covariance LMMSE']


def from_tensor(t):
    a = t.numpy()
    return a[:, 0] + 1j*a[:, 1]


def evaluate(n_frames=2000, out='results_improved'):
    model = get_model(); c = model['config']
    nf, nt = int(c['nf']), int(c['nt'])
    fp, tp = np.asarray(c['fp'], int)-1, np.asarray(c['tp'], int)-1
    snrs = np.asarray(c['snr_db'], float).reshape(-1)
    basis = np.exp(-2j*np.pi*np.arange(nf)[:, None]*np.asarray(c['delays'])[None, :]/c['nfft'])
    rf = basis@np.diag(c['pdp'])@basis.conj().T
    rt = c['rho']**abs(np.arange(nt)[:, None]-np.arange(nt)[None, :])
    cov = np.kron(rt, rf)
    pid = (fp[:, None]+nf*tp[None, :]).reshape(-1, order='F')
    rhp, rpp = cov[:, pid], cov[np.ix_(pid, pid)]
    rng = np.random.default_rng(int(c['test_seed']))
    h = channels(rng, n_frames)
    shape = (n_frames, len(fp), len(tp))
    noise = (rng.normal(size=shape)+1j*rng.normal(size=shape))/np.sqrt(2)
    energy = np.mean(abs(h)**2, axis=(1, 2))

    net = SRDnN(); ck = torch.load(Path(__file__).parent/'models/improved_srdnn.pt')
    net.load_state_dict(ck['state']); net.eval()

    err = np.zeros((n_frames, len(snrs), len(NAMES))); theory = np.zeros(len(snrs)); example = {}
    for j, snr in enumerate(snrs):
        var = 10.**(-snr/10)
        z = h[:, fp][:, :, tp]+np.sqrt(var)*noise
        x = interpolate(z)
        W = cho_solve(cho_factor(rpp+var*np.eye(len(pid)), lower=True), rhp.conj().T).conj().T
        theory[j] = (np.trace(cov)-np.trace(W@rhp.conj().T)).real/(nf*nt)
        for a in range(0, n_frames, 100):
            b = min(a+100, n_frames); xb = x[a:b]
            sr0 = super_resolution_stage(model['sr'], xb)
            dn0 = denoising_stage(model['den'], sr0, snr)
            xt = to_tensor(xb); s = torch.full((b-a, 1, nf, nt), snr/SNR_MAX)
            with torch.no_grad():
                sr1 = from_tensor(net(xt, s, 'sr')); dn1 = from_tensor(net(xt, s, 'both'))
            zv = z[a:b].transpose(0, 2, 1).reshape(b-a, -1)
            lm = (zv@W.T).reshape(b-a, nt, nf).transpose(0, 2, 1)
            ests = (xb, sr0, dn0, sr1, dn1, lm)
            for k, e in enumerate(ests):
                err[a:b, j, k] = np.mean(abs(e-h[a:b])**2, axis=(1, 2))
            if j == 2 and a == 0:
                example = {'h': h[0], 'pilots': z[0], 'snr': snr, 'est': [e[0] for e in ests]}
        print(f'SNR {snr:2g} dB: ' + ', '.join(f'{n}={10*np.log10(err[:, j, k].mean()/energy.mean()):.2f}'
                                              for k, n in enumerate(NAMES)), flush=True)
    nmse = err.mean(0)/energy.mean()
    se = (err-energy[:, None, None]*nmse).std(0, ddof=1)/np.sqrt(n_frames)/energy.mean()
    d = Path(out); d.mkdir(exist_ok=True)
    with (d/'nmse_comparison.csv').open('w', newline='') as f:
        w = csv.writer(f); w.writerow(['snr_db', 'estimator', 'nmse', 'nmse_db', 'nmse_standard_error', 'lmmse_theory_mse'])
        for j, snr in enumerate(snrs):
            for k, n in enumerate(NAMES):
                w.writerow([snr, n, nmse[j, k], 10*np.log10(nmse[j, k]), se[j, k], theory[j]])
    np.savez(d/'results.npz', snr=snrs, nmse=nmse, se=se, theory=theory, names=NAMES,
             ex_h=example['h'], ex_p=example['pilots'], ex_est=np.stack(example['est']))
    return snrs, nmse, se, theory, example, ck['log']


if __name__ == '__main__':
    evaluate()
