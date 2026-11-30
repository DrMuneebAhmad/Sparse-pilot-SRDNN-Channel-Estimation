"""Train a compact SR/denoising demo inspired by Ahmad et al., Computer Networks (2023).
DOI: 10.1016/j.comnet.2023.110057.
Synthetic channel pairs and handwritten Adam training; this is a new demo model.
"""
from pathlib import Path
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np
from scipy.io import savemat

ROOT = Path(__file__).resolve().parent
NF, NT, NFFT = 33, 17, 64
FP, TP = np.arange(0, NF, 4), np.arange(0, NT, 4)
DELAYS = np.array([0, 1, 3, 6])
PDP = 10.0 ** (np.array([0., -3., -6., -9.]) / 10)
PDP /= PDP.sum()
RHO = .97


def channels(rng, count):
    taps = (rng.standard_normal((count, 4, NT)) +
            1j * rng.standard_normal((count, 4, NT))) / np.sqrt(2)
    for t in range(1, NT):
        taps[:, :, t] = RHO*taps[:, :, t-1] + np.sqrt(1-RHO**2)*taps[:, :, t]
    taps *= np.sqrt(PDP)[None, :, None]
    basis = np.exp(-2j*np.pi*np.arange(NF)[:, None]*DELAYS[None, :]/NFFT)
    return np.einsum('fl,nlt->nft', basis, taps)


def interp_matrix(n, pilots):
    return np.array([np.interp(np.arange(n), pilots, np.eye(len(pilots))[i])
                     for i in range(len(pilots))]).T


AF, AT = interp_matrix(NF, FP), interp_matrix(NT, TP)


def interpolate(z):
    return np.einsum('fa,nab,tb->nft', AF, z, AT)


def patches(images, width=5):
    p = width//2
    padded = np.pad(images, ((0, 0), (p, p), (p, p)), mode='edge')
    return np.stack([padded[:, a:a+NF, b:b+NT]
                     for b in range(width) for a in range(width)], axis=0).reshape(width**2, -1)


def new_net(rng, nin):
    return {'W1': rng.standard_normal((24, nin)).astype(np.float32)*np.sqrt(2/nin),
            'b1': np.zeros((24, 1), np.float32),
            'W2': rng.standard_normal((12, 24)).astype(np.float32)*np.sqrt(2/24),
            'b2': np.zeros((12, 1), np.float32),
            'W3': np.zeros((1, 12), np.float32),
            'b3': np.zeros((1, 1), np.float32)}


def forward(net, x):
    a = np.maximum(0, net['W1']@x+net['b1'])
    b = np.maximum(0, net['W2']@a+net['b2'])
    return net['W3']@b+net['b3'], (x, a, b)


def adam_step(net, x, y, moments, step, lr):
    pred, (x, a, b) = forward(net, x)
    delta = (2/x.shape[1])*(pred-y)
    grad = {'W3': delta@b.T, 'b3': delta.sum(1, keepdims=True)}
    db = (net['W3'].T@delta)*(b>0)
    grad.update(W2=db@a.T, b2=db.sum(1, keepdims=True))
    da = (net['W2'].T@db)*(a>0)
    grad.update(W1=da@x.T, b1=da.sum(1, keepdims=True))
    for k in net:
        m, v = moments[k]
        m *= .9; m += .1*grad[k]
        v *= .999; v += .001*grad[k]**2
        net[k] -= lr*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8)
    return float(np.mean((pred-y)**2))


def predict(net, complex_images, snr=None):
    n = len(complex_images)
    out = np.empty_like(complex_images)
    for part in (0, 1):
        im = complex_images.real if part == 0 else complex_images.imag
        x = patches(im).astype(np.float32)
        if snr is not None:
            q = np.broadcast_to(np.asarray(snr).reshape(-1, 1, 1), (n, NF, NT)).reshape(1, -1)
            x = np.vstack([x, q.astype(np.float32)/25])
        residual, _ = forward(net, x)
        result = im+residual.reshape(n, NF, NT)
        if part == 0:
            out.real = result
        else:
            out.imag = result
    return out


def fit(stage, htrain, hval, sr=None, steps=8000):
    rng = np.random.default_rng(32000+stage)
    net = new_net(rng, 25+(stage==2))
    moments = {k: [np.zeros_like(v), np.zeros_like(v)] for k, v in net.items()}
    best, history = np.inf, []
    val_snr = np.tile(np.array([0, 5, 10, 15, 20, 25]), len(hval)//6+1)[:len(hval)]
    if stage == 1:
        val_snr[:] = 25
    vn = (rng.standard_normal((len(hval), len(FP), len(TP)))+
          1j*rng.standard_normal((len(hval), len(FP), len(TP))))/np.sqrt(2)
    vz = hval[:, FP][:, :, TP] + 10.**(-val_snr[:, None, None]/20)*vn
    vinput = interpolate(vz)
    if stage == 2:
        vinput = predict(sr, vinput)
    # Entire independent images form validation, never patches of training images.
    for step in range(1, steps+1):
        ids = rng.integers(len(htrain), size=16)
        h = htrain[ids]
        snr = np.full(16, 25.) if stage == 1 else rng.uniform(0, 25, 16)
        noise = (rng.standard_normal((16, len(FP), len(TP)))+
                 1j*rng.standard_normal((16, len(FP), len(TP))))/np.sqrt(2)
        z = h[:, FP][:, :, TP]+10.**(-snr[:, None, None]/20)*noise
        image = interpolate(z)
        if stage == 2:
            image = predict(sr, image)
        real_input = np.concatenate([image.real, image.imag])
        target = np.concatenate([h.real-image.real, h.imag-image.imag]).reshape(1, -1)
        x = patches(real_input).astype(np.float32)
        if stage == 2:
            q = np.repeat(np.tile(snr, 2), NF*NT).reshape(1, -1).astype(np.float32)/25
            x = np.vstack([x, q])
        subset = rng.choice(x.shape[1], 1024, replace=False)
        lr = .001*(.35 if step > .75*steps else 1)
        loss = adam_step(net, x[:, subset], target[:, subset].astype(np.float32), moments, step, lr)
        if step == 1 or step % 400 == 0:
            vpred = predict(net, vinput, val_snr if stage == 2 else None)
            score = float(np.mean(abs(vpred-hval)**2))
            history.append({'step': step, 'train_patch_mse': loss, 'validation_complex_mse': score})
            if score < best:
                best = score
                best_net = {k: v.copy() for k, v in net.items()}
            print(f'Stage {stage} step {step}/{steps}: validation MSE {score:.6g}', flush=True)
    return {k: v.astype(float) for k, v in best_net.items()}, history


def main():
    (ROOT/'models').mkdir(exist_ok=True)
    train = channels(np.random.default_rng(31001), 6000)
    val = channels(np.random.default_rng(31002), 240)
    # Super-resolution training: clean-minus-expanded-pilots correction at 25 dB.
    sr, sr_history = fit(1, train, val, steps=6000)
    # Denoising training: freeze SR and learn clean-minus-SR correction across SNRs.
    den, den_history = fit(2, train, val, sr=sr, steps=8000)
    config = {'nf': NF, 'nt': NT, 'nfft': NFFT, 'fp': FP+1, 'tp': TP+1,
              'delays': DELAYS, 'pdp': PDP, 'rho': RHO, 'snr_db': np.arange(0, 26, 5),
              'n_train': 6000, 'n_validation': 240, 'n_test': 2000,
              'train_seed': 31001, 'validation_seed': 31002, 'test_seed': 31003}
    savemat(ROOT/'models/compact_srdnn_weights.mat', {'sr': sr, 'den': den, 'config': config,
             'sr_history': sr_history, 'den_history': den_history})
    print('Saved models/compact_srdnn_weights.mat. Pass this file explicitly to evaluate the retrained model.', flush=True)


if __name__ == '__main__':
    main()
