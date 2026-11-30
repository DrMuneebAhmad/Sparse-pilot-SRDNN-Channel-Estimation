"""Improved SRDnN for sparse-pilot channel estimation (PyTorch).

Follows the SRDnN idea of Ahmad, Shakeel & Shin, Computer Networks 237 (2023) 110057:
a super-resolution (SR) network followed by a denoising network (DnN), both residual.
Same channel law, pilot lattice, SNR set and held-out test seed as the original demo.

Changes versus the compact original model
  1. Real and imaginary parts are processed JOINTLY as a 2-channel image
     (the original processed them independently with shared scalar weights).
  2. SR stage = SRCNN (9x9 -> 1x1 -> 5x5, 64/32 filters), receptive field 13x13
     (original: one 5x5 layer, which sees at most ~2 pilots per axis at spacing 4).
  3. DnN stage = DnCNN-style: 8 conv3x3 layers, 32 filters, BatchNorm, residual learning.
  4. Both stages receive the pilot SNR as an input map and are trained over
     0-25 dB (the original SR stage was trained only at 25 dB, so it amplified
     noise at low SNR).
  5. Fresh synthetic channels every step (no fixed 6,000-grid training pool).
  6. Sequential training (SR, then DnN with SR frozen), as in the paper, then a
     short joint end-to-end fine-tune of the cascade.
"""
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from train_srdnn import channels, interpolate, FP, TP

torch.set_num_threads(2)
ROOT = Path(__file__).resolve().parent
SNR_MAX = 25.0


class SRCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(3, 64, 9)
        self.c2 = nn.Conv2d(64, 32, 1)
        self.c3 = nn.Conv2d(32, 2, 5)

    def forward(self, x, snr_map):
        h = torch.cat([x, snr_map], 1)
        h = F.relu(self.c1(F.pad(h, (4, 4, 4, 4), mode='replicate')))
        h = F.relu(self.c2(h))
        return x + self.c3(F.pad(h, (2, 2, 2, 2), mode='replicate'))


class DnCNN(nn.Module):
    def __init__(self, depth=8, width=32):
        super().__init__()
        layers = [nn.Conv2d(3, width, 3)]
        layers += [nn.Conv2d(width, width, 3) for _ in range(depth-2)]
        layers += [nn.Conv2d(width, 2, 3)]
        self.layers = nn.ModuleList(layers)
        # DnCNN-style BatchNorm on the middle layers, Kaiming init (avoids dead ReLUs)
        self.bns = nn.ModuleList([nn.BatchNorm2d(width) for _ in range(depth-2)])
        for layer in layers[:-1]:
            nn.init.kaiming_normal_(layer.weight, nonlinearity='relu'); nn.init.zeros_(layer.bias)
        nn.init.normal_(layers[-1].weight, std=1e-3); nn.init.zeros_(layers[-1].bias)

    def forward(self, x, snr_map):
        h = torch.cat([x, snr_map], 1)
        for i, layer in enumerate(self.layers):
            h = layer(F.pad(h, (1, 1, 1, 1), mode='replicate'))
            if 0 < i < len(self.layers)-1:
                h = self.bns[i-1](h)
            if i < len(self.layers)-1:
                h = F.relu(h)
        return x - h  # DnCNN residual: predict the error, subtract it


class SRDnN(nn.Module):
    def __init__(self):
        super().__init__()
        self.sr = SRCNN()
        self.dn = DnCNN()

    def forward(self, x, snr_map, stage='both'):
        a = self.sr(x, snr_map)
        return a if stage == 'sr' else self.dn(a, snr_map)


def to_tensor(c):
    """complex (n, nf, nt) -> float (n, 2, nf, nt)"""
    return torch.from_numpy(np.stack([c.real, c.imag], 1).astype(np.float32))


def make_batch(rng, h, snr_db):
    noise = (rng.standard_normal((len(h), len(FP), len(TP))) +
             1j*rng.standard_normal((len(h), len(FP), len(TP))))/np.sqrt(2)
    z = h[:, FP][:, :, TP] + 10.**(-snr_db[:, None, None]/20)*noise
    x = to_tensor(interpolate(z))
    s = torch.from_numpy((snr_db/SNR_MAX).astype(np.float32)).view(-1, 1, 1, 1).expand(-1, 1, *x.shape[2:])
    return x, s.contiguous(), to_tensor(h)


def run_stage(model, params, stage, steps, lr, rng, val, log, batch=64):
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr*0.02)
    best, best_state = np.inf, None
    t0 = time.time()
    for step in range(1, steps+1):
        h = channels(rng, batch)                      # fresh channels every step
        snr = rng.uniform(0, SNR_MAX, batch)
        x, s, y = make_batch(rng, h, snr)
        loss = F.mse_loss(model(x, s, stage), y)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % 250 == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                score = float(F.mse_loss(model(*val[:2], stage), val[2])*2)  # complex MSE
            model.train()
            log.append({'stage': stage, 'step': step, 'train_mse': loss.item()*2, 'val_complex_mse': score})
            if score < best:
                best = score
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            print(f'[{stage}] step {step}/{steps} train {loss.item()*2:.5f} val {score:.5f} '
                  f'({time.time()-t0:.0f}s)', flush=True)
    model.load_state_dict(best_state)
    return best


def main(sr_steps=4000, dn_steps=4000, joint_steps=2000, reuse_sr=0):
    torch.manual_seed(41000)
    rng = np.random.default_rng(41001)               # training stream, disjoint from test seed 31003
    hval = channels(np.random.default_rng(31002), 600)
    vsnr = np.tile(np.arange(0, 26, 5.), 100)
    val = make_batch(np.random.default_rng(41002), hval, vsnr)
    model, log = SRDnN(), []
    if reuse_sr:  # reuse a previously trained SR stage (from the SR-only checkpoint)
        ck = torch.load(ROOT/'models/sr_stage.pt')
        model.sr.load_state_dict(ck['state']); log += ck['log']
    else:
        # Stage 1: super-resolution network
        run_stage(model, model.sr.parameters(), 'sr', sr_steps, 1e-3, rng, val, log)
        (ROOT/'models').mkdir(exist_ok=True)
        torch.save({'state': model.sr.state_dict(), 'log': list(log)}, ROOT/'models/sr_stage.pt')
    # Stage 2: denoising network on frozen SR output
    for p in model.sr.parameters():
        p.requires_grad_(False)
    run_stage(model, model.dn.parameters(), 'both', dn_steps, 1e-3, rng, val, log)
    for p in model.sr.parameters():
        p.requires_grad_(True)
    # Stage 3: short joint fine-tuning of the cascade
    run_stage(model, model.parameters(), 'both', joint_steps, 2e-4, rng, val, log)
    (ROOT/'models').mkdir(exist_ok=True)
    torch.save({'state': model.state_dict(), 'log': log}, ROOT/'models/improved_srdnn.pt')
    n = sum(p.numel() for p in model.parameters())
    print(f'Saved models/improved_srdnn.pt ({n:,} parameters)')


if __name__ == '__main__':
    import sys
    args = [int(a) for a in sys.argv[1:]]
    main(*args)
