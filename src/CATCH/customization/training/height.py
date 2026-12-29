'''Train the network that finds the height in an aberrated hologram

Usage::

    python -m CATCH.customization.training.height OUT --steps 20000

The :class:`CATCH.lib.networks.HeightNet` reads the radial profile of a
hologram that a microscope with spherical aberration made, and the
coefficient of the aberration, and gives ``z_p``, from which the Estimator
finds the rings that undo the aberration.  Its examples are made as those of
the Estimator (:mod:`CATCH.customization.training.estimator`), with the same
library of what measurement adds to a profile, but the clean profiles are
those of pylorenzmie's ``Distorted``: the ideal profile, read where the
aberration takes each ring from.  Each has an aberration drawn uniformly
within ``LIMIT`` wavelengths of zero.

``OUT`` receives ``weights.pt`` and ``configuration.json``, ``library.npz``,
``state.pt`` (to resume: run the same command again) and ``eval.jsonl``: on
validation particles, by height and aberration, the median and the 95th
percentile of the relative error of ``z_p``.
'''
from __future__ import annotations

import argparse
import logging
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from CATCH.customization.training.common import (
    checkpoint, configure, log_evaluation, restore, seal, show_progress)
from CATCH.customization.training.estimator import (
    A_P, BANDS, CONTRAST, LIBRARY, N_M, PIXEL, Z_UM, _library, saturate)
from CATCH.customization.training.frames import Ranges, log_uniform
from CATCH.lib.aberration import aberrated_radii
from CATCH.lib.instruments import REFERENCE
from CATCH.lib.lorenzmie import RadialModel
from CATCH.lib.networks import RADII, HeightNet, profile_features
from CATCH.Localizer import default_device

logger = logging.getLogger(__name__)

#: largest aberration of the examples [wavelengths, reference]
LIMIT = 4.
#: step [reference pixels] and end of the ideal profiles that are
#: interpolated: an aberration of ``LIMIT`` brings a ring in from 1,640
STEP, END = .25, 1700.
#: aberrations given to each clean particle of a batch
SHARED = 4


class AberratedModel:
    '''Profiles of spheres as a microscope with spherical aberration has them

    Parameters
    ----------
    device : torch.device | str
        Where the profiles are computed.
    chunk : int
        Spheres computed at once.
    compile : bool
        See :class:`CATCH.lib.lorenzmie.RadialModel`.  Default: True
    '''

    def __init__(self, device: torch.device | str, chunk: int,
                 compile: bool = True) -> None:  # noqa: A002 (as in torch)
        self.device = torch.device(device)
        self.ideal = RadialModel(np.arange(0., END, STEP),
                                 REFERENCE['wavelength'], PIXEL, N_M,
                                 self.device, chunk=chunk, compile=compile)

    def __call__(self, z: np.ndarray, a: np.ndarray, n: np.ndarray,
                 spherical: np.ndarray) -> torch.Tensor:
        '''Profiles of the spheres, for each of their aberrations

        Parameters
        ----------
        z, a, n : numpy.ndarray, shape (P,)
            ``z_p`` [reference pixels], ``a_p`` [um] and ``n_p``.
        spherical : numpy.ndarray, shape (P, S)
            Aberrations of each sphere [wavelengths].

        Returns
        -------
        profiles : torch.Tensor, shape (P * S, NRADII)
            The profiles, those of the first sphere first.
        '''
        fine = self.ideal(z, a, n).to(torch.float32)
        # the opposite aberration maps the recorded rings to the ideal ones
        r = np.stack([aberrated_radii(RADII, [zz],
                                      dict(REFERENCE, spherical=-float(s)))[0]
                      for zz, row in zip(z, spherical, strict=True)
                      for s in row])
        x = torch.as_tensor(r / STEP, dtype=torch.float32,
                            device=self.device).clamp(0, fine.shape[1] - 2)
        i = x.long()
        f = x - i
        fine = fine.repeat_interleave(spherical.shape[1], 0)
        return fine.gather(1, i) * (1 - f) + fine.gather(1, i + 1) * f


class Batches:
    '''Training examples: aberrated profiles of random particles, residuals

    Parameters
    ----------
    library : dict
        ``res`` and ``m`` from
        :func:`CATCH.customization.training.estimator.measure`.
    model : AberratedModel
        Computes the clean profiles.
    seed : int
        Seed of the examples.
    saturated : float
        Fraction of the examples that a camera that saturates records.
        Default: 0.5
    '''

    def __init__(self, library: dict, model: AberratedModel, seed: int,
                 saturated: float = .5) -> None:
        self.res = torch.as_tensor(library['res'], device=model.device)
        self.m = torch.as_tensor(library['m'], device=model.device)
        self.model = model
        self.rng = np.random.default_rng(seed)
        self.saturated = float(saturated)

    def __call__(self, n: int
                 ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        '''Features, aberrations and logarithms of ``z_p`` of ``n`` examples

        Parameters
        ----------
        n : int
            Number of examples, a multiple of ``SHARED``.

        Returns
        -------
        x, spherical, target : torch.Tensor
            Shapes (n, 4, NRADII), (n,) and (n,).
        '''
        rng, device, k = self.rng, self.model.device, n // SHARED
        a = log_uniform(rng, A_P, k)
        c = log_uniform(rng, CONTRAST, k)
        z = np.maximum(log_uniform(rng, Z_UM, k) / PIXEL, 1.2 * a / PIXEL)
        s = rng.uniform(-LIMIT, LIMIT, (k, SHARED))
        clean = self.model(z, a, N_M + c, s)
        j = torch.as_tensor(rng.integers(len(self.res), size=len(clean)),
                            device=device)
        profile, m = clean + self.res[j], self.m[j]
        hit = torch.as_tensor(rng.random(len(clean)) < self.saturated,
                              device=device)
        m = torch.where(hit[:, None], saturate(profile, m), m)

        def tensor(v: np.ndarray) -> torch.Tensor:
            return torch.as_tensor(v, dtype=torch.float32, device=device)

        return (profile_features(profile, m, PIXEL), tensor(s.ravel()),
                tensor(np.repeat(np.log(z), SHARED)))


def evaluate(net: HeightNet, val: dict, model: AberratedModel,
             chunk: int) -> dict:
    '''Errors of the height for the validation particles

    Parameters
    ----------
    net : HeightNet
        The network, which is left in training mode.
    val : dict
        Validation profiles, from
        :func:`CATCH.customization.training.estimator.measure`.
    model : AberratedModel
        Computes the clean profiles.
    chunk : int
        Particles evaluated at once.

    Returns
    -------
    record : dict
        For each aberration and band of heights, the number of particles
        away from edges and neighbors ``n``, and the median and the 95th
        percentile of the relative error of ``z_p``.
    '''
    net.eval()
    away = (val['edge'] >= 100) & (val['neighbor'] >= 150)
    v = {key: value[away] for key, value in val.items()}
    values = np.array([-LIMIT, -LIMIT / 2, 0., LIMIT / 2, LIMIT])
    errors = []
    with torch.no_grad():
        for i in range(0, len(v['z']), chunk):
            q = {key: value[i:i + chunk] for key, value in v.items()}
            s = np.tile(values, (len(q['z']), 1))
            clean = model(q['z'].astype(float), q['a'].astype(float),
                          q['n'].astype(float), s)
            res, m = (torch.as_tensor(q[key], device=model.device)
                      .repeat_interleave(len(values), 0)
                      for key in ('res', 'm'))
            found = net(profile_features(clean + res, m, PIXEL),
                        torch.as_tensor(s.ravel(), dtype=torch.float32,
                                        device=model.device))
            errors.append(np.abs(
                found.cpu().numpy().reshape(s.shape)
                - np.log(q['z'])[:, None]))
    net.train()
    if not errors:                      # no particle is away from the others
        return {}
    e = np.concatenate(errors)
    z_um = v['z'] * PIXEL
    out = {}
    for j, value in enumerate(values):
        for lo, hi in BANDS:
            g = (z_um >= lo) & (z_um < hi)
            if g.sum():
                out[f'spherical {value:+g}, {lo}-{hi} um'] = dict(
                    n=int(g.sum()), median=float(np.median(e[g, j])),
                    p95=float(np.quantile(e[g, j], .95)))
    return out


def train(out: str | Path, steps: int, init: str | None = None,
          lr: float = 2e-3, batch: int = 512, every: int = 2000,
          scales: tuple[float, float] = (1., 2.5), library_frames: int = 1500,
          validation_frames: int = 120, seed: int = 21,
          shape: tuple[int, int] = (1024, 1280), device: str | None = None,
          saturated: float = .5) -> None:
    '''Train (or fine-tune) the HeightNet; see the module's documentation

    Parameters
    ----------
    out : str | pathlib.Path
        Directory of the model and the logs.  A run that was interrupted there
        is resumed.
    steps : int
        Number of steps, counted from the start of the run.
    init : str | None
        Weights to fine-tune: the name of a model, or a directory.
        Default: None, random weights
    lr : float
        Largest learning rate.  Default: 2e-3
    batch : int
        Profiles in a step, a multiple of ``SHARED``.  Default: 512
    every : int
        Steps between evaluations.  Default: 2000
    scales : tuple of float
        Range of the pixel of the camera in reference pixels.
        Default: (1, 2.5)
    library_frames, validation_frames : int
        Frames of the library, and of the validation at each end of
        ``scales``.  Default: 1500 and 120
    seed : int
        Seed of the frames and the examples.  Default: 21
    shape : tuple of int
        ``(rows, columns)`` of the frames [pixels].  Default: (1024, 1280)
    device : str | None
        Where to train.  Default: None, the fastest available
    saturated : float
        Fraction of the examples that a camera that saturates records.
        Default: 0.5
    '''
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device) if device else default_device()
    ranges = Ranges(**{**LIBRARY.__dict__, 'scales': tuple(scales),
                       'shape': tuple(shape)})
    library = _library(out / 'library.npz', ranges, scales, seed,
                       library_frames, validation_frames, dev)
    val = {k[4:]: v for k, v in library.items() if k.startswith('val_')}
    net = HeightNet().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    state = out / 'state.pt'
    step = restore(net, opt, state, 'height', init, dev)
    configure(out, 'height', steps, init, scales=list(scales),
              spherical=LIMIT)
    chunk = batch // SHARED
    model = AberratedModel(dev, chunk, compile=dev.type != 'cpu')
    batches = Batches(library, model, seed + step, saturated)
    warm = min(500, max(steps // 10, 1))
    start, last, total = time.time(), step, 0.
    while step < steps:
        rate = min(1., (step + 1) / warm) * (
            .01 + .99 * .5 * (1 + math.cos(math.pi * step / steps)))
        for g in opt.param_groups:
            g['lr'] = lr * rate
        x, s, t = batches(batch)
        loss = (net(x, s) - t).abs().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5.)
        opt.step()
        total += float(loss.detach())
        step += 1
        if step % 100 == 0 or step == steps:
            n = step - last
            logger.info('%d loss %.4f %.0f profiles/s', step, total / n,
                        n * batch / (time.time() - start))
            start, last, total = time.time(), step, 0.
        if step % 500 == 0 or step == steps:
            checkpoint(state, net=net.state_dict(), opt=opt.state_dict(),
                       step=step)
        if step % every == 0 or step == steps:
            log_evaluation(out, dict(step=step,
                                     **evaluate(net, val, model, chunk)))
            start, last = time.time(), step
    torch.save(net.state_dict(), out / 'weights.pt')
    seal(out)


def main(argv: list[str] | None = None) -> None:  # pragma: no cover
    '''Train the HeightNet (see the module docstring)

    Parameters
    ----------
    argv : list[str] | None
        Command line.  Default: None, ``sys.argv``
    '''
    parser = argparse.ArgumentParser(
        description=(__doc__ or '').split('\n')[0])
    parser.add_argument('out', help='directory of the model and the logs')
    parser.add_argument('--steps', type=int, default=20000)
    parser.add_argument('--init', default=None,
                        help='fine-tune these weights (a model or a '
                        'directory)')
    parser.add_argument('--lr', type=float, default=2e-3)
    parser.add_argument('--batch', type=int, default=512)
    parser.add_argument('--every', type=int, default=2000)
    parser.add_argument('--scales', type=float, nargs=2, default=(1., 2.5))
    parser.add_argument('--library-frames', type=int, default=1500)
    parser.add_argument('--validation-frames', type=int, default=120)
    parser.add_argument('--seed', type=int, default=21)
    parser.add_argument('--saturated', type=float, default=.5)
    parser.add_argument('--device', default=None)
    a = parser.parse_args(argv)
    show_progress()
    train(a.out, a.steps, a.init, a.lr, a.batch, a.every, tuple(a.scales),
          a.library_frames, a.validation_frames, a.seed, device=a.device,
          saturated=a.saturated)


if __name__ == '__main__':  # pragma: no cover
    main()
