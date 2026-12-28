'''Train the detector of the Localizer on synthetic frames

Usage::

    python -m CATCH.customization.training.localizer OUT --steps 20000
    python -m CATCH.customization.training.localizer OUT --steps 8000 \
        --init default

The network (:class:`CATCH.lib.networks.DetectorNet`) learns a heatmap of the
centers (a focal loss on Gaussian peaks, as in CenterNet) and the position
of each center inside its cell of 4 pixels (an L1 loss at the cells of the
centers).  The frames are made on the fly
(:mod:`CATCH.customization.training.frames`),
with pixels of 1 to 2.5 reference pixels unless ``--scales`` says
otherwise.  ``--init`` starts from trained weights (a model name such as
``default``, or a directory) to fine-tune them, which takes a fraction of
the steps.

``OUT`` receives ``weights.pt`` and ``configuration.json`` (a model that
``Localizer(OUT)`` loads), ``state.pt`` (to resume an interrupted run:
run the same command again) and ``eval.jsonl``: recall, false detections
and the median error of the centers on fixed validation frames at both
ends of the range of scales.  The shipped model took 20,000 steps of 4
frames from scratch and 8,000 more to fine-tune the offsets, about 4 hours
on an Apple M-series GPU with ``PYLORENZMIE_BACKEND=torch``.
'''
from __future__ import annotations

import argparse
import logging
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from CATCH.customization.evaluation.matching import match
from CATCH.customization.training.common import (
    checkpoint, configure, log_evaluation, restore, seal, show_progress)
from CATCH.Localizer import default_device
from CATCH.lib.networks import STRIDE, DetectorNet, grid_shape, peaks
from CATCH.customization.training.frames import Frames, Ranges

logger = logging.getLogger(__name__)

#: width of the Gaussian peak of a center [cells]
SIGMA = 1.5
#: seeds of the validation frames, one per end of the range of scales
VALIDATION_SEEDS = (7600, 7601)
#: a detection belongs to a particle within this distance [pixels]
GATE = 15.


def targets(centers: list[np.ndarray], shape: tuple[int, int],
            device: torch.device) -> tuple[torch.Tensor, ...]:
    '''Heatmaps (B, h, w), offsets (B, 2, h, w) and their mask (B, h, w)

    The heatmap is a Gaussian around each center, exactly 1 in the cell
    of the center; the offset is the position of the center in that cell.

    Parameters
    ----------
    centers : list[numpy.ndarray]
        For each image, the centers ``(x, y)`` [pixels], of shape ``(N, 2)``.
    shape : tuple of int
        ``(rows, columns)`` of the images [pixels].
    device : torch.device
        Where the targets are made.

    Returns
    -------
    heat, offset, mask : torch.Tensor
        The mask is 1 in the cells that hold a center.
    '''
    h, w = grid_shape(shape)
    heat = torch.zeros(len(centers), h, w, device=device)
    offset = torch.zeros(len(centers), 2, h, w, device=device)
    mask = torch.zeros(len(centers), h, w, device=device)
    yy = (torch.arange(h, device=device) * STRIDE + 1.5) / STRIDE
    xx = (torch.arange(w, device=device) * STRIDE + 1.5) / STRIDE
    for i, c in enumerate(centers):
        for x, y in c:
            g = torch.exp(-((xx - x / STRIDE) ** 2)[None] / (2 * SIGMA ** 2)
                          - ((yy - y / STRIDE) ** 2)[:, None]
                          / (2 * SIGMA ** 2))
            j = min(int(y // STRIDE), h - 1)
            k = min(int(x // STRIDE), w - 1)
            g[j, k] = 1.
            heat[i] = torch.maximum(heat[i], g)
            offset[i, 0, j, k] = min(max(x / STRIDE - k, 0.), 1.)
            offset[i, 1, j, k] = min(max(y / STRIDE - j, 0.), 1.)
            mask[i, j, k] = 1.
    return heat, offset, mask


def focal(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    '''The focal loss of CenterNet, per center

    Parameters
    ----------
    logits : torch.Tensor
        Output of the network.
    target : torch.Tensor
        Heatmap of the same shape, exactly 1 at the centers.

    Returns
    -------
    loss : torch.Tensor
        The sum over the cells, divided by the number of centers.
    '''
    p = torch.sigmoid(logits).clamp(1e-5, 1 - 1e-5)
    hit = target >= 1
    loss = torch.where(hit, -(1 - p) ** 2 * torch.log(p),
                       -(1 - target) ** 4 * p ** 2 * torch.log(1 - p))
    return loss.sum() / hit.sum().clamp(min=1)


def validation(ranges: Ranges, count: int) -> dict[float, tuple]:
    '''Fixed frames at both ends of the range of scales

    Parameters
    ----------
    ranges : Ranges
        What the frames contain.
    count : int
        Number of frames at each end.

    Returns
    -------
    frames : dict
        For each scale, the list of the images and that of their particles.
    '''
    out = {}
    for seed, scale in zip(VALIDATION_SEEDS, ranges.scales, strict=True):
        frames = Frames(seed, ranges)
        made = [frames.frame(scale) for _ in range(count)]
        out[scale] = ([m[0] for m in made], [m[1] for m in made])
    return out


def score(net: DetectorNet, images: list[np.ndarray], truths: list,
          device: torch.device, threshold: float
          ) -> dict[str, float | None]:
    '''Recall, false detections and the errors of the centers

    Parameters
    ----------
    net : DetectorNet
        The network.
    images : list[numpy.ndarray]
        Normalized holograms of one shape.
    truths : list[pandas.DataFrame]
        The particles of each image, with ``x_p`` and ``y_p`` [pixels].
    device : torch.device
        Where the network runs.
    threshold : float
        Least score of a detection.

    Returns
    -------
    record : dict
        ``recall``, the number of ``false`` detections, the median error of the
        centers ``center_median`` [pixels] (None if nothing was found) and the
        number of errors above 2 pixels, ``center_over2``.
    '''
    errors, found, total, false = [], 0, 0, 0
    for k in range(0, len(images), 4):
        batch = torch.from_numpy(np.stack(images[k:k + 4])).to(device)
        with torch.no_grad():
            xs, ys, vs = peaks(net, batch)
        for x, y, v, t in zip(xs, ys, vs, truths[k:k + 4], strict=True):
            keep = v >= threshold
            detections = np.column_stack([x[keep], y[keep]])
            m = match(t[['x_p', 'y_p']].to_numpy(), detections, GATE)
            found += len(m.truth)
            total += len(t)
            false += int(keep.sum()) - len(m.truth)
            errors.extend(np.asarray(m.distance, float).tolist())
    e = np.array(errors)
    return dict(recall=found / max(total, 1), false=false,
                center_median=float(np.median(e)) if len(e) else None,
                center_over2=int((e > 2).sum()))


def _learn(net: DetectorNet, opt: torch.optim.Optimizer, sched: Any,
           frames: Frames, batch: int, shape: tuple[int, int],
           device: torch.device, offset_weight: float
           ) -> tuple[float, float]:
    '''One step: a batch of frames, the losses of the heatmap and offsets'''
    net.train()
    made = [frames.frame() for _ in range(batch)]
    images = torch.from_numpy(np.stack([m[0] for m in made])).to(device)
    centers = [m[1][['x_p', 'y_p']].to_numpy() for m in made]
    heat, offset = net(images)
    th, to, mask = targets(centers, shape, device)
    lh = focal(heat, th)
    lo = ((offset - to).abs().sum(1) * mask).sum() / mask.sum().clamp(min=1)
    loss = lh + offset_weight * lo
    opt.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(net.parameters(), 5.)
    opt.step()
    sched.step()
    return float(lh.detach()), float(lo.detach())


def train(out: str | Path, steps: int, init: str | None = None,
          lr: float | None = None, batch: int = 4, every: int = 1000,
          ranges: Ranges | None = None, seed: int = 7900, nval: int = 40,
          offset_weight: float = 1., threshold: float = .35,
          device: str | None = None) -> None:
    '''Train (or fine-tune) the detector; see the module's documentation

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
    lr : float | None
        Largest learning rate.  Default: None, which is 1e-3, or 3e-4 with
        ``init``
    batch : int
        Frames in a step.  Default: 4
    every : int
        Steps between evaluations.  Default: 1000
    ranges : Ranges | None
        What the frames contain.  Default: None, ``Ranges()``
    seed : int
        Seed of the frames.  Default: 7900
    nval : int
        Validation frames at each end of the range of scales.  Default: 40
    offset_weight : float
        Weight of the loss of the offsets.  Default: 1
    threshold : float
        Least score of a detection, for the evaluations and the configuration
        of the model.  Default: 0.35
    device : str | None
        Where to train.  Default: None, the fastest available
    '''
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ranges = ranges or Ranges()
    dev = torch.device(device) if device else default_device()
    net = DetectorNet().to(dev)
    lr = lr if lr is not None else (3e-4 if init else 1e-3)
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-4)
    warm = min(300, max(steps // 10, 1))

    def rate(s: int) -> float:
        if s < warm:
            return (s + 1) / warm
        u = (s - warm) / max(steps - warm, 1)
        return .01 + .99 * .5 * (1 + math.cos(math.pi * min(u, 1)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, rate)
    state = out / 'state.pt'
    step = restore(net, opt, state, 'localizer', init, dev, sched)
    configure(out, 'localizer', steps, init, scales=list(ranges.scales),
              threshold=threshold)
    val = validation(ranges, nval)
    frames = Frames(seed + step, ranges)
    t, seen, totals = time.time(), 0, np.zeros(2)
    while step < steps:
        lh, lo = _learn(net, opt, sched, frames, batch, ranges.shape, dev,
                        offset_weight)
        step += 1
        seen += batch
        totals += (lh, lo)
        if step % 100 == 0 or step == steps:
            n = 100 if step % 100 == 0 else step % 100
            logger.info('%d heat %.3f offset %.3f %.1f frames/s',
                        step,
                        totals[0] / n,
                        totals[1] / n,
                        seen / (time.time() - t))
            t, seen, totals = time.time(), 0, np.zeros(2)
        if step % 500 == 0 or step == steps:
            checkpoint(state, net=net.state_dict(), opt=opt.state_dict(),
                       sched=sched.state_dict(), step=step)
        if step % every == 0 or step == steps:
            net.eval()
            r: dict = dict(step=step)
            for scale, (ims, ts) in val.items():
                r[f'scale {scale:g}'] = score(net, ims, ts, dev, threshold)
            log_evaluation(out, r)
            t, seen = time.time(), 0
    torch.save(net.state_dict(), out / 'weights.pt')
    seal(out)


def main(argv: list[str] | None = None) -> None:  # pragma: no cover
    '''Train the Localizer (see the module docstring)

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
    parser.add_argument('--lr', type=float, default=None,
                        help='learning rate (1e-3, or 3e-4 with --init)')
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--every', type=int, default=1000)
    parser.add_argument('--scales', type=float, nargs=2, default=(1., 2.5))
    parser.add_argument('--shape', type=int, nargs=2, default=(1024, 1280))
    parser.add_argument('--seed', type=int, default=7900)
    parser.add_argument('--nval', type=int, default=40)
    parser.add_argument('--device', default=None)
    a = parser.parse_args(argv)
    show_progress()
    train(a.out, a.steps, a.init, a.lr, a.batch, a.every,
          Ranges(shape=tuple(a.shape), scales=tuple(a.scales)), a.seed,
          a.nval, device=a.device)


if __name__ == '__main__':  # pragma: no cover
    main()
