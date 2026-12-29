'''Export CATCH to one ONNX file, for use without PyTorch

The file takes a normalized frame and returns a row for each particle:
:data:`COLUMNS`.  It runs in OpenCV 5 (``cv2.dnn``) and in ONNX Runtime.
It holds the two networks and what joins them: the peaks of the heatmap, the
refinement of the centers, and the radial profiles.  It leaves out the
Lorenz-Mie model with which the :class:`~CATCH.Estimator.Estimator` checks
its candidates, so it returns the candidate that the network prefers, which is
less accurate, and no starts for a fit.

.. code-block:: sh

   python -m CATCH.customization.export catch.onnx --shape 1024 1280

A file is for one shape of the frame and one instrument.  Needs the ``onnx``
extra.
'''
import argparse
import copy
import json
import logging
import warnings
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from CATCH.Estimator import Estimator
from CATCH.lib.aberration import spherical_of
from CATCH.lib.instruments import from_reference, pixel_ratio
from CATCH.lib.networks import (CENTER, RADII, STRIDE, DetectorNet,
                                ProfileNet, profile_features)
from CATCH.lib.profiles import MINCOUNT
from CATCH.Localizer import Localizer

logger = logging.getLogger(__name__)

#: the columns of the output, as in the results of ``CATCHapp``
COLUMNS = ('x_p', 'y_p', 'confidence', 'z_p', 'a_p', 'n_p')
#: names of the input and of the output of the file
INPUT, OUTPUT = 'image', 'particles'
#: version of the ONNX operators
OPSET = 18
#: directions sampled on each ring
ANGLES = 1024
#: rings that refine a center (a radius of 256 reference pixels)
RINGS = 128
#: times that a center is refined
STEPS = 2
#: rows of the output, the ``count`` of the shipped Localizer
COUNT = 40
#: how far the pixel may be outside the range of the networks (CATCH resizes
#: such a frame, and the file does not)
TOLERANCE = .05


def as_2d(net: ProfileNet) -> nn.Module:
    '''A copy of a ProfileNet whose convolutions are two-dimensional

    The results are the same.  OpenCV does not normalize the groups of
    one-dimensional data.

    Parameters
    ----------
    net : ProfileNet
        The network of the Estimator.

    Returns
    -------
    net : torch.nn.Module
        Takes and returns what ``net`` does.
    '''
    def convert(module: nn.Module) -> None:
        for name, child in module.named_children():
            if not isinstance(child, nn.Conv1d):
                convert(child)
                continue
            new = nn.Conv2d(child.in_channels, child.out_channels,
                            (1, child.kernel_size[0]),
                            stride=(1, child.stride[0]),
                            padding=(0, int(child.padding[0])),
                            dilation=(1, child.dilation[0]),
                            groups=child.groups,
                            bias=child.bias is not None)
            new.weight = nn.Parameter(child.weight.detach()[:, :, None])
            if child.bias is not None:
                new.bias = nn.Parameter(child.bias.detach())
            setattr(module, name, new)

    net = copy.deepcopy(net)
    convert(net.body)
    net.body.insert(0, nn.Unflatten(1, (4, 1)))
    return net


class Pipeline(nn.Module):
    '''CATCH in one network, without the check by the Lorenz-Mie theory

    Parameters
    ----------
    detector : DetectorNet
        The network of the Localizer.
    estimator : ProfileNet
        The network of the Estimator.
    instrument, reference : mapping
        ``wavelength`` and ``magnification`` [um] and ``n_m`` of the
        microscope, and of the one that the networks were trained for.
    count : int
        Number of rows of the output.  Default: :data:`COUNT`
    angles : int
        Directions sampled on each ring.  Default: :data:`ANGLES`
    '''

    def __init__(self, detector: DetectorNet, estimator: ProfileNet,
                 instrument: Mapping[str, float],
                 reference: Mapping[str, float],
                 count: int = COUNT, angles: int = ANGLES) -> None:
        super().__init__()
        self.detector = detector
        self.estimator = as_2d(estimator)
        self.count = int(count)
        self.pixel = reference['magnification']
        self.n_ref = reference['n_m']
        theta = (np.arange(angles) + .5) * 2 * np.pi / angles
        radii = RADII / pixel_ratio(instrument, reference)
        #: distance between two rings [pixels of the camera]
        self.step = float(radii[1] - radii[0])
        self.cos: torch.Tensor
        self.sin: torch.Tensor
        self.dx: torch.Tensor
        self.dy: torch.Tensor
        self.fewest: torch.Tensor
        self.center: torch.Tensor
        self.units: torch.Tensor
        for name, value in dict(
                cos=np.cos(theta), sin=np.sin(theta),
                dx=np.outer(radii, np.cos(theta)),
                dy=np.outer(radii, np.sin(theta)),
                # samples inside the frame for a ring to count
                fewest=np.maximum(MINCOUNT * angles / np.minimum(
                    2 * np.pi * radii, angles), 1.),
                center=np.asarray(CENTER),
                units=np.asarray(from_reference(1., 1., 1., instrument,
                                                reference))).items():
            self.register_buffer(
                name, torch.as_tensor(value, dtype=torch.float32))

    def sample(self, image: torch.Tensor, x: torch.Tensor, y: torch.Tensor,
               rings: int) -> tuple[torch.Tensor, torch.Tensor]:
        '''The nearest pixels on the first rings around each center

        Parameters
        ----------
        image : torch.Tensor
            The frame, shape (H, W).
        x, y : torch.Tensor
            Centers [pixels], shape (P,).
        rings : int
            Number of rings.

        Returns
        -------
        values, inside : torch.Tensor
            Shape (P, rings, angles): the pixels, and 1 where they are
            inside the frame (0 elsewhere).
        '''
        height, width = image.shape
        ix = torch.round(x[:, None, None] + self.dx[:rings])
        iy = torch.round(y[:, None, None] + self.dy[:rings])
        inside = ((ix >= 0) & (ix <= width - 1)
                  & (iy >= 0) & (iy <= height - 1)).to(image.dtype)
        index = (iy.clamp(0, height - 1).to(torch.int64) * width
                 + ix.clamp(0, width - 1).to(torch.int64))
        return image.reshape(-1)[index], inside

    def refine(self, image: torch.Tensor, x: torch.Tensor, y: torch.Tensor
               ) -> tuple[torch.Tensor, torch.Tensor]:
        '''Centers about which the holograms are most symmetric

        About a center that is off by a small ``d``, the hologram is
        ``b(r) - b'(r) (d . u)`` in the direction ``u``, where ``b`` is its
        profile: ``d`` is a linear fit.  It replaces
        :func:`CATCH.Localizer.symmetry_center`, whose Fourier transforms
        OpenCV does not have.

        Parameters
        ----------
        image : torch.Tensor
            The frame, shape (H, W).
        x, y : torch.Tensor
            Centers [pixels], shape (P,).

        Returns
        -------
        x, y : torch.Tensor
            The centers, moved by at most 1 pixel.
        '''
        v, inside = self.sample(image, x, y, RINGS)
        n = inside.sum(2, keepdim=True)
        full = (n >= v.shape[2] / 2).to(v.dtype)
        n = n.clamp(min=1)

        def mean(q: torch.Tensor) -> torch.Tensor:
            return (q * inside).sum(2, keepdim=True) / n

        b = mean(v)
        slope = torch.cat([b[:, 1:2] - b[:, :1],
                           (b[:, 2:] - b[:, :-2]) / 2,
                           b[:, -1:] - b[:, -2:-1]], 1) / self.step * full
        gx, gy = slope * self.cos, slope * self.sin
        gx, gy = (gx - mean(gx)) * inside, (gy - mean(gy)) * inside
        e = (b - v) * inside
        xx, xy, yy, xe, ye = ((p * q).sum(2).sum(1) for p, q in (
            (gx, gx), (gx, gy), (gy, gy), (gx, e), (gy, e)))
        det = (xx * yy - xy * xy).clamp(min=1e-12)
        return (x + ((yy * xe - xy * ye) / det).clamp(-1, 1),
                y + ((xx * ye - xy * xe) / det).clamp(-1, 1))

    def profile(self, image: torch.Tensor, x: torch.Tensor, y: torch.Tensor
                ) -> tuple[torch.Tensor, torch.Tensor]:
        '''Median of the hologram on each ring

        As :class:`CATCH.lib.profiles.Profiler` measures it, with fewer
        directions.

        Parameters
        ----------
        image : torch.Tensor
            The frame, shape (H, W).
        x, y : torch.Tensor
            Centers [pixels], shape (P,).

        Returns
        -------
        b, mask : torch.Tensor
            Shape (P, NRADII): the profile, 1 where it is not measured, and
            the mask of the measured radii.
        '''
        v, inside = self.sample(image, x, y, len(RADII))
        n = inside.sum(2)
        # the samples outside the frame are last, whatever their value
        v = torch.where(inside > 0, v, torch.full_like(v, 1e6))
        v = v.topk(v.shape[2], 2, largest=False).values
        middle = torch.floor((n - 1).clamp(min=0) / 2).to(torch.int64)
        b = v.gather(2, middle[:, :, None])[:, :, 0]
        mask = (n >= self.fewest).to(v.dtype)
        return b * mask + (1 - mask), mask

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        '''The particles of a frame

        Parameters
        ----------
        images : torch.Tensor
            One normalized frame, shape (1, 1, H, W).

        Returns
        -------
        particles : torch.Tensor
            Shape (count, 6), the columns :data:`COLUMNS`, in order of the
            confidence.  The rows below the threshold of the Localizer are
            not particles.
        '''
        heat, offsets = self.detector(images[:, 0])
        p = torch.sigmoid(heat)[:, None]
        p = p * (F.max_pool2d(p, 5, 1, 2) == p).to(p.dtype)
        score, i = p.reshape(-1).topk(self.count)
        columns = heat.shape[2]
        row = torch.div(i, columns, rounding_mode='floor')
        ox, oy = offsets[0, 0].reshape(-1)[i], offsets[0, 1].reshape(-1)[i]
        x = ((i - row * columns).to(p.dtype) + ox) * STRIDE
        y = (row.to(p.dtype) + oy) * STRIDE
        image = images[0, 0]
        for _ in range(STEPS):
            x, y = self.refine(image, x, y)
        b, mask = self.profile(image, x, y)
        logs, logits = self.estimator(profile_features(b, mask, self.pixel))
        best = logits.argmax(1)[:, None, None].expand(-1, 1, 3)
        z, a, dn = torch.exp(logs.gather(1, best)[:, 0] / 100
                             + self.center).unbind(1)
        uz, ua, un = self.units.unbind(0)
        return torch.stack([x, y, score, z * uz, a * ua,
                            (self.n_ref + dn) * un], 1)


def export(path: str | Path, shape: tuple[int, int] = (1024, 1280),
           instrument: Mapping[str, float] | None = None, count: int = COUNT,
           lmodel: str | Path | None = None,
           emodel: str | Path | None = None) -> Path:
    '''Write CATCH to an ONNX file

    Parameters
    ----------
    path : str | pathlib.Path
        The file to write.
    shape : tuple of int
        Rows and columns of the frames.  Default: (1024, 1280)
    instrument : mapping | None
        ``wavelength`` and ``magnification`` [um] and ``n_m``.
        Default: None, the reference instrument.
    count : int
        Number of rows of the output: the most particles that can be found
        in a frame; more are lost without a warning.  The time grows with
        it.  Default: :data:`COUNT`
    lmodel, emodel : str | pathlib.Path | None
        Models of the Localizer and of the Estimator, as for ``CATCHapp``.
        Default: None, the shipped models.

    Returns
    -------
    path : pathlib.Path
        The file.  Its metadata have the columns of the output, the
        threshold of the confidence, the shape and the instrument.

    Raises
    ------
    ModuleNotFoundError
        Without the ``onnx`` extra.
    ValueError
        If the pixel of the instrument is outside the range of the models,
        if the instrument has a spherical aberration, which the file cannot
        correct, or if the frame has fewer places for a particle than
        ``count``.
    '''
    localizer = Localizer(lmodel, 'cpu')
    estimator = Estimator(emodel, 'cpu', compile=False)
    instrument = dict(instrument or estimator.reference)
    if spherical_of(instrument):
        raise ValueError('the file cannot correct a spherical aberration: '
                         'use CATCHapp')
    ratio = pixel_ratio(instrument, estimator.reference)
    low, high = localizer.scales
    if not low * (1 - TOLERANCE) <= ratio <= high * (1 + TOLERANCE):
        raise ValueError(f'the pixel of the instrument is {ratio:.2f} '
                         f'reference pixels, outside {low} to {high}: use '
                         'CATCHapp, which resizes the frames')
    height, width = (int(side) for side in shape)
    if not 1 <= count <= (height // STRIDE) * (width // STRIDE):
        raise ValueError(f'cannot return {count} particles from a frame '
                         f'of {height} x {width} pixels')
    import onnx

    pipeline = Pipeline(localizer.net, estimator.net, instrument,
                        estimator.reference, count).eval()
    path = Path(path)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')     # the exporter, about itself
        torch.onnx.export(pipeline, (torch.ones(1, 1, height, width),),
                          str(path), input_names=[INPUT],
                          output_names=[OUTPUT], opset_version=OPSET,
                          # the newer exporter crashes on this network
                          dynamo=False)
    model = onnx.load(str(path))
    onnx.helper.set_model_props(model, dict(
        columns=json.dumps(COLUMNS), threshold=str(localizer.threshold),
        shape=json.dumps([height, width]), instrument=json.dumps(instrument)))
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    logger.info('%s: frames of %d x %d, threshold %g', path, height, width,
                localizer.threshold)
    return path


def main(argv: list[str] | None = None) -> None:
    '''Write CATCH to an ONNX file (see the module docstring)

    Parameters
    ----------
    argv : list[str] | None
        Command line.  Default: None, ``sys.argv``
    '''
    parser = argparse.ArgumentParser(
        description=(__doc__ or '').split('\n')[0])
    parser.add_argument('out', help='the ONNX file to write')
    parser.add_argument('--shape', type=int, nargs=2, default=(1024, 1280),
                        metavar=('ROWS', 'COLUMNS'))
    parser.add_argument('--instrument', type=float, nargs=3, default=None,
                        metavar=('WAVELENGTH', 'MAGNIFICATION', 'N_M'),
                        help='[um], [um per pixel] and the index of the '
                        'medium (the reference instrument)')
    parser.add_argument('--count', type=int, default=COUNT,
                        help='the most particles in a frame')
    parser.add_argument('--lmodel', default=None)
    parser.add_argument('--emodel', default=None)
    a = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    instrument = None
    if a.instrument is not None:
        wavelength, magnification, n_m = a.instrument
        instrument = dict(wavelength=wavelength, magnification=magnification,
                          n_m=n_m)
    export(a.out, tuple(a.shape), instrument, a.count, a.lmodel, a.emodel)


if __name__ == '__main__':
    main()
