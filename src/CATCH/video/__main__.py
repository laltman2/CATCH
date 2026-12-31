'''Characterize the particles in a video

``python -m CATCH.video VIDEO OUT --instrument WAVELENGTH MAGNIFICATION N_M``
'''
from __future__ import annotations

import argparse
import logging

import numpy as np

from CATCH.customization.options import (
    add_instrument_option, instrument_from_option)
from CATCH.video import AberratedFlowAnalyzer, FlowAnalyzer, write


def main(argv: list[str] | None = None) -> None:
    '''Write the results of a video in a directory

    Parameters
    ----------
    argv : list[str] | None
        Command line.  Default: None, ``sys.argv``
    '''
    parser = argparse.ArgumentParser(
        prog='python -m CATCH.video',
        description=(__doc__ or '').split('\n')[0])
    parser.add_argument('video')
    parser.add_argument('out', help='directory for the results')
    add_instrument_option(parser, '[um], [um per pixel] and the index of the '
                          'medium', required=True)
    parser.add_argument('--dark', type=float, default=None,
                        help='what the camera records without light')
    parser.add_argument('--polarization', type=float, default=0.,
                        help='of the light, from the x axis [rad]')
    parser.add_argument('--spherical', type=float, nargs='?',
                        const=np.nan, default=None,
                        help='spherical aberration of the microscope '
                        '[wavelengths]; without a value, it is measured '
                        'from the video')
    parser.add_argument('--frames', type=int, default=0,
                        help='analyze the first frames only')
    parser.add_argument('--workers', type=int, default=8,
                        help='processes for the fits')
    a = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    instrument = instrument_from_option(a.instrument)
    assert instrument is not None
    kind = FlowAnalyzer if a.spherical is None else AberratedFlowAnalyzer
    if a.spherical is not None and np.isfinite(a.spherical):
        instrument['spherical'] = a.spherical
    analyzer = kind(instrument, a.dark, a.polarization, a.workers)
    results = analyzer.analyze(a.video, a.frames)
    print(write(results, a.out))


if __name__ == '__main__':  # pragma: no cover
    main()
