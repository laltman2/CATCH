'''The analyzer for a microscope with spherical aberration

Most microscopes have some: that of an oil-immersion objective that looks
into water, or of an objective whose correction collar does not match the
cover glass.  The particles of the video tell how much
(:class:`CATCH.customization.calibrate.Calibrator`), if it has not been
measured before.
'''
from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from pylorenzmie.analysis import RadialOptimizer
from pylorenzmie.theory import DistortedLorenzMie

from CATCH.customization.calibrate import Calibration, Calibrator
from CATCH.video.FlowAnalyzer import FlowAnalyzer, _spread

logger = logging.getLogger(__name__)

#: frames from which the aberration is measured
FRAMES = 25


class AberratedFlowAnalyzer(FlowAnalyzer):
    '''Characterizes the particles in a video from an aberrated microscope

    Parameters
    ----------
    instrument : mapping
        As for :class:`~CATCH.video.FlowAnalyzer.FlowAnalyzer`, with the
        ``spherical`` of the microscope [wavelengths in vacuum].  Without it,
        each video is measured first.
    **options
        As for :class:`~CATCH.video.FlowAnalyzer.FlowAnalyzer`.

    Attributes
    ----------
    calibration : CATCH.customization.calibrate.Calibration | None
        How the aberration of the last video was measured; None if the
        instrument had it.
    '''

    aberrated = True

    def __init__(self, instrument: Mapping[str, float],
                 *args: Any, **options: Any) -> None:
        super().__init__(instrument, *args, **options)
        self.calibration: Calibration | None = None
        self._given = 'spherical' in self.instrument

    @property
    def corrections(self) -> tuple[str, ...]:  # type: ignore[override]
        '''The aberration, and how it is known'''
        text = ('spherical aberration of '
                f'{self.instrument.get("spherical", 0.):+.2f} wavelengths')
        if self.calibration is not None:
            text += (f' ± {self.calibration.uncertainty:.2f}, measured from '
                     f'{len(self.calibration.particles)} holograms')
        return (text,)

    def optimizer(self) -> RadialOptimizer:
        '''That of an ideal microscope whose rings are moved

        Returns
        -------
        optimizer : pylorenzmie.analysis.RadialOptimizer
        '''
        ideal = super().optimizer()
        model = DistortedLorenzMie(
            spherical=self.instrument.get('spherical', 0.))
        model.instrument.properties = ideal.model.instrument.properties
        return RadialOptimizer(model, radius=ideal.radius,
                               largest=ideal.largest)

    def characterize(self, levels: np.ndarray, saturation: int) -> None:
        '''Measure the aberration, unless the instrument has it

        Parameters
        ----------
        levels, saturation
            As for :meth:`CATCH.video.FlowAnalyzer.FlowAnalyzer.characterize`.

        Raises
        ------
        ValueError
            If no particle can be used.
        '''
        if self._given:
            return
        chosen = levels[_spread(len(levels), FRAMES)]
        images = self.normalize(chosen, self.background(levels))
        calibrator = Calibrator(self.app, self.workers)
        result = calibrator(list(images),
                            saturation=list(chosen >= saturation))
        logger.info('%s', result)
        if not np.isfinite(result.spherical):
            raise ValueError('the spherical aberration cannot be measured: '
                             f'{result.problem}')
        self.calibration = result
        self._use(float(np.clip(result.spherical, -calibrator.limit,
                                calibrator.limit)))

    def _use(self, spherical: float) -> None:
        self.instrument['spherical'] = spherical
        self.app.instrument['spherical'] = spherical

    def _findings(self, p: pd.DataFrame, particles: pd.DataFrame,
                  summary: dict[str, Any]) -> tuple[list[str], list[str]]:
        checks, warnings = super()._findings(p, particles, summary)
        if self.calibration is not None and self.calibration.problem:
            warnings.insert(0, 'The spherical aberration is doubtful: '
                            f'{self.calibration.problem}.')
        return checks, warnings
