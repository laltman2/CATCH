'''From a video of particles to their sizes and refractive indexes

Needs the ``video`` extra.  ``import CATCH`` does not load this package.
'''
from CATCH.video.AberratedFlowAnalyzer import AberratedFlowAnalyzer
from CATCH.video.FlowAnalyzer import FlowAnalyzer, Results
from CATCH.video.report import write

__all__ = ['AberratedFlowAnalyzer', 'FlowAnalyzer', 'Results', 'write']
