'''From a video of particles to their sizes and refractive indexes

Needs the ``video`` extra.  ``import CATCH`` does not load this package.
'''
from CATCH.video.FlowPipeline import FlowPipeline, Results
from CATCH.video.report import write

__all__ = ['FlowPipeline', 'Results', 'write']
