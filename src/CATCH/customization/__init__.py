'''Adapting CATCH to an instrument: calibration, training, evaluation, export

``CATCH.customization.training`` trains the Localizer and the Estimator on
synthetic data, and ``CATCH.customization.evaluation`` measures whether a
fit that starts from CATCH's estimates locks on.
``CATCH.customization.calibrate`` measures the spherical aberration of a
microscope, and ``CATCH.customization.export`` writes CATCH to an ONNX file.
None of them is needed to analyze holograms with the shipped models.
'''
