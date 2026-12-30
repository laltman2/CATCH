'''Options that several commands of CATCH have in common

An option is here only if it means the same in every command that has it;
one that shares no more than its name belongs to its own command.

``evaluation/detect_images.py`` has a copy of ``--instrument``, because it has
to run with versions of CATCH that do not have this module.
'''
import argparse
from collections.abc import Sequence


def add_instrument_option(parser: argparse.ArgumentParser, text: str,
                          required: bool = False) -> None:
    '''Add ``--instrument`` to a command line

    Parameters
    ----------
    parser : argparse.ArgumentParser
        The parser.  The option is read with :func:`instrument_from_option`.
    text : str
        The help of the option: what the instrument is for.
    required : bool
        The command needs an instrument.  Default: False
    '''
    parser.add_argument('--instrument', type=float, nargs=3, default=None,
                        required=required,
                        metavar=('WAVELENGTH', 'MAGNIFICATION', 'N_M'),
                        help=text)


def instrument_from_option(values: Sequence[float] | None
                           ) -> dict[str, float] | None:
    '''The instrument that ``--instrument`` gave

    Parameters
    ----------
    values : sequence of float | None
        ``args.instrument``.

    Returns
    -------
    instrument : dict | None
        ``wavelength``, ``magnification`` and ``n_m``, or None for the
        reference instrument.
    '''
    if values is None:
        return None
    return dict(zip(('wavelength', 'magnification', 'n_m'),
                    (float(v) for v in values), strict=True))
