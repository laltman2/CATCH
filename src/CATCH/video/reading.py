'''Reads the gray levels of a video

FFmpeg decodes the video: the programs ``ffmpeg`` and ``ffprobe`` have to be
installed.  A video in color, as most codecs write it, is read as its
luminance, without a conversion of the levels.
'''
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

#: the level at which an 8-bit camera is taken to be saturated, and that of
#: a video whose levels end at 235
SATURATED, LIMITED = 250, 235


def _probe(video: Path) -> tuple[int, int, str]:
    '''Rows, columns and format of the pixels'''
    if shutil.which('ffmpeg') is None or shutil.which('ffprobe') is None:
        raise ImportError('reading a video needs FFmpeg (the programs '
                          'ffmpeg and ffprobe)')
    found = subprocess.run(
        ['ffprobe', '-v', 'error', '-select_streams', 'v:0',
         '-show_entries', 'stream=width,height,pix_fmt', '-of', 'json',
         str(video)], capture_output=True, text=True, check=False)
    streams = (json.loads(found.stdout or '{}').get('streams')
               if found.returncode == 0 else None)
    if not streams:
        raise ValueError(f'{video} is not a video that can be read. '
                         f'{found.stderr.strip()}')
    stream = streams[0]
    return stream['height'], stream['width'], stream['pix_fmt']


def read_video(video: str | Path, path: str | Path,
               frames: int = 0) -> tuple[np.memmap, int]:
    '''Write the gray levels of a video into a file

    Parameters
    ----------
    video : str | pathlib.Path
        The video.
    path : str | pathlib.Path
        The file to write, one byte for each pixel.
    frames : int
        Number of frames to read.  Default: 0, all of them.

    Returns
    -------
    levels : numpy.memmap
        The file as an array of ``uint8``, shape (frames, rows, columns).
    saturation : int
        The level at which a pixel counts as saturated.

    Raises
    ------
    ImportError
        If FFmpeg is not installed.
    ValueError
        If the file is not a video, or has no frames.
    '''
    rows, columns, pixels = _probe(Path(video))
    luminance = 'yuv' in pixels
    command = ['ffmpeg', '-v', 'quiet', '-i', str(video)]
    if luminance:
        command += ['-vf', 'extractplanes=y']
    if frames:
        command += ['-frames:v', str(frames)]
    command += ['-f', 'rawvideo', '-pix_fmt', 'gray', '-']
    size, count = rows * columns, 0
    with (subprocess.Popen(command, stdout=subprocess.PIPE) as process,
          open(path, 'wb') as file):
        assert process.stdout is not None
        while len(frame := process.stdout.read(size)) == size:
            file.write(frame)
            count += 1
    if process.returncode or not count:
        raise ValueError(f'no frames could be read from {video}')
    limited = pixels.startswith('yuv') and not pixels.startswith('yuvj')
    return (np.memmap(path, np.uint8, 'r', shape=(count, rows, columns)),
            LIMITED if limited else SATURATED)
