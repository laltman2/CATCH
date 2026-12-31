'''Writes the results of a video as tables, a report and a figure'''
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from CATCH.video.FlowAnalyzer import Results

BLUE, GRAY, FAINT = '#2a78d6', '#777777', '#aaaaaa'


def write(results: Results, directory: str | Path) -> Path:
    '''Write the results of a video

    Parameters
    ----------
    results : CATCH.video.FlowAnalyzer.Results
        From :meth:`CATCH.video.FlowAnalyzer.FlowAnalyzer.analyze`.
    directory : str | pathlib.Path
        Where to write ``particles.csv``, ``fits.csv``, ``detections.csv``,
        ``summary.json``, ``report.md`` and ``summary.png``.  It is made if
        there is none.

    Returns
    -------
    report : pathlib.Path
        ``report.md``.
    '''
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    particles = results.particles
    if 'alternatives' in particles:
        particles = particles.assign(alternatives=[
            json.dumps(a) if isinstance(a, list) else ''
            for a in particles.alternatives])
    particles.to_csv(path / 'particles.csv', index=False)
    results.fits.to_csv(path / 'fits.csv', index=False)
    results.detections.to_csv(path / 'detections.csv', index=False)
    (path / 'summary.json').write_text(
        json.dumps(results.summary, indent=1), encoding='utf-8')
    draw(results, path / 'summary.png')
    report = path / 'report.md'
    report.write_text(describe(results), encoding='utf-8')
    return report


def describe(results: Results) -> str:
    '''The report

    Parameters
    ----------
    results : CATCH.video.FlowAnalyzer.Results
        The results of a video.

    Returns
    -------
    text : str
        In Markdown.
    '''
    s, q = results.summary, results.particles
    status = ', '.join(f'{number} {name}'
                       for name, number in s['status'].items())
    lines = [
        f'# {s["video"]}', '',
        f'{s["frames"]} frames, {s["detections"]} detections, '
        f'{s["particles"]} particles: {status}.  Flow: '
        f'{abs(s["speed"]):.1f} pixels per frame along {s["axis"]}.', '',
        f'Analyzer: {s["analyzer"]}.  Corrections: '
        f'{"; ".join(s["corrections"]) or "none"}.', '',
        '## Checks', '', *[f'- {text}' for text in s['checks']], '',
        '## Warnings', '',
        *([f'- {text}' for text in s['warnings']] or ['None.']), '']
    ok = (q.status == 'ok').to_numpy()
    if ok.any():
        lines += ['## Particles marked ok', '',
                  '| | 10% | 25% | median | 75% | 90% |',
                  '|---|---|---|---|---|---|']
        for text, name, digits in (
                ('radius [µm]', 'a_p', 3), ('refractive index', 'n_p', 4),
                ('error of the radius [µm]', 'da_p', 3),
                ('error of the index', 'dn_p', 4)):
            values = np.quantile(q[name].to_numpy(float)[ok],
                                 [.1, .25, .5, .75, .9])
            row = ' | '.join(f'{v:.{digits}f}' for v in values)
            lines.append(f'| {text} | {row} |')
        lines.append('')
    flags = Counter(
        name for text, state in zip(q['flags'], q.status, strict=True)
        if state != 'no fit' for name in text.split())
    if flags:
        lines += ['## Flags', '',
                  *[f'- {name}: {number}'
                    for name, number in flags.most_common()], '']
    lines += ['![Summary](summary.png)', '']
    return '\n'.join(lines)


def draw(results: Results, path: str | Path) -> None:
    '''Draw the radius and the refractive index of the particles

    Parameters
    ----------
    results : CATCH.video.FlowAnalyzer.Results
        The results of a video.
    path : str | pathlib.Path
        The image to write.
    '''
    from matplotlib.figure import Figure
    q = results.particles
    if 'a_p' not in q:
        q = q.assign(a_p=np.nan, n_p=np.nan, da_p=np.nan, dn_p=np.nan)
    good, bad = q[q.status == 'ok'], q[q.status == 'doubtful']
    figure = Figure(figsize=(14, 10), facecolor='white')
    rows = figure.add_gridspec(2, 1, height_ratios=[1.6, 1], hspace=.28)
    top = rows[0].subgridspec(1, 2, wspace=.2)
    plane, sizes = (figure.add_subplot(top[i]) for i in (0, 1))
    for axes in (plane, sizes):
        axes.spines[['top', 'right']].set_visible(False)
        axes.tick_params(colors=GRAY)
        axes.set_xlabel('radius [µm]')
    plane.set_ylabel('refractive index')
    plane.grid(color='#eeeeee')
    plane.set_axisbelow(True)
    plane.scatter(bad.a_p, bad.n_p, s=16, facecolors='none',
                  edgecolors=FAINT, lw=.8, label=f'doubtful ({len(bad)})')
    if len(good):
        plane.errorbar(good.a_p, good.n_p, good.dn_p, good.da_p, fmt='none',
                       ecolor=BLUE, alpha=.25, lw=1)
        plane.scatter(good.a_p, good.n_p, s=22, color=BLUE,
                      edgecolors='white', lw=.5, label=f'ok ({len(good)})',
                      zorder=3)
        low, high = good.n_p.quantile([.01, .99])
        medium = results.summary['instrument']['n_m']
        plane.set_ylim(max(low - .05, medium - .01), high + .06)
        largest = good.a_p.quantile(.995)
        plane.set_xlim(0., 1.15 * largest)
        sizes.hist(good.a_p, bins=np.linspace(0., 1.05 * largest, 36),
                   color=BLUE, edgecolor='white')
    plane.legend(frameon=False)
    sizes.set_ylabel('particles')
    sizes.set_title('Each particle marked ok, counted once', loc='left',
                    fontsize=11)
    table = q.set_index('particle')
    cells = rows[1].subgridspec(1, 8, wspace=.05)
    for i, (k, image) in enumerate(results.crops.items()):
        axes = figure.add_subplot(cells[i])
        axes.imshow(image, cmap='gray', vmin=.5, vmax=1.5)
        axes.axis('off')
        row: pd.Series = table.loc[k]
        flags = '\n'.join(str(row['flags'] or 'ok').split())
        axes.set_title(f'{row.a_p:.2f} µm, {row.n_p:.3f}\n{flags}',
                       fontsize=9)
    figure.savefig(path, dpi=80, bbox_inches='tight')
