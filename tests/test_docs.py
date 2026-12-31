'''The Python examples of the README and of the guides run as printed

The examples of a page run in order, in one namespace, as a reader would type
them, and in a process of their own.  They use the shipped models and the
example hologram.  A line such as ``raw = ...`` stands for data of the reader,
which are made here.  An example that needs an optional library is skipped if
it is not installed.
'''
import json
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IMAGES = ROOT / 'docs' / 'images'

RST = re.compile(r'^( *)\.\. code-block:: python\n\n((?:\1 +.*\n|\n)+)',
                 re.MULTILINE)
MARKDOWN = re.compile(r'^```python\n(.*?)^```', re.MULTILINE | re.DOTALL)
#: a line that stands for data of the reader
PLACEHOLDER = re.compile(r'^\w+ = \.\.\.( .*)?$', re.MULTILINE)

RUNNER = r'''
import json
import sys
from unittest import mock

import numpy as np
from PIL import Image

raw = np.asarray(Image.open('docs/images/test_image_large.png').convert('L'))
OPTIONAL = 'pylorenzmie', 'onnx', 'cv2', 'numba', 'matplotlib'
try:            # there is no flow.avi: the examples only call the pipeline
    import CATCH.video
except ImportError:
    pass
else:
    CATCH.video.FlowAnalyzer.analyze = lambda self, video: mock.Mock()
    CATCH.video.write = lambda results, directory: None
names = dict(__name__='__main__', raw=raw.astype(float), dark=0.,
             background=np.full(raw.shape, 100.), frames=[raw])
for number, source in enumerate(json.load(sys.stdin), start=1):
    try:
        exec(compile(source, f'<example {number}>', 'exec'), names)
    except ImportError as error:
        if (error.name or '').split('.')[0] not in OPTIONAL:
            raise
        print(f'skipped {number}: {error}', file=sys.stderr)
'''


def examples(path: Path) -> list[str]:
    '''The Python examples of a page, without the placeholders'''
    text = path.read_text(encoding='utf-8')
    found = (MARKDOWN.findall(text) if path.suffix == '.md' else
             [textwrap.dedent(block) for _, block in RST.findall(text)])
    return [PLACEHOLDER.sub('', source) for source in found]


def pages() -> list[Path]:
    '''The pages that have examples'''
    found = [ROOT / 'README.md', *sorted((ROOT / 'docs').rglob('*.rst'))]
    return [page for page in found if examples(page)]


def run_page(page: Path) -> str:
    '''Run the examples of a page; the error, or an empty string'''
    with tempfile.TemporaryDirectory() as folder:
        shutil.copytree(IMAGES, Path(folder) / 'docs' / 'images')
        result = subprocess.run([sys.executable, '-c', RUNNER],
                                input=json.dumps(examples(page)),
                                capture_output=True,
                                text=True,
                                cwd=folder,
                                timeout=240,
                                check=False)
    return result.stderr[-3000:] if result.returncode else ''


class TestExamples(unittest.TestCase):

    def test_the_examples_run(self) -> None:
        with ThreadPoolExecutor(3) as pool:
            errors = list(pool.map(run_page, pages()))
        for page, error in zip(pages(), errors, strict=True):
            with self.subTest(page.name):
                self.assertEqual(error, '')

    def test_every_example_is_found(self) -> None:
        names = {page.name for page in pages()}
        self.assertLessEqual({'README.md', 'index.rst', 'quickstart.rst'},
                             names)
        for page in pages():
            marker = ('```python' if page.suffix == '.md'
                      else '.. code-block:: python')
            count = page.read_text(encoding='utf-8').count(marker)
            self.assertEqual(len(examples(page)), count, page.name)


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
