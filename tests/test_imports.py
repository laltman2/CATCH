'''Every module can be the first one that a program imports

Another test may import the package in an order that hides a cycle, so each
module is imported here in an interpreter of its own, a few side by side.  A
module that needs pylorenzmie is skipped if it is not installed.
'''
import pkgutil
import subprocess
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor

import CATCH


def modules() -> list[str]:
    '''The names of the package and of all its modules'''
    return ['CATCH', *(info.name for info in
                       pkgutil.walk_packages(CATCH.__path__, 'CATCH.'))]


def first_import(module: str) -> tuple[str, str]:
    '''Import a module in a new interpreter; the error, or an empty string'''
    result = subprocess.run([sys.executable, '-I', '-c', f'import {module}'],
                            capture_output=True,
                            text=True,
                            check=False)
    return module, result.stderr if result.returncode else ''


class TestFirstImport(unittest.TestCase):

    def test_each_module_can_be_imported_first(self) -> None:
        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(first_import, modules()))
        for module, error in results:
            with self.subTest(module=module):
                if "No module named 'pylorenzmie'" in error:
                    self.skipTest('pylorenzmie is not installed')
                if module.startswith('CATCH.video') and (
                        'RadialOptimizer' in error or 'numba' in error):
                    self.skipTest('the video extra is not installed')
                self.assertEqual(error, '')

    def test_the_modules_are_found(self) -> None:
        self.assertLessEqual({'CATCH.lib.fitter', 'CATCH.CATCHapp',
                              'CATCH.customization.training.estimator'},
                             set(modules()))


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
