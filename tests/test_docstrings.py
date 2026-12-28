'''The public API is documented completely

Every public class, function and method has a docstring.  That of a
function names each of its parameters under ``Parameters``, and says what it
gives back under ``Returns`` (or ``Yields``) unless that is None.  The source
is read and not imported, so the test needs no optional library.  An overload
needs no docstring, and a ``__call__`` that is equivalent to a method can
refer to it.
'''
import ast
import re
import unittest
from collections.abc import Iterator
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent / 'src' / 'CATCH'

Function = ast.FunctionDef | ast.AsyncFunctionDef


def section(doc: str, name: str) -> str | None:
    '''The text of a section of a NumPy-style docstring, or None'''
    found = re.search(rf'^{name}\n-+\n(.*?)(?=^\w[^\n]*\n-+\n|\Z)', doc,
                      re.MULTILINE | re.DOTALL)
    return found.group(1) if found else None


def documented(doc: str) -> set[str]:
    '''The names under ``Parameters``: ``x, y : float`` has two'''
    names: set[str] = set()
    for line in (section(doc, 'Parameters') or '').splitlines():
        if line and not line.startswith(' '):
            names.update(n.strip(' *') for n in
                         line.split(' : ')[0].split(','))
    return names


def is_property(node: Function) -> bool:
    return any('property' in ast.unparse(d) or '.setter' in ast.unparse(d)
               for d in node.decorator_list)


def is_overload(node: Function) -> bool:
    return any(ast.unparse(d) == 'overload' for d in node.decorator_list)


def problems(node: Function) -> list[str]:
    '''What the docstring of a function lacks'''
    doc = ast.get_docstring(node)
    if not doc:
        return ['no docstring']
    if is_property(node) or (node.name == '__call__'
                             and 'Equivalent to :meth:' in doc):
        return []
    a = node.args
    every = [*a.posonlyargs, *a.args, *a.kwonlyargs, a.vararg, a.kwarg]
    names = [x.arg for x in every if x and x.arg not in ('self', 'cls')]
    found = [f'parameter {name}' for name in names
             if name not in documented(doc)]
    returns = ast.unparse(node.returns) if node.returns else 'None'
    if returns != 'None' and not (section(doc, 'Returns')
                                  or section(doc, 'Yields')):
        found.append('Returns')
    return found


def missing(body: list[ast.stmt], prefix: str = '') -> Iterator[str]:
    '''The public items of a module or class that are not documented'''
    for node in body:
        if isinstance(node, ast.ClassDef) and node.name[0] != '_':
            if not ast.get_docstring(node):
                yield f'{prefix}{node.name}: no docstring'
            yield from missing(node.body, f'{prefix}{node.name}.')
        elif isinstance(node, Function) and not is_overload(node) and (
                node.name[0] != '_' or node.name == '__call__'):
            for problem in problems(node):
                yield f'{prefix}{node.name}: {problem}'


class TestTheDetector(unittest.TestCase):

    def found(self, source: str) -> list[str]:
        return list(missing(ast.parse(source).body))

    def test_a_complete_docstring_is_fine(self) -> None:
        self.assertEqual(self.found(
            "def f(x, y, *z) -> int:\n    '''F\n\n    Parameters\n"
            "    ----------\n    x, y : int\n        Two.\n    *z\n"
            "        More.\n\n    Returns\n    -------\n    n : int\n"
            "    '''\n"), [])

    def test_what_is_missing_is_found(self) -> None:
        self.assertEqual(self.found("def f(x) -> int:\n    '''F of x'''\n"),
                         ['f: parameter x', 'f: Returns'])
        self.assertEqual(self.found('class A:\n    def g(self): pass\n'),
                         ['A: no docstring', 'A.g: no docstring'])

    def test_private_names_and_properties_are_exempt(self) -> None:
        self.assertEqual(self.found(
            "def _f(x) -> int: pass\nclass A:\n    '''A'''\n"
            "    @property\n    def p(self) -> int:\n        '''P'''\n"), [])

    def test_an_alias_of_a_method_refers_to_it(self) -> None:
        self.assertEqual(self.found(
            "class A:\n    '''A'''\n    def __call__(self, x) -> int:\n"
            "        '''Equivalent to :meth:`g`'''\n"), [])


class TestDocstrings(unittest.TestCase):

    def test_the_public_api_is_documented(self) -> None:
        found = [f'{path.relative_to(PACKAGE)}: {item}'
                 for path in sorted(PACKAGE.rglob('*.py'))
                 for item in missing(ast.parse(path.read_text()).body)]
        self.assertEqual(found, [], 'incomplete docstrings:\n  '
                         + '\n  '.join(found))


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
