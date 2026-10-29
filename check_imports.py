# Run from the project root:  python check_imports.py
# Reports every `from light_ml... import name` whose module or name doesn't exist.
import ast
import importlib
import pathlib
import sys

sys.path.insert(0, '.')
problems = []
for path in sorted(pathlib.Path('light_ml').rglob('*.py')):
    tree = ast.parse(path.read_text(encoding = 'utf-8'))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith('light_ml'):
            try:
                module = importlib.import_module(node.module)
            except Exception as err:
                problems.append(f"{path}:{node.lineno}  cannot import module {node.module}  ({type(err).__name__}: {err})")
                continue
            for alias in node.names:
                if not hasattr(module, alias.name):
                    problems.append(f"{path}:{node.lineno}  {node.module} has no name '{alias.name}'")

print('\n'.join(problems) if problems else 'All light_ml imports resolve.')