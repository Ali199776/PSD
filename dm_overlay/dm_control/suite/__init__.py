"""Overlay shim: lets us override individual tasks (reacher.py, etc.)
   while still importing everything else from the wheel's dm_control.suite."""
from pkgutil import extend_path
from importlib import machinery, util
from pathlib import Path

# merge overlay + wheel paths
__path__ = extend_path(__path__, __name__)

# find wheel's original __init__.py (first other directory in __path__)
wheel_init = next(
    p for p in __path__
    if Path(p) != Path(__file__).parent and Path(p, '__init__.py').is_file()
)
wheel_init = Path(wheel_init, '__init__.py')

# execute it inside this module's namespace
loader = machinery.SourceFileLoader(__name__, str(wheel_init))
spec = util.spec_from_loader(loader.name, loader)
module = util.module_from_spec(spec)
loader.exec_module(module)
globals().update(module.__dict__)
