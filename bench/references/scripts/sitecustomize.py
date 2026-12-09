# sitecustomize.py (GH200 only, OpenDDE env): OpenDDE 1.1.1's opendde/utils/environment.py refuses cuEquivariance when
# platform.machine() != "x86_64", although cuEquivariance publishes and runs aarch64 builds. This gives THAT module alone
# a `platform` whose machine() reads "x86_64"; every other module, and OpenDDE's files, are untouched.
import importlib.abc, importlib.machinery, platform as _platform, sys, types

class _X86Platform(types.ModuleType):
    def __getattr__(self, name):
        return getattr(_platform, name)
    def machine(self):
        return "x86_64"

_TARGET = "opendde.utils.environment"

class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != _TARGET:
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec is None or spec.loader is None:
            return spec
        orig = spec.loader.exec_module
        def exec_module(module):
            orig(module)
            module.platform = _X86Platform("platform")
            print("[sitecustomize] opendde.utils.environment sees platform.machine()=x86_64 (aarch64 host)", file=sys.stderr)
        spec.loader.exec_module = exec_module
        return spec

sys.meta_path.insert(0, _Finder())
