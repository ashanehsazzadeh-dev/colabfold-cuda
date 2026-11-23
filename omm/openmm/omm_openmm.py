"""omm as an OpenMM force on the CUDA platform.

    import omm_openmm
    omm_openmm.load()                                   # the plugin (omm/openmm/lib), once a process
    i, nb = next((i, f) for i, f in enumerate(system.getForces()) if isinstance(f, openmm.NonbondedForce))
    system.addForce(omm_openmm.NonbondedForce(nb)); system.removeForce(i)

The NonbondedForce (PME, a rectangular box, no switching function) is replaced by omm's ESP electrostatics with the
same LJ and exceptions. Integrators, constraints, barostats and the other forces are OpenMM's own. skin, skin_h (nm) and
overflow (atoms) tune omm's pair list; left out, they are chosen from the system's size. One such force per process.
"""
import os, re
import openmm

LIB = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'lib')
_loaded = False

def load():
    global _loaded
    if _loaded: return
    if not os.path.exists(os.path.join(LIB, 'libOmmPlugin.so')): raise RuntimeError(f'no plugin in {LIB}: run omm/openmm/build.sh')
    openmm.Platform.loadPluginsFromDirectory(LIB)
    failures = openmm.Platform.getPluginLoadFailures()
    if failures: raise RuntimeError('the omm plugin did not load: ' + '; '.join(failures))
    _loaded = True

def NonbondedForce(force, skin=None, skin_h=None, overflow=None):
    """an OmmNonbondedForce standing in for `force` (an openmm.NonbondedForce): its XML under omm's type"""
    load()
    xml = openmm.XmlSerializer.serialize(force)
    head, n = re.subn(r'type="NonbondedForce"', 'type="OmmNonbondedForce"', xml, count=1)
    if n != 1: raise ValueError('not a NonbondedForce')
    extra = (f' ommSkin="{-1 if skin is None else skin}" ommSkinH="{-1 if skin_h is None else skin_h}"'
             f' ommOverflow="{-1 if overflow is None else int(overflow)}"')
    head = head.replace('type="OmmNonbondedForce"', 'type="OmmNonbondedForce"' + extra, 1)
    return openmm.XmlSerializer.deserialize(head)
