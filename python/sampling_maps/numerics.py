"""Bind all required scalar scans to the binary32 domain."""

from . import _core
from .domain import bits
from .storage import canonical, require


def certificates_for(domain, previous=None):
    temperature, _, min_p = domain.axes
    greedy = temperature.end == 0
    names = set()
    if temperature.size > 64:
        names.add("expf")
        if temperature.raw(int(temperature.start == 0)) < bits(0.5):
            names.add("expf_tail")
    if not greedy and min_p.grid is None and min_p.size > 65536:
        names.add("logf")
    certs = {}
    previous = previous or {}
    for key in sorted(names.union(previous)):
        require(key in ("expf", "expf_tail", "logf"), "unrecognized function certificate")
        scan = _core.calibrate_tail() if key == "expf_tail" else _core.calibrate(key == "logf")
        cert = {k: v for k, v in scan.items() if k != "seconds"}
        if key in previous:
            require(canonical(cert) == canonical(previous[key]), "scalar function profile differs")
        if key in names:
            certs[key] = cert
    return certs
