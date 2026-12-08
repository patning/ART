"""Portable checkpoint and source-identity helpers for the appearance study."""
from __future__ import annotations
import hashlib, json, os, signal, sys, time, uuid
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ART = ROOT / "outputs/appearance"
PROTOCOL = ROOT / "outputs/protocols/appearance.json"
STOP = False

class CheckpointExit(Exception):pass

def set_stop(*_):
    global STOP
    STOP=True
    # The preserved encoder checks this flag between feature batches.
    if 'art.visual' in sys.modules:sys.modules['art.visual'].STOP=True

def boundary():
    if STOP:raise CheckpointExit('Checkpoint requested')

def ensure(output=None):
    global ART
    if output is not None:ART=Path(output).resolve()
    if not ART.is_relative_to(ROOT / "outputs"):raise ValueError('Output must remain under the repository outputs directory')
    for name in ['features','models','public','predictions','eval_private','manifests','reports','execution','statistics','statistical_protocols']:
        (ART/name).mkdir(parents=True,exist_ok=True)
    signal.signal(signal.SIGUSR1,set_stop);signal.signal(signal.SIGTERM,set_stop)
    return ART

def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)

def atomic_npz(path,**values):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    with tmp.open('wb') as stream:np.savez_compressed(stream,**values)
    tmp.replace(path)

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def array_digest(*arrays):
    h=hashlib.sha256()
    for a in arrays:
        a=np.asarray(a);h.update(str(a.dtype).encode());h.update(str(a.shape).encode())
        # Row chunks avoid duplicating a full multi-gigabyte feature tensor.
        if a.ndim==0:h.update(a.tobytes())
        else:
            for start in range(0,len(a),512):h.update(np.ascontiguousarray(a[start:start+512]).tobytes())
    return h.hexdigest()

def object_digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def source_hashes():
    paths = []
    for folder in ("art", "experiments", "configs", "third_party"):
        paths.extend(p for p in (ROOT / folder).rglob("*")
                     if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc")
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(paths)}

def analysis_path(name):
    return ROOT / "art/statistics.py" if name == "statistics.py" else HERE / name

def verify_protocol(protocol):
    if protocol.get("source_hashes") != source_hashes():
        raise RuntimeError("Frozen release source/configuration changed. Start a new reproduction workspace.")
    if protocol.get("plan") != json.loads((HERE / "protocol_plan.json").read_text()):
        raise RuntimeError("Frozen experiment plan changed")
    for name, expected in protocol.get("analysis_source_hashes", {}).items():
        if digest(analysis_path(name)) != expected:
            raise RuntimeError("Frozen analysis source changed: " + name)

def verify_prior_v6():
    """Verify this release's mechanism protocol; calibration checks each input ledger."""
    from experiments.mechanism import runtime as prior
    protocol = json.loads(prior.PROTOCOL.read_text())
    prior.verify_protocol(protocol)
    return protocol


def bind_identity(path,identity):
    path=Path(path)
    if path.exists():
        old=json.loads(path.read_text())
        if old['identity']!=identity:raise RuntimeError('Checkpoint identity mismatch: '+str(path))
        return old
    state={'identity':identity,'committed_files':{}}
    atomic_json(path,state);return state

def commit_file(state,identity_path,path):
    state['committed_files'][str(Path(path).relative_to(ART))]=digest(path)
    atomic_json(identity_path,state)

def verify_committed(state):
    for relative,expected in state['committed_files'].items():
        p=ART/relative
        if not p.is_file() or digest(p)!=expected:raise RuntimeError('Committed checkpoint changed: '+relative)

def utc():return time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
