"""Compare geometry and event outputs on fixed archived pose and hand inputs."""
import argparse
import json
import time
from pathlib import Path
from collections import Counter
from guitarcv_restapi.core import settings
from guitarcv_restapi.ml.processing.session import GeometrySession
from guitarcv_restapi.ml.processing.contact import FingerContacts
from guitarcv_restapi.ml.models.press_tracker import PressTracker

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("runs", nargs="+", type=Path)
parser.add_argument("--output-dir", type=Path, required=True)
args = parser.parse_args()
args.output_dir.mkdir(parents=True, exist_ok=True)
for path in args.runs:
    s=GeometrySession()
    cfg=settings.ml_pipeline_settings
    c=FingerContacts(cfg,cfg.strings_6,20)
    p=PressTracker(cfg.min_stable_frames)
    stats=Counter()
    elapsed=0.
    out=[]
    for row in map(json.loads,open(path/'frames.jsonl')):
        t=row['geometry_time']
        start=time.perf_counter()
        fb=s.step(t,row['geometry_input']['wires'])
        elapsed+=time.perf_counter()-start
        if fb and fb['tracking']['status'] in ('reacquired','init','reanchored'):
            c.reset()
            p.finish(t)
        if fb and not fb['tracking']['misses']:
            d=fb['diagnostics']
            stats['evaluations']+=d['hypotheses_tried']
            stats['pruned']+=d['hypotheses_pruned']
            stats[d.get('search_mode','regular')]+=1
        if row['landmarks_xy']:
            _,keys=c.locate(row['landmarks_xy'],None,s,fb)
        else:
            c.reset()
            keys=set()
        p.update(t,keys)
        out.append([sorted(keys),fb and fb['Hinv'].tolist(),fb and fb['fret_numbers']])
    p.finish(len(out)/json.load(open(path/'summary.json'))['source_fps'])
    result=dict(events=p.events,frames=out,stats=stats,seconds=elapsed)
    filename = args.output_dir / f"{path.parent.name}-{path.name}.json"
    filename.write_text(json.dumps(result))
    print(filename,elapsed,len(p.events),stats,flush=True)
