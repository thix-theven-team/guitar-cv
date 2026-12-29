"""Run from repository root with PYTHONPATH=src. No inference or training."""
import argparse
import json
import time
from pathlib import Path
from dataclasses import replace
from collections import deque, Counter
import numpy as np
import cv2
from guitarcv_restapi.ml.processing.session import BoardBoundary, GeometrySession
from guitarcv_restapi.ml.processing.flow import BoardFlow, moved_board
from guitarcv_restapi.ml.processing.fret_geometry import FretGeometryConfig
from guitarcv_restapi.ml.processing.fret import locate_on_fretboard
from guitarcv_restapi.ml.utils import median_smooth_point,transform_points
from guitarcv_restapi.ml.models.press_tracker import PressTracker
from guitarcv_restapi.core import settings
from guitarcv_restapi.cv_test import resolve_video


def run_paths():
    parser = argparse.ArgumentParser(description="Analyze saved full-pose, six-string runs.")
    parser.add_argument("runs", nargs="+", type=Path, help="Directory with frames.jsonl and summary.json")
    return parser.parse_args().runs


ml=settings.ml_pipeline_settings

def run(rows,summary,cfg,stride=None):
    session=GeometrySession(cfg)
    flow=BoardFlow(stride,ml.smooth_win+ml.min_stable_frames-1) if stride else None
    cap=cv2.VideoCapture(str(resolve_video(Path(summary['video'])))) if flow else None
    tracker=PressTracker(ml.min_stable_frames)
    count=Counter()
    results=[]
    elapsed=0
    for row in rows:
        idx=row['frame']
        t=row['geometry_time']
        box=row['hand']['bbox'] if row['hand'] else None
        if flow:
            ok,frame=cap.read()
            assert ok
        then=time.perf_counter()
        session.tracker.expire(t)
        motion=flow.estimate(frame,idx,box) if flow and session.tracker.fb else None
        if motion is None:
            obs=row['geometry_input']
            assert obs and not obs['boundary']
            board=session.step(t,obs['wires'])
            count['pose']+=1
            if flow: flow.reset(frame,idx,board,box)
            if board and not board['tracking']['misses']:
                for key in ['hypotheses_tried','hypotheses_pruned']:
                    count[key]+=board['diagnostics'][key]
        else:
            board=moved_board(session.step(t),motion)
        elapsed+=time.perf_counter()-then
        keys=set()
        if board:
            count[board['tracking']['status']]+=1
            for xy in row['tips']:
                uv=transform_points(board['H'],[xy])[0]
                loc=locate_on_fretboard(uv,board,6,ml.strings_6)
                if loc and loc['fret']<=20 and not session.rejection(board,loc['fret']):
                    keys.add((loc['string'],loc['fret']))
        else: count['lost']+=1
        tracker.update(t,keys)
        results.append(keys)
    if flow: cap.release()
    tracker.finish(len(rows)/summary['source_fps'])
    return results,tracker.events,round(elapsed,3),dict(count)

def diff(base,test):
    return dict(changed=sum(x!=y for x,y in zip(base,test)), intersection=sum(len(x&y) for x,y in zip(base,test)),union=sum(len(x|y) for x,y in zip(base,test)))

def benchmark():
    for path in run_paths():
        summary=json.loads((path/'summary.json').read_text())
        cfg=FretGeometryConfig(**summary['config']['geometry'])
        rows=list(map(json.loads,(path/'frames.jsonl').open()))
        history={name:deque(maxlen=ml.smooth_win) for name in ml.press_fingers}
        for row in rows:
            lms=row['landmarks_xy']
            if not lms:
                for q in history.values(): q.clear()
            row['tips']=[median_smooth_point(q,lms[ml.fingertips[name]]) for name,q in history.items()] if lms else []
        saved=[{(c['string'],c['fret']) for c in r['press_candidates']} for r in rows]
        for budget,stride in [(1200,None),(120,None),(1200,3),(120,3)]:
            r,events,sec,counts=run(rows,summary,replace(cfg,max_hypotheses=budget),stride)
            if budget==1200 and not stride: base=r
            print(json.dumps(dict(video=str(path),budget=budget,stride=stride,seconds=sec,counts=counts,events=len(events),base=diff(base,r),saved=diff(saved,r))),flush=True)
if __name__=='__main__': benchmark()
