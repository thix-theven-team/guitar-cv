"""Recompute diagnostic counts, not accuracy, from the two saved runs."""
import json
from collections import Counter
import numpy as np
from benchmark import run_paths, ml, PressTracker
from guitarcv_restapi.ml.processing.fret_geometry import BoardModel, number_shift_matrix, project_points


def analyze(path):
    s=json.loads((path/'summary.json').read_text())
    rows=list(map(json.loads,(path/'frames.jsonl').open()))
    stats=Counter()
    lengths=[]
    tilt=[]
    for row in rows:
        b=row['fretboard']
        stats[row['numbering']]+=1
        if not isinstance(b,dict): continue
        state=b['tracking']['status']
        stats[state]+=1
        if b['tracking']['misses'] and row['press_candidates']:
            stats['miss_with_candidate']+=1
        if not row['landmarks_xy']: stats['no_hand']+=1
        n=row['guitar']['n_strings']
        candidates=[f for f in row['fingers'] if f['press_candidate']]
        if len({p['string'] for p in row['press_candidates']}) < len(row['press_candidates']):
            stats['conflict_frames']+=1
        if len(candidates)>len(row['press_candidates']): stats['duplicate_finger_frames']+=1
        for f in candidates:
            stats['tip_candidates']+=1
            u,v=f['rect_xy']
            h=b['rect_size'][1]
            if not 0<=v<=h: stats['outside']+=1
            d=(1-2*b['string_margin'])/(n-1)
            if min(abs(v/h-(b['string_margin']+i*d)) for i in range(n)) > .4*d:
                stats['far_string']+=1
        if b['tracking']['misses']: continue
        w=[x for x in b['wires'] if not x['fallback']]
        if len(w)>4:
            sizes=[np.linalg.norm(np.subtract(x['bottom'],x['top'])) for x in w]
            lengths.extend(sizes)
            tilt.append(sizes[-1]/sizes[0])
    ev=s['press_events']
    overlap=set()
    for i,a in enumerate(ev):
        for j,b in enumerate(ev[:i]):
            if a['pressed'][0]['string']==b['pressed'][0]['string'] and a['pressed'][0]['fret']!=b['pressed'][0]['fret'] and min(a['end_sec'],b['end_sec'])>max(a['start_sec'],b['start_sec']):
                overlap.update((i,j))
    print(path,dict(stats),'events overlapping same string',len(overlap),'/',len(ev))
    print('length and last/first, p10/50/90',np.percentile(lengths,[10,50,90]),np.percentile(tilt,[10,50,90]))


def synthetic():
    board=BoardModel(650.,48.)
    K=np.array([[1200.,0.,640.],[0.,1200.,360.],[0.,0.,1.]])
    c=np.cos(.5); sn=np.sin(.5)
    H=K@np.array([[-c,0.,210.],[0.,1.,-24.],[sn,0.,750.]])
    def edges(start):return np.array([board.rect_points(i) for i in range(start,start+10)]).reshape(-1,2)
    visible=project_points(H,edges(3))
    H0=H@number_shift_matrix(-3,board)
    alt=project_points(H0,edges(0))
    print('shift max pixel error',np.abs(visible-alt).max(),'nut separation',np.linalg.norm(project_points(H,[[0,24]])-project_points(H0,[[0,24]])))
    both=visible.reshape(-1,2,2)
    print('perspective lengths',np.linalg.norm(both[:,0]-both[:,1],axis=1))
    print('column ratios with calibration',*[np.linalg.norm((np.linalg.inv(K)@M)[:,0])/np.linalg.norm((np.linalg.inv(K)@M)[:,1]) for M in [H,H0]])
    tracker=PressTracker(3)
    for i in range(10):
        tracker.update(i/30,{(2,4)} if i in (0,3,6) else set())
    print('sparse contacts',tracker.events)
    tracker=PressTracker(3)
    for i in range(6):
        tracker.update(i/30,{(2,4)} if i<3 else set())
    print('three frames and grace',tracker.events)

for path in run_paths(): analyze(path)
synthetic()
