"""Sensitivity probes with no training. No data here are ground-truth contacts."""
import numpy as np
import cv2
from collections import deque,Counter
import json
from benchmark import run_paths,ml,median_smooth_point,transform_points,locate_on_fretboard
from guitarcv_restapi.ml.processing.fret_geometry import BoardModel, project_points


def monte_carlo():
    rng=np.random.default_rng(42)
    K=np.array([[1200.,0.,640.],[0.,1200.,360.],[0.,0.,1.]])
    c=np.cos(.5); sn=np.sin(.5)
    H=K@np.array([[-c,0.,210.],[0.,1.,-24.],[sn,0.,750.]])
    board=BoardModel(650.,48.)
    def edges(start):return np.array([board.rect_points(i) for i in range(start,start+10)]).reshape(-1,2)
    e=edges(3)
    for width in (48.,45.,51.):
        xy=e.copy()
        xy[:,1]=24+(xy[:,1]-24)*width/48
        visible=project_points(H,xy)
        for noise in (0,1,3,5):
            estimates=[]
            for _ in range(500):
                fit,_=cv2.findHomography(edges(0),visible+rng.normal(0,noise,visible.shape),0)
                M=np.linalg.inv(K)@fit
                estimates.append(-12*np.log2(np.linalg.norm(M[:,0])/np.linalg.norm(M[:,1])))
            print('actual effective transverse span',width,'noise',noise,'median k',round(np.median(estimates),2),'round(k)==3',int(sum(np.rint(estimates)==3)),'/500')


def hand_sensitivity(path):
    rows=list(map(json.loads,(path/'frames.jsonl').open()))
    histories={n:(deque(maxlen=3),deque(maxlen=3)) for n in ml.press_fingers}
    stats=Counter()
    for row in rows:
        b=row['fretboard']
        if not row['landmarks_xy']:
            for pair in histories.values():
                for q in pair:q.clear()
            continue
        lms=np.array(row['landmarks_xy'])
        for name,(h1,h2) in histories.items():
            i=ml.fingertips[name]
            pts=[median_smooth_point(h1,lms[i]),median_smooth_point(h2,.8*lms[i]+.2*lms[i-1])]
            if not isinstance(b,dict):continue
            fb=dict(bounds=b['fret_bounds'],h=b['rect_size'][1],string_margin=b['string_margin'])
            a,c=[locate_on_fretboard(uv,fb,6,ml.strings_6) for uv in transform_points(np.array(b['homography']),pts)]
            if a:
                stats['tip_located']+=1
                if a!=c:stats['changed']+=1
                if not c:stats['outside']+=1
                if c and a['string']!=c['string']:stats['string_change']+=1
                if c and a['fret']!=c['fret']:stats['fret_change']+=1
    print(path,dict(stats))

monte_carlo()
for path in run_paths(): hand_sensitivity(path)
