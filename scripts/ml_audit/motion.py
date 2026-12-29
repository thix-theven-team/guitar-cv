"""Synthetic board with known rotation and a hard camera cut."""
import cv2
import numpy as np
from benchmark import GeometrySession, FretGeometryConfig
from guitarcv_restapi.ml.processing.fret_geometry import BoardModel,project_points

cfg=FretGeometryConfig(first_is_nut=True,rect_h=240,max_hypotheses=32)
board=BoardModel(3250,240)
base=np.array([[-.4,0,1500.],[0,.4,200],[0,0,1]])
axis=(1500-.4*board.position(6),248.)
edges=np.array([board.rect_points(i) for i in range(12)])
centers=edges.mean(axis=1)

def probe(name,angles,shift):
    session=GeometrySession(cfg)
    metrics=[]
    for i,deg in enumerate(angles):
        A=cv2.getRotationMatrix2D(axis,deg,1.)
        A[:,2]+=np.array(shift(i))
        H=np.vstack([A,[0,0,1]])@base
        points=project_points(H,edges).reshape(-1,2,2)
        wires=[dict(top=a,bottom=b,conf=.99) for a,b in points]
        fb=session.step(i/30,wires)
        if not fb:
            print('missing',i)
            continue
        grid=fb['full_grid']
        def err(M):
            return np.max(np.linalg.norm(project_points(M,centers)-project_points(H,centers),axis=1))
        metrics.append([err(fb['Hinv']),err(grid['Hinv']),max(grid['sigma_px'][:12])])
        if name=='cut' and i>=9:print('frame',i,fb['tracking']['status'],np.round(metrics[-1],2))
    print(name,'max over time, last frame (tracked error, pooled error, max pooled sigma)',np.round(np.max(metrics,axis=0),2),np.round(metrics[-1],2))

probe('translation',np.zeros(60),lambda i:[i*2,0])
probe('rotation',np.linspace(0,10,60),lambda i:[0,0])
probe('cut',np.zeros(17),lambda i:[0,0] if i<10 else [0,160])
