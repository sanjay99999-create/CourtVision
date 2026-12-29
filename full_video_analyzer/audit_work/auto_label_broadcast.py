#!/usr/bin/env python3
"""Create conservative automated pseudo-labels for queued broadcast frames."""
from pathlib import Path
import csv, shutil
import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path("/Users/sanjaypabbisetty/Desktop/Self_projects/CourtVision/full_video_analyzer")
OUT = ROOT / "ball_training/auto_broadcast_pseudo_v1_repro"
SRC = ROOT / "ball_training/broadcast_frames_to_annotate"
V1 = ROOT / "runs/detect/ball_training/courtvision_combined_v1/runs/detect/courtvision_broadcast_v1/weights/best.pt"
V2 = ROOT / "runs/detect/ball_training/courtvision_combined_v2/runs/detect/courtvision_broadcast_v2_finetune/weights/best.pt"

def crop_score(im, box):
    h,w=im.shape[:2]; x1,y1,x2,y2=[int(max(0,z)) for z in box]; x2=min(w,x2); y2=min(h,y2)
    if x2<=x1 or y2<=y1:return 0.0,0.0
    crop=im[y1:y2,x1:x2]; hsv=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)
    orange=cv2.inRange(hsv,(3,55,35),(35,255,255)); frac=float((orange>0).mean())
    edges=cv2.Canny(cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY),40,130); cs,_=cv2.findContours(edges,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE); compact=0.0
    if cs:
        c=max(cs,key=cv2.contourArea); a=cv2.contourArea(c); p=cv2.arcLength(c,True)
        if p>0:compact=min(1.0,4*np.pi*a/(p*p))
    return min(1.0,frac*5.0),compact

def main():
    if OUT.exists():raise SystemExit(f'Refusing to overwrite {OUT}')
    (OUT/'images').mkdir(parents=True); (OUT/'labels').mkdir(); m1,m2=YOLO(str(V1)),YOLO(str(V2)); rows=[]; ims=sorted(SRC.glob('frame_*.jpg'))
    for n,p in enumerate(ims,1):
        im=cv2.imread(str(p)); h,w=im.shape[:2]; cs=[]
        for src,res in [('V1',m1.predict(str(p),imgsz=960,conf=0.001,iou=0.7,device='cpu',verbose=False)[0]),('V2',m2.predict(str(p),imgsz=960,conf=0.001,iou=0.7,device='cpu',verbose=False)[0])]:
            for b,c in zip(res.boxes.xyxy.cpu().numpy(),res.boxes.conf.cpu().numpy()):
                x1,y1,x2,y2=b; bw=(x2-x1)/w; bh=(y2-y1)/h
                if .005<=bw<=.18 and .005<=bh<=.18:
                    color,compact=crop_score(im,b); cs.append({'b':b,'c':float(c),'s':src,'color':color,'compact':compact})
        for c in cs:
            cx=(c['b'][0]+c['b'][2])/2; cy=(c['b'][1]+c['b'][3])/2; agree=any(d['s']!=c['s'] and np.hypot((cx-(d['b'][0]+d['b'][2])/2)/w,(cy-(d['b'][1]+d['b'][3])/2)/h)<.045 for d in cs)
            c['score']=.4*min(1,c['c']/.5)+.3*c['color']+.1*c['compact']+.2*agree
        best=max(cs,key=lambda x:x['score'],default=None); keep=best is not None and best['score']>=.42
        shutil.copy2(p,OUT/'images'/p.name); lp=OUT/'labels'/f'{p.stem}.txt'
        if keep:
            x1,y1,x2,y2=best['b']; lp.write_text(f'0 {((x1+x2)/2/w):.6f} {((y1+y2)/2/h):.6f} {((x2-x1)/w):.6f} {((y2-y1)/h):.6f}\n'); st='box'
        else:lp.write_text(''); st='empty'
        rows.append({'image':p.name,'status':st,'score':round(best['score'],4) if best else 0,'source':best['s'] if best else 'none'}); print(f'{n}/{len(ims)} {p.name} {st} score={rows[-1]["score"]}')
    with (OUT/'manifest.csv').open('w',newline='') as f:
        wri=csv.DictWriter(f,fieldnames=rows[0]); wri.writeheader(); wri.writerows(rows)
    (OUT/'README.txt').write_text('Automated pseudo-labels only; not human ground truth.\n'); print('boxes',sum(r['status']=='box' for r in rows),'empty',sum(r['status']=='empty' for r in rows))
if __name__=='__main__':main()
