import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import os
import random
import math

F  = cv2.FONT_HERSHEY_SIMPLEX
AA = cv2.LINE_AA

class_names = [
    'Speed limit 20','Speed limit 30','Speed limit 50','Speed limit 60',
    'Speed limit 70','Speed limit 80','End speed limit 80','Speed limit 100',
    'Speed limit 120','No passing','No passing heavy vehicles',
    'Right of way at intersection','Priority road','Yield','Stop',
    'No vehicles','No heavy vehicles','Do not enter','General caution',
    'Dangerous curve left','Dangerous curve right','Double curve',
    'Bumpy road','Slippery road','Road narrows right','Road work',
    'Traffic signals','Pedestrians','Children crossing','Bicycles crossing',
    'Ice/Snow','Wild animals crossing','End all restrictions',
    'Turn right ahead','Turn left ahead','Ahead only','Go straight or right',
    'Go straight or left','Keep right','Keep left','Roundabout mandatory',
    'End no passing','End no passing heavy vehicles'
]

def get_target_speed(label):
    l = label.lower()
    if 'stop' in l: return 0.0
    if 'speed limit 20' in l: return 20.0
    if 'speed limit 30' in l: return 30.0
    if 'speed limit 50' in l: return 50.0
    if 'speed limit 60' in l: return 60.0
    if 'speed limit 70' in l: return 70.0
    if 'speed limit 80' in l: return 80.0
    if 'speed limit 100' in l: return 100.0
    if 'speed limit 120' in l: return 120.0
    if 'end' in l and 'speed' in l: return 80.0
    if any(x in l for x in ['yield','priority','right of way']): return 25.0
    if any(x in l for x in ['dangerous','slippery','bumpy','ice','wild','road work']): return 30.0
    if any(x in l for x in ['children','pedestrian','bicycles']): return 20.0
    return 55.0

def is_warning(label):
    l = label.lower()
    return any(x in l for x in ['stop','do not enter','no passing','dangerous',
                                  'slippery','children','wild','ice','road work'])

class TrafficSignNet(nn.Module):
    def __init__(self, num_classes=43):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3,32,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64,128,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(128*4*4,256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256,43)
        )
    def forward(self, x): return self.classifier(self.features(x))

print("[SIM] Loading model...")
model = TrafficSignNet()
model.load_state_dict(torch.load('traffic_sign_model.pth', map_location='cpu'))
model.eval()
print("[SIM] Model ready.\n")

tfm = transforms.Compose([
    transforms.Resize((32,32)), transforms.ToTensor(),
    transforms.Normalize((0.5,),(0.5,))
])

def classify(bgr):
    pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    t = tfm(pil).unsqueeze(0)
    with torch.no_grad():
        p = torch.softmax(model(t),1)
        conf, pred = p.max(1)
    return class_names[pred.item()], round(conf.item()*100, 1)

def collect_images(root='gtsrb_data', mpc=2):
    imgs = []
    for cid in range(43):
        folder = os.path.join(root,'Train',str(cid))
        if not os.path.exists(folder): continue
        files = [f for f in os.listdir(folder) if f.lower().endswith(('.png','.jpg','.ppm'))]
        random.shuffle(files)
        for f in files[:mpc]:
            imgs.append(os.path.join(folder,f))
    random.shuffle(imgs)
    return imgs

def draw_scene(frame, offset):
    H, W = frame.shape[:2]
    hz = int(H * 0.42)
    for y in range(hz):
        t = y / hz
        b = int(20*(1-t)+10*t)
        frame[y,:] = (b, b+2, b+5)
    rng = np.random.RandomState(7)
    for _ in range(70):
        sx = int(rng.randint(0,W))
        sy = int(rng.randint(0,hz-2))
        br = int(rng.randint(100,200))
        frame[sy,sx] = (br,br,br)
    frame[hz:,:] = (22,23,26)
    tl = int(W*0.38); tr = int(W*0.62)
    pts = np.array([[0,H],[W,H],[tr,hz],[tl,hz]], np.int32)
    cv2.fillPoly(frame,[pts],(35,36,40))
    for i in range(9):
        t1 = ((i*12 + int(offset)) % 100) / 100.0
        t2 = t1 + 0.04
        if t2 > 1.0: continue
        y1 = int(hz + (H-hz)*t1)
        y2 = int(hz + (H-hz)*t2)
        thick = max(1, int(3*t1))
        alpha = int(60 + 150*t1)
        cv2.line(frame,(W//2,y1),(W//2,y2),(alpha,alpha,alpha),thick)
    cv2.line(frame,(0,H),(tl,hz),(170,170,180),2)
    cv2.line(frame,(W,H),(tr,hz),(170,170,180),2)
    for lx in [70, W-70]:
        py1 = hz+8; py2 = H-88
        cv2.line(frame,(lx,py2),(lx,py1),(65,65,72),3)
        cv2.line(frame,(lx,py1),(lx+18,py1),(65,65,72),3)
        ov = frame.copy()
        cv2.circle(ov,(lx+18,py1),16,(90,110,180),-1)
        cv2.addWeighted(ov,0.35,frame,0.65,0,frame)

def draw_sign(frame, sign_img, progress, full_size):
    H, W = frame.shape[:2]
    hz = int(H*0.42)
    size = max(6, int(full_size*(0.1 + 0.9*progress)))
    sign_r = cv2.resize(sign_img,(size,size))
    ex = int(W*0.75); ey = H-130
    sx = int(W*0.62); sy = hz+15
    x = int(sx + (ex-sx)*progress)
    y = int(sy + (ey-sy)*progress)
    x = max(0, min(x, W-size-2))
    y = max(hz, min(y, H-size-92))
    pole_h = int(15 + 85*progress)
    pole_x = x + size//2
    cv2.line(frame,(pole_x,y+size),(pole_x,y+size+pole_h),(90,92,100),max(2,int(3*progress)))
    if progress > 0.45:
        warn = is_warning(cur_label)
        bc = (60,60,220) if warn else (10,180,230)
        for g in range(3,0,-1):
            ov = frame.copy()
            cv2.rectangle(ov,(x-g,y-g),(x+size+g,y+size+g),bc,g+1)
            cv2.addWeighted(ov,0.12,frame,0.88,0,frame)
        cv2.rectangle(frame,(x-2,y-2),(x+size+2,y+size+2),bc,2)
    frame[y:y+size, x:x+size] = sign_r

def draw_hood(frame):
    H, W = frame.shape[:2]
    top = H-88
    pts = np.array([[0,H],[W,H],[int(W*0.78),top],[int(W*0.22),top]],np.int32)
    cv2.fillPoly(frame,[pts],(16,17,20))
    ridge = np.array([[int(W*0.46),top+6],[int(W*0.54),top+6],
                       [int(W*0.52),H],[int(W*0.48),H]],np.int32)
    cv2.fillPoly(frame,[ridge],(21,22,26))
    cv2.line(frame,(int(W*0.22),top),(int(W*0.78),top),(42,44,54),3)
    cv2.rectangle(frame,(0,H-20),(W,H),(10,10,13),-1)

# ── NEW: ROS topic display ──────────────────────────────────────────
def draw_ros_topics(frame, fnum, label, conf, speed):
    H, W = frame.shape[:2]
    x, y = 10, 175
    w, h = 200, 148
    ov = frame.copy()
    cv2.rectangle(ov,(x,y),(x+w,y+h),(20,21,26),-1)
    cv2.addWeighted(ov,0.92,frame,0.08,0,frame)
    cv2.rectangle(frame,(x,y),(x+w,y+h),(50,52,65),1)
    cv2.putText(frame,"ROS TOPICS",(x+8,y+18),F,0.38,(10,190,240),1,AA)
    cv2.line(frame,(x+4,y+24),(x+w-4,y+24),(45,47,57),1)

    hz_val = 14
    active = label != ''
    topics = [
        (f"/camera/image_raw"       , f"{hz_val} Hz" , True),
        (f"/sign_detector/output"   , label[:14] if active else "---", active),
        (f"/sign_detector/conf"     , f"{conf:.1f}%" if active else "---", active),
        (f"/cmd_vel"                , f"{int(speed)} km/h", True),
        (f"/vehicle/status"         , "MOVING" if speed>2 else "STOPPED", True),
    ]
    for i,(topic,val,act) in enumerate(topics):
        ty = y + 38 + i*20
        col = (80,220,120) if act else (80,82,95)
        dot_col = (0,200,80) if act else (60,60,80)
        cv2.circle(frame,(x+10,ty-4),3,dot_col,-1)
        cv2.putText(frame,topic,(x+18,ty),F,0.28,(150,152,165),1,AA)
        cv2.putText(frame,val,(x+w-55,ty),F,0.28,col,1,AA)

# ── NEW: Mini map ───────────────────────────────────────────────────
def draw_minimap(frame, vehicle_y_frac, total_signs, fnum):
    H, W = frame.shape[:2]
    mx, my, mw, mh = W-292, 280, 80, 130
    ov = frame.copy()
    cv2.rectangle(ov,(mx,my),(mx+mw,my+mh),(20,21,26),-1)
    cv2.addWeighted(ov,0.92,frame,0.08,0,frame)
    cv2.rectangle(frame,(mx,my),(mx+mw,my+mh),(50,52,65),1)
    cv2.putText(frame,"MINI MAP",(mx+8,my+14),F,0.32,(10,190,240),1,AA)
    cv2.line(frame,(mx+4,my+20),(mx+mw-4,my+20),(45,47,57),1)

    # Road strip
    rx = mx + mw//2 - 8
    cv2.rectangle(frame,(rx,my+25),(rx+16,my+mh-10),(35,36,40),-1)
    cv2.rectangle(frame,(rx,my+25),(rx+16,my+mh-10),(55,57,67),1)

    # Dashed center
    for di in range(5):
        dy = my+30 + di*18
        cv2.line(frame,(mx+mw//2,dy),(mx+mw//2,dy+8),(120,120,130),1)

    # Vehicle marker
    vy = my + 25 + int((mh-35)*vehicle_y_frac)
    vx = mx + mw//2
    cv2.rectangle(frame,(vx-5,vy-7),(vx+5,vy+7),(0,200,255),-1)
    cv2.putText(frame,"V",(vx-4,vy+4),F,0.28,(0,0,0),1,AA)

    # Sign markers (dots on road)
    rng2 = np.random.RandomState(42+fnum//60)
    for _ in range(min(total_signs,5)):
        sy2 = my+28+rng2.randint(0,mh-40)
        sx2 = rx + rng2.randint(0,16)
        cv2.circle(frame,(sx2,sy2),2,(0,80,255),-1)

    cv2.putText(frame,f"Signs:{total_signs}",(mx+4,my+mh-2),F,0.28,(180,180,180),1,AA)

# ── NEW: Lidar / camera sensor panel ───────────────────────────────
def draw_sensors(frame, fnum, speed, label):
    H, W = frame.shape[:2]
    sx0, sy0, sw, sh = W-292, 420, 80, 100
    ov = frame.copy()
    cv2.rectangle(ov,(sx0,sy0),(sx0+sw,sy0+sh),(20,21,26),-1)
    cv2.addWeighted(ov,0.92,frame,0.08,0,frame)
    cv2.rectangle(frame,(sx0,sy0),(sx0+sw,sy0+sh),(50,52,65),1)
    cv2.putText(frame,"LIDAR",(sx0+8,sy0+14),F,0.32,(10,190,240),1,AA)
    cv2.line(frame,(sx0+4,sy0+20),(sx0+sw-4,sy0+20),(45,47,57),1)

    cx = sx0 + sw//2
    cy = sy0 + 58
    r  = 28
    cv2.circle(frame,(cx,cy),r,(30,32,40),-1)
    cv2.circle(frame,(cx,cy),r,(55,57,67),1)

    # Sweep line
    angle = (fnum * 6) % 360
    rad = math.radians(angle)
    ex2 = int(cx + r * math.cos(rad))
    ey2 = int(cy + r * math.sin(rad))
    cv2.line(frame,(cx,cy),(ex2,ey2),(0,200,80),1)

    # Fake scan points
    rng3 = np.random.RandomState(fnum//3)
    n_pts = 12 if label else 5
    for _ in range(n_pts):
        a2 = math.radians(rng3.randint(0,360))
        d2 = rng3.uniform(0.3, 0.95)
        px2 = int(cx + r*d2*math.cos(a2))
        py2 = int(cy + r*d2*math.sin(a2))
        cv2.circle(frame,(px2,py2),1,(0,255,100),-1)

    cv2.circle(frame,(cx,cy),3,(0,200,255),-1)

    # Camera feed label
    cv2.putText(frame,"CAM OK",(sx0+16,sy0+sh-6),F,0.3,(80,220,120),1,AA)

def draw_hud(frame, fnum, speed, target, label, conf, status, warn, total):
    H, W = frame.shape[:2]

    # TOP BAR
    ov = frame.copy()
    cv2.rectangle(ov,(0,0),(W,48),(10,10,14),-1)
    cv2.addWeighted(ov,0.93,frame,0.07,0,frame)
    cv2.line(frame,(0,48),(W,48),(40,42,52),1)
    cv2.putText(frame,"MARS",(14,33),F,0.72,(10,200,255),2,AA)
    cv2.putText(frame,"AUTONOMOUS PERCEPTION SIMULATION",(72,33),F,0.5,(235,235,240),1,AA)
    cv2.putText(frame,f"FRAME {fnum:04d}",(W-150,20),F,0.37,(100,102,115),1,AA)
    cv2.putText(frame,"CNN ACTIVE",(W-150,38),F,0.37,(80,220,120),1,AA)

    # BOTTOM BAR
    by = H-88
    ov2 = frame.copy()
    cv2.rectangle(ov2,(0,by-46),(W,by),(10,10,14),-1)
    cv2.addWeighted(ov2,0.93,frame,0.07,0,frame)
    cv2.line(frame,(0,by-46),(W,by-46),(40,42,52),1)
    sc = (60,60,220) if speed<5 else ((40,140,255) if speed<30 else (80,220,120))
    cv2.putText(frame,f"{int(speed):3d}",(16,by-10),F,1.05,sc,2,AA)
    cv2.putText(frame,"km/h",(88,by-10),F,0.37,(100,102,115),1,AA)
    cv2.rectangle(frame,(138,by-40),(258,by-14),(28,30,38),-1)
    cv2.rectangle(frame,(138,by-40),(258,by-14),(50,52,65),1)
    cv2.putText(frame,f"TGT {int(target)} km/h",(146,by-22),F,0.4,(220,220,180),1,AA)
    stc = (60,60,200) if ('STOP' in status or 'WARN' in status) else (10,190,240)
    stw,_ = cv2.getTextSize(status,F,0.42,1)[:2]
    cv2.rectangle(frame,(268,by-40),(278+stw[0],by-14),(28,30,38),-1)
    cv2.rectangle(frame,(268,by-40),(278+stw[0],by-14),stc,1)
    cv2.putText(frame,status,(274,by-22),F,0.42,stc,1,AA)
    cv2.putText(frame,f"SIGNS DETECTED: {total}",(W-205,by-22),F,0.38,(100,102,115),1,AA)

    # RIGHT PANEL — detection result
    px,py,pw,ph = W-292,56,286,215
    ov3 = frame.copy()
    cv2.rectangle(ov3,(px,py),(px+pw,py+ph),(20,21,26),-1)
    cv2.addWeighted(ov3,0.92,frame,0.08,0,frame)
    cv2.rectangle(frame,(px,py),(px+pw,py+ph),(50,52,65),1)
    hc = (38,18,18) if warn else (14,32,42)
    cv2.rectangle(frame,(px,py),(px+pw,py+30),hc,-1)
    tc = (60,60,210) if warn else (10,190,240)
    cv2.putText(frame,"DETECTION RESULT",(px+10,py+20),F,0.43,tc,1,AA)
    if label:
        words = label.split()
        l1 = ' '.join(words[:3])
        l2 = ' '.join(words[3:]) if len(words)>3 else ''
        lc = (60,60,210) if warn else (80,220,120)
        cv2.putText(frame,l1,(px+10,py+58),F,0.54,lc,2,AA)
        if l2:
            cv2.putText(frame,l2,(px+10,py+82),F,0.54,lc,2,AA)
        cv2.line(frame,(px+8,py+96),(px+pw-8,py+96),(45,47,57),1)
        cv2.putText(frame,"CONFIDENCE",(px+10,py+115),F,0.37,(100,102,115),1,AA)
        cv2.putText(frame,f"{conf:.1f}%",(px+pw-58,py+115),F,0.37,(220,220,225),1,AA)
        bx1,bx2,by1,by2 = px+10,px+pw-10,py+123,py+137
        cv2.rectangle(frame,(bx1,by1),(bx2,by2),(33,35,43),-1)
        cv2.rectangle(frame,(bx1,by1),(bx2,by2),(50,52,62),1)
        fw = int((conf/100)*(bx2-bx1))
        bc2 = (60,60,200) if warn else (70,200,100)
        if fw>0: cv2.rectangle(frame,(bx1,by1),(bx1+fw,by2),bc2,-1)
        cv2.line(frame,(px+8,py+148),(px+pw-8,py+148),(45,47,57),1)
        cv2.putText(frame,"ACTION",(px+10,py+167),F,0.37,(100,102,115),1,AA)
        act = "FULL STOP" if speed<5 else f"SET {int(target)} km/h"
        cv2.putText(frame,act,(px+10,py+190),F,0.43,(220,220,180),1,AA)
    else:
        dots = "." * (fnum//8 % 4)
        cv2.putText(frame,f"Scanning{dots}",(px+10,py+110),F,0.46,(80,82,95),1,AA)

    # LEFT INFO PANEL
    cv2.rectangle(frame,(10,56),(210,165),(20,21,26),-1)
    cv2.rectangle(frame,(10,56),(210,165),(50,52,65),1)
    cv2.putText(frame,"MODEL INFO",(20,76),F,0.38,(10,190,240),1,AA)
    cv2.line(frame,(14,82),(206,82),(45,47,57),1)
    rows = [("Dataset","GTSRB"),("Classes","43"),
            ("Train Acc","97.3%"),("Backbone","3-Layer CNN")]
    for i,(k,v) in enumerate(rows):
        ry = 100+i*16
        cv2.putText(frame,k,(20,ry),F,0.33,(100,102,115),1,AA)
        cv2.putText(frame,v,(130,ry),F,0.33,(220,220,225),1,AA)

    # Warning flash
    if warn and (fnum%12<6):
        ov4 = frame.copy()
        cv2.rectangle(ov4,(0,0),(W,H),(0,0,80),-1)
        cv2.addWeighted(ov4,0.06,frame,0.94,0,frame)
        cv2.putText(frame,"! WARNING !",(W//2-108,78),F,0.9,(60,60,220),3,AA)

    # Draw the 3 new panels
    draw_ros_topics(frame, fnum, label, conf, speed)
    draw_minimap(frame, min(1.0, speed/72.0), total, fnum)
    draw_sensors(frame, fnum, speed, label)

cur_label = ''

def run():
    global cur_label
    print("[SIM] Collecting images...")
    imgs = collect_images('gtsrb_data', mpc=2)
    if not imgs:
        print("[ERROR] No images in gtsrb_data/Train/"); return
    print(f"[SIM] {len(imgs)} images loaded. Press Q to quit.\n")

    W,H = 900,560
    APPROACH,HOLD,DEPART = 24,30,12
    FULL = 155

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter('simulation_output.mp4',fourcc,14,(W,H))

    fnum=0; offset=0.0; speed=60.0; target=60.0
    idx=0; phase='approach'; pctr=0; total=0
    label=''; conf=0.0; tgt=60.0; warn=False; sign=None

    def load():
        nonlocal label,conf,tgt,warn,sign
        global cur_label
        path = imgs[idx]
        bgr = cv2.imread(path)
        if bgr is None: return
        sign   = cv2.resize(bgr,(FULL,FULL))
        label, conf = classify(sign)
        tgt    = get_target_speed(label)
        warn   = is_warning(label)
        cur_label = label
        print(f"[SIM] #{idx+1:03d} | {label} ({conf}%) | Target: {tgt:.0f} km/h")

    load()

    while idx < len(imgs):
        frame = np.zeros((H,W,3),dtype=np.uint8)
        scroll = max(1.5, speed/14)
        offset = (offset+scroll) % 100
        draw_scene(frame,offset)

        status = "SCANNING..."

        if phase=='approach':
            progress = pctr/APPROACH
            if sign is not None:
                draw_sign(frame,sign,progress,FULL)
            speed = min(speed+0.3,72.0)
            status = "SIGN APPROACHING"
            pctr+=1
            if pctr>=APPROACH:
                phase='hold'; pctr=0; target=tgt; total+=1

        elif phase=='hold':
            if sign is not None:
                draw_sign(frame,sign,1.0,FULL)
            if speed>target:   speed=max(target,speed-4.0)
            elif speed<target: speed=min(target,speed+2.0)
            if speed<2:        status="VEHICLE STOPPED"
            elif warn:         status="WARNING - REDUCING SPEED"
            else:              status="SIGN DETECTED"
            draw_hud(frame,fnum,speed,target,label,conf,status,warn,total)
            draw_hood(frame)
            writer.write(frame)
            cv2.imshow("MARS — Traffic Sign Perception Simulation",frame)
            fnum+=1; pctr+=1
            if pctr>=HOLD: phase='depart'; pctr=0
            if cv2.waitKey(40)&0xFF==ord('q'): break
            continue

        elif phase=='depart':
            cur_label=''
            speed=min(speed+3.0,72.0); target=60.0
            pctr+=1
            if pctr>=DEPART:
                idx+=1; phase='approach'; pctr=0
                if idx<len(imgs): load()

        sl = label if (phase=='approach' and pctr>APPROACH*0.5) else ''
        draw_hud(frame,fnum,speed,target,sl,conf,status,False,total)
        draw_hood(frame)
        writer.write(frame)
        cv2.imshow("MARS — Traffic Sign Perception Simulation",frame)
        fnum+=1
        if cv2.waitKey(40)&0xFF==ord('q'): break

    writer.release()
    cv2.destroyAllWindows()
    print(f"\n[SIM] Done. {fnum} frames | {total} signs detected.")
    print("[SIM] Saved → simulation_output.mp4")

if __name__=='__main__':
    run()