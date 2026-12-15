"""Images for the deck's dead-ends slide (pairs side by side)."""
import pandas as pd, numpy as np, cv2
from PIL import Image
m = pd.read_csv('data/metadata.csv').set_index('image_id')
OUT = 'outputs/deck/img/'
H = 480

def load(i):
    return Image.open('data/' + m.loc[i, 'path']).convert('RGB')

def pair(a, b, name, H=H):
    ims = [x.resize((round(x.width * H / x.height), H), Image.LANCZOS) for x in (a, b)]
    W = ims[0].width + ims[1].width + 10
    c = Image.new('RGB', (W, H), (11, 15, 20)); c.paste(ims[0], (0, 0)); c.paste(ims[1], (ims[0].width + 10, 0))
    c.save(OUT + name, quality=86); print(name, c.size)

def area(i):
    w, h = Image.open('data/' + m.loc[i, 'path']).size; return w * h

# 1 VLM: hard negative pair Opus thought most likely the same
pair(load(3834), load(978), 'dead_vlm.jpg')

# 2 lynx flanks: one training lynx walking left and right (picked by eye from the largest left/right pairs)
print('lynx', m.loc[2650,'identity'], m.loc[590,'identity']); pair(load(2650), load(590), 'dead_flanks.jpg')

# 3 salamander top view vs head close-up of the same individual
S = m[(m.dataset == 'SalamanderID2025') & (m.split == 'train')]
best = None
for ident, g in S.groupby('identity'):
    t = g[g.orientation == 'top'].index; r = g[g.orientation == 'right'].index
    if len(t) and len(r):
        a = max(t, key=area); b = max(r, key=area); s = min(area(a), area(b))
        if best is None or s > best[0]: best = (s, a, b)
print('sal', best); pair(load(best[1]), load(best[2]), 'dead_views.jpg')

# 4 hand-crafted spots: yellow blobs, centroids and triplets on a salamander top view
im = np.array(load(best[1]))
sc = 640 / max(im.shape[:2]); im = cv2.resize(im, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
hsv = cv2.cvtColor(im, cv2.COLOR_RGB2HSV)
mask = cv2.inRange(hsv, (15, 110, 110), (40, 255, 255))
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
# keep only spots on the black body: the ring around a spot must be dark
body = cv2.dilate((hsv[..., 2] < 70).astype(np.uint8), np.ones((9, 9), np.uint8))
n0, lab0, st0, _ = cv2.connectedComponentsWithStats(mask)
for k in range(1, n0):
    comp = (lab0 == k).astype(np.uint8)
    ring = cv2.dilate(comp, np.ones((9, 9), np.uint8)) - comp
    if ring.sum() == 0 or (body[ring > 0].mean() < .6): mask[lab0 == k] = 0
n, lab, st, cen = cv2.connectedComponentsWithStats(mask)
# body = largest dark blob (spots closed in), spot centroid must lie on it
dark = cv2.morphologyEx(((hsv[..., 2] < 70) | (mask > 0)).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
nb, lb, sb, _ = cv2.connectedComponentsWithStats(dark)
big = (lb == 1 + np.argmax(sb[1:, 4])).astype(np.uint8)
keep = [k for k in range(1, n) if st[k, 4] > 60 and big[int(cen[k][1]), int(cen[k][0])]
        and 12 < cen[k][0] < im.shape[1] - 12 and 12 < cen[k][1] < im.shape[0] - 12]
mask = np.isin(lab, keep).astype(np.uint8) * 255
out = (im * 0.55).astype(np.uint8)
cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
cv2.drawContours(out, [c for c in cnts if cv2.contourArea(c) > 60], -1, (255, 214, 0), 2)
pts = cen[keep]
if len(pts) >= 3:
    rect = (0, 0, im.shape[1], im.shape[0]); sd = cv2.Subdiv2D(rect)
    for p in pts: sd.insert((float(p[0]), float(p[1])))
    for t in sd.getTriangleList():
        q = t.reshape(3, 2)
        if (q < 0).any() or (q[:, 0] >= im.shape[1]).any() or (q[:, 1] >= im.shape[0]).any(): continue
        for u, v in ((0, 1), (1, 2), (2, 0)):
            if np.hypot(*(q[u] - q[v])) < 130:
                cv2.line(out, tuple(q[u].astype(int)), tuple(q[v].astype(int)), (111, 231, 255), 1, cv2.LINE_AA)
for p in pts: cv2.circle(out, tuple(int(v) for v in p), 4, (255, 90, 79), -1, cv2.LINE_AA)
Image.fromarray(out).save(OUT + 'dead_spots.jpg', quality=86); print('spots', len(pts), out.shape)
