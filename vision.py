"""손목 RealSense 카메라 워커 (QThread, 약 10 Hz). 검출은 detect_cube.py 알고리즘 그대로.

트레이 ROI 안에서
  - 정지 큐브: 최근 8 프레임 중 6 개 이상 같은 큐브 윗면 중심이 중앙값에서 4 mm 안 (StabilityTracker)
  - 손/장애물: ROI 에 걸친(가장자리 포함) 큐브 아닌 덩어리. 짧은 변 < 10 mm 인 가는 것(케이블)만 '기타'(무시)
mock 모드: assets/mock_color.png 를 반복하고 합성 검출 목록을 씁니다(장치를 열지 않음).
"""
import os, time
import numpy as np, cv2
from PySide6.QtCore import QThread, Signal

import detect_cube as D

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 848, 480


def centroid(det):
    m = cv2.moments(det['cnt'])
    if m['m00'] == 0:
        x, y, w, h = cv2.boundingRect(det['cnt']); return x + w / 2, y + h / 2
    return m['m10'] / m['m00'], m['m01'] / m['m00']


def in_roi(det, roi):
    x, y, w, h = roi; cx, cy = centroid(det)
    return x <= cx <= x + w and y <= cy <= y + h


def touches_roi(det, roi):
    """덩어리 외곽 상자가 ROI 와 조금이라도 겹치면 True (가장자리로 들어오는 팔뚝도 셈). 큐브 선택은 in_roi(중심)."""
    x, y, w, h = roi; bx, by, bw, bh = cv2.boundingRect(np.int32(det['cnt']).reshape(-1, 1, 2))
    return bx <= x + w and x <= bx + bw and by <= y + h and y <= by + bh


MIN_PART_PX = 150         # ROI 안 조각이 이보다 작으면 무시 (detect_cube 의 최소 덩어리 넓이와 같음)


def roi_parts(d, roi, depth=None):
    """덩어리 픽셀을 ROI 사각형으로 자름(AND) → 조각마다 (폭 px, 조각 깊이 mm | nan) (넓이 MIN_PART_PX 이상인 조각만).
    폭 = max(minAreaRect 짧은 변, ROI 테두리 한 변에 닿은 픽셀 수): 가장자리로 들어오는 손가락·팔뚝은 들어온 깊이가 아니라
    가로 폭으로 잼(첫 줄부터 손). 조각 깊이 = depth(mm, 컬러에 맞춘 깊이) 안 유효값 중앙값."""
    x, y, w, h = roi
    m = np.zeros((h, w), np.uint8); cv2.drawContours(m, [np.int32(d['cnt']).reshape(-1, 1, 2)], -1, 1, -1, offset=(-x, -y))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    dz = None if depth is None else depth[y:y + h, x:x + w]
    out = []
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < MIN_PART_PX: continue
        c = lab == i; ys, xs = np.nonzero(c)
        edge = max(np.count_nonzero(c[0]), np.count_nonzero(c[-1]), np.count_nonzero(c[:, 0]), np.count_nonzero(c[:, -1]))
        z = np.nan
        if dz is not None and dz.shape == c.shape:
            v = dz[c]; v = v[v > 0]
            if v.size: z = float(np.median(v))
        out.append((max(min(cv2.minAreaRect(np.c_[xs, ys].astype(np.float32))[1]), edge), z))
    return out


def table_z(depth, roi):
    """ROI 안 작업대 깊이(mm) ≈ 유효 깊이의 90 백분위 (가장 먼 쪽). 깊이 없으면 None."""
    if depth is None: return None
    x, y, w, h = roi; v = depth[y:y + h, x:x + w]; v = v[v > 0]
    return float(np.percentile(v, 90)) if v.size else None


def mm_per_px(d, intr=None, z=np.nan, z_table=None):
    """mm / 픽셀. 실기: 조각 깊이 z / fx. z 를 모르면 덩어리 평균 깊이와 작업대 깊이 중 큰 것(폭을 크게 = 안전 쪽).
    intr 없으면(합성 검출) 덩어리 자신의 짧은 변 mm / 짧은 변 px. 모르면 nan(→ 손)."""
    if intr is not None:
        if not (np.isfinite(z) and z > 0):
            zs = [float(np.asarray(d.get('center_cam_mm', (np.nan,) * 3), float)[2]), z_table]
            zs = [v for v in zs if v is not None and np.isfinite(v) and v > 0]
            z = max(zs) if zs else np.nan
        return z / intr['fx']
    pw = min(cv2.minAreaRect(np.int32(d['cnt']).reshape(-1, 2).astype(np.float32))[1])
    lo = min(float(d.get('w', np.nan)), float(d.get('h', np.nan)))
    return lo / pw if pw > 0 and np.isfinite(lo) else np.nan


def is_hand(d, thin_mm=10.0, roi=None, intr=None, depth=None, z_table=None):
    """큐브 아닌 덩어리 → 손/장애물. 가는 것(폭 < thin_mm, 케이블)만 '기타'(표시만, 무시). 치수를 못 믿으면 손 (안전 쪽).
    roi: 덩어리가 ROI 밖으로 걸치면 ROI 안 조각만 잼(roi_parts) — 트레이 옆 큰 물건(멀티탭)에서 ROI 로 들어온 가는 케이블은 기타,
    가장자리로 들어온 손가락·팔뚝은 들어온 깊이와 상관없이 손. ROI 안 조각이 MIN_PART_PX 보다 작으면 무시."""
    w, h = float(d.get('w', np.nan)), float(d.get('h', np.nan))
    if roi is not None:
        x, y, rw, rh = roi; bx, by, bw, bh = cv2.boundingRect(np.int32(d['cnt']).reshape(-1, 1, 2))
        if not (bx >= x and by >= y and bx + bw <= x + rw and by + bh <= y + rh):      # ROI 밖으로 걸침 → 잘라서 잼
            for wpx, z in roi_parts(d, roi, depth):
                s = mm_per_px(d, intr, z, z_table)
                if not np.isfinite(s) or wpx * s >= thin_mm: return True
            return False
    return not (np.isfinite(w) and np.isfinite(h)) or min(w, h) >= thin_mm


# ---- 손가락 마스크·손 감시 (cycle·grasp_test 공용)
# 근거리(접근 높이 45 mm 아래: 하강·파지·상승)에서는 손목 카메라가 작업대에서 ~150 mm 라 벌린 손가락이 높이 띠에 들어오고
# 큐브가 화면을 크게 차지·깊이 구멍(D435i 최소 거리 ~175 mm)이 생겨 큐브 아닌 덩어리가 생김 → 예전엔 '손'으로 정지.
#  - 손가락 마스크: 손가락(플랜지 z 95~136 mm, 열림 축 ±폭/2 바깥쪽 두께)을 T_ee_cam·컬러 내부 파라미터로 투영한 영역.
#    덩어리 넓이의 절반 이상이 마스크 안이면 손으로 안 봄. config finger_mask_px(다각형 목록, 픽셀)가 있으면 그것을 씀.
#  - 손 = ROI 에 걸친 큐브 아닌 덩어리 전부, 단 짧은 변 < thin_mm(10) 인 가는 것(케이블)은 '기타'. ROI 밖으로 걸친 덩어리는
#    ROI 안 조각만 잼(is_hand roi=).
#  - 근거리: 같은 규칙 + 마스크 밖 덩어리가 2 프레임 연속일 때만 손 (깊이 구멍 한 프레임 튐).
#  - 하강 직전 접근 자세에서 손 없는 프레임 5개 연속을 확인한 뒤에만 MOVE_L 하강.
#  - 손으로 판정한 덩어리(크기·높이·px 상자)를 기록하고 주석 영상을 ~/.cache/jincheon_hand_<시각>.png 로 저장.
FINGER_Z_MM = (95.0, 136.0)
HAND_DIR = os.path.expanduser('~/.cache')


def finger_mask(cfg, intr, grip_mm, shape=(H, W)):
    """손가락이 보이는 영상 영역 (uint8, 255 = 손가락) | None (만들 수 없음 → 아무것도 제외 안 함)."""
    m = np.zeros(shape, np.uint8)
    if cfg.get('finger_mask_px'):
        for poly in cfg['finger_mask_px']: cv2.fillPoly(m, [np.int32(poly).reshape(-1, 1, 2)], 255)
        return m
    T = cfg.get('T_ee_cam')
    if T is None or intr is None: return None
    Ti = np.linalg.inv(np.asarray(T, float)); ax = 0 if cfg.get('finger_axis', 'x') == 'x' else 1
    t, dep, mg = cfg.get('finger_thick_mm', 15.0), cfg.get('finger_depth_mm', 25.0), 5.0
    half = max(float(grip_mm), 0.0) / 2
    for sgn in (-1, 1):
        a0, a1 = sorted((sgn * (half - mg), sgn * (half + t + mg)))
        pts = []
        for a in (a0, a1):
            for b in (-dep / 2 - mg, dep / 2 + mg):
                for z in (FINGER_Z_MM[0] - mg, FINGER_Z_MM[1] + mg):
                    p = [0.0, 0.0, z]; p[ax], p[1 - ax] = a, b
                    c = (Ti @ np.r_[p, 1])[:3]
                    if c[2] > 10: pts.append([intr['fx'] * c[0] / c[2] + intr['ppx'], intr['fy'] * c[1] / c[2] + intr['ppy']])
        if len(pts) >= 3: cv2.fillConvexPoly(m, cv2.convexHull(np.int32(pts)), 255)
    return m


def mask_frac(d, mask):
    if mask is None: return 0.0
    b = np.zeros(mask.shape, np.uint8); cv2.fillPoly(b, [np.int32(d['cnt']).reshape(-1, 1, 2)], 255)
    n = int(np.count_nonzero(b))
    return np.count_nonzero(b & mask) / n if n else 0.0


def hand_blobs(dets, cfg, mask=None, intr=None, depth=None):
    """ROI 에 걸친 손 덩어리 목록 (is_hand, ROI 안 조각으로). 손가락 마스크 안(넓이 절반 이상)은 제외."""
    roi, thin = cfg['tray_roi'], cfg.get('thin_mm', 10.0)
    zt = table_z(depth, roi) if depth is not None and dets else None
    return [d for d in dets or [] if not d['cube'] and touches_roi(d, roi) and is_hand(d, thin, roi, intr, depth, zt)
            and mask_frac(d, mask) < 0.5]


class HandWatch:
    """동작 중 손 감시 (순수 로직). 손가락 마스크 밖 hand_blobs. near=False: 한 프레임이면 손. near=True(접근 높이 아래): 2 프레임 연속."""

    def __init__(self, cfg):
        self.cfg, self.near, self._run = cfg, False, 0
        self.ignored, self.ignored_new = [], False      # hand_block=False: 본 손 덩어리(정지 안 함, 기록만)·새로 보였나

    def check(self, res, grip_mm):
        if res.get('dets') is None:          # 덩어리 목록이 없는 결과: 비전의 손 판정을 그대로 (안전 쪽)
            return [dict(w=np.nan, h=np.nan, height=np.nan, cnt=np.zeros((1, 1, 2), np.int32))] if res.get('hand') else []
        intr = res.get('intr')
        blobs = hand_blobs(res.get('dets'), self.cfg, mask=finger_mask(self.cfg, intr, grip_mm), intr=intr, depth=res.get('depth_mm'))
        if not self.cfg.get('hand_block', True):        # 손 감지 정지 꺼짐(안전요원이 비상정지 옆): 정지 안 함, 기록만
            self.ignored_new = bool(blobs) and not self.ignored; self.ignored, self._run = blobs, 0
            return []
        self._run = self._run + 1 if blobs else 0
        return blobs if not self.near or self._run >= 2 else []


def hand_report(res, blobs, save=True):
    """손으로 판정한 덩어리 설명 + 진단용 주석 영상 저장 → (설명, 경로 | None)."""
    img = res.get('frame') if res.get('frame') is not None else res.get('color')
    img = None if img is None else img.copy(); parts = []
    for d in blobs:
        x, y, w, h = cv2.boundingRect(np.int32(d['cnt']).reshape(-1, 1, 2))
        parts.append(f"{d['w']:.0f}×{d['h']:.0f} mm 높이 {d['height']:.0f} mm, px [{x}, {y}, {w}, {h}]")
        if img is not None: cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 255), 3)
    path = None
    if save and img is not None:
        try:
            os.makedirs(HAND_DIR, exist_ok=True)
            path = os.path.join(HAND_DIR, f'jincheon_hand_{time.strftime("%Y%m%d_%H%M%S")}_{int(time.time() * 1000) % 1000:03d}.png')
            if not cv2.imwrite(path, img): path = None
        except Exception:
            path = None        # 진단 저장 실패가 정지 판단을 막으면 안 됨
    return '; '.join(parts) or '덩어리 정보 없음', path


class StabilityTracker:
    """순수 로직(Qt 없음). update() 는 dict(stable, hand, n, since, other) 를 돌려줍니다.
    정지 = 최근 n(8) 프레임 중 m(6) 개 이상의 큐브 윗면이 그 중앙값에서 tol(4 mm) 안, 그리고 마지막 두 프레임 중 하나는 그 안
    (한 프레임 놓침·튐은 기록을 지우지 않음; 큐브가 옮겨지면 두 프레임 만에 풀림). 손은 바로 기록을 지움."""

    def __init__(self, roi, n=8, tol_mm=4.0, m=6, thin_mm=10.0, block=True):
        self.roi, self.n, self.tol, self.m, self.thin, self.block = roi, n, tol_mm, min(m, n), thin_mm, block; self.hist = []

    def update(self, dets, t, intr=None, depth=None):
        """seen = 손 덩어리가 보임. block=False(config hand_block, 안전요원 상주)면 손이 보여도 기록을 안 지우고 hand=False."""
        cubes = [d for d in dets if d['cube'] and in_roi(d, self.roi)]
        blobs = [d for d in dets if not d['cube'] and touches_roi(d, self.roi)]
        zt = table_z(depth, self.roi) if depth is not None and blobs else None
        seen = sum(is_hand(d, self.thin, self.roi, intr, depth, zt) for d in blobs)
        if seen and self.block:
            self.hist = []; return dict(stable=None, hand=True, seen=True, n=0, since=None, other=0)
        other, seen = len(blobs) - seen, bool(seen)
        valid = [c for _, c in self.hist if c is not None]
        if cubes and valid:
            ref = np.median([c['top_cam_mm'] for c in valid], 0)
            cube = min(cubes, key=lambda d: np.linalg.norm(np.asarray(d['top_cam_mm']) - ref))
        else:
            cube = cubes[0] if cubes else None
        self.hist = (self.hist + [(t, cube)])[-self.n:]
        valid = [(tt, c) for tt, c in self.hist if c is not None]
        if len(valid) < self.m: return dict(stable=None, hand=False, seen=seen, n=len(valid), since=None, other=other)
        med = np.median([c['top_cam_mm'] for _, c in valid], 0)
        near = lambda c: c is not None and np.linalg.norm(np.asarray(c['top_cam_mm']) - med) < self.tol
        inl = [(tt, c) for tt, c in valid if near(c)]
        if len(inl) < self.m or not any(near(c) for _, c in self.hist[-2:]):
            return dict(stable=None, hand=False, seen=seen, n=len(inl), since=None, other=other)
        last = inl[-1][1]
        out = {k: v for k, v in last.items() if k != 'cnt'}
        out['top_cam_mm'] = np.median([c['top_cam_mm'] for _, c in inl], 0)
        out['side_mm'] = float((last['w'] + last['h']) / 2)
        out['px'] = centroid(last)
        return dict(stable=out, hand=False, seen=seen, n=len(inl), since=inl[0][0], other=other)


def mock_dets(cube=True, hand=False, t=0.0):
    out = []
    if cube:
        ang = 15.0; box = cv2.boxPoints(((424, 330), (70, 70), ang)).astype(np.int32).reshape(-1, 1, 2)
        jitter = 0.3 * np.sin(t * 7)
        a = np.radians(ang)
        out.append(dict(cube=True, w=40.0, h=40.0, height=40.0, yaw=ang,
                        center_cam_mm=np.array([10.0, 5.0, 250.0]), top_cam_mm=np.array([10.0 + jitter, 5.0, 230.0]),
                        axis_cam=np.array([np.cos(a), np.sin(a), 0.0]), cnt=box))
    if hand:
        pts = cv2.ellipse2Poly((300, 300), (70, 110), 20, 0, 360, 10).reshape(-1, 1, 2)
        out.append(dict(cube=False, w=120.0, h=200.0, height=60.0, yaw=20.0, center_cam_mm=np.array([-60.0, 20.0, 220.0]),
                        top_cam_mm=np.array([-60.0, 20.0, 200.0]), axis_cam=np.array([1.0, 0, 0]), cnt=pts))
    return out


def annotate(color, dets, roi, res):
    img = D.draw(color, dets)
    x, y, w, h = roi
    cv2.rectangle(img, (x, y), (x + w, y + h), (230, 195, 34), 2)
    cv2.putText(img, 'TRAY ROI', (x + 6, y + 20), 0, 0.55, (230, 195, 34), 2)
    st = res.get('stable')
    if st:
        cx, cy = (int(v) for v in st['px'])
        cv2.circle(img, (cx, cy), 46, (230, 195, 34), 3)
        cv2.putText(img, 'STABLE', (cx - 34, cy + 66), 0, 0.6, (230, 195, 34), 2)
    if res.get('other'):
        cv2.putText(img, f"OTHER x{res['other']} (thin, ignored)", (x + 6, y + h - 10), 0, 0.5, (0, 165, 255), 1)   # '기타'
    if res.get('hand'):
        cv2.rectangle(img, (0, 0), (img.shape[1] - 1, img.shape[0] - 1), (40, 40, 220), 6)
        cv2.putText(img, 'HAND / OBSTACLE IN TRAY', (16, img.shape[0] - 18), 0, 0.8, (40, 40, 220), 2)
    elif res.get('seen'):                 # 손 감지 정지 꺼짐: 보이기만 함
        cv2.rectangle(img, (0, 0), (img.shape[1] - 1, img.shape[0] - 1), (0, 140, 255), 4)
        cv2.putText(img, 'HAND SEEN - HAND STOP OFF (staff at e-stop)', (16, img.shape[0] - 18), 0, 0.7, (0, 140, 255), 2)
    return img


class CameraWorker(QThread):
    result = Signal(object)   # dict(t, frame(BGR, 표시용), color(BGR 원본), intr(컬러 내부 파라미터), dets, stable, hand, n, since, source, error)

    def __init__(self, cfg, mock=False, parent=None):
        super().__init__(parent)
        self.cfg, self.mock = cfg, mock; self._running = True
        self.mock_cube, self.mock_hand = True, False      # mock 화면에서 토글
        D.SIDE_MM = tuple(cfg.get('cube_side_mm', D.SIDE_MM))
        self.tracker = StabilityTracker(cfg['tray_roi'], cfg.get('stable_frames', 8), cfg.get('stable_mm', 4.0),
                                        cfg.get('stable_min', 6), cfg.get('thin_mm', 10.0))

    def stop(self):
        self._running = False; self.wait(3000)

    def _emit(self, color, dets, source, error=None, intr=None, depth=None):
        t = time.monotonic(); self.tracker.roi, self.tracker.block = self.cfg['tray_roi'], self.cfg.get('hand_block', True)
        intr = None if intr is None else dict(fx=intr.fx, fy=intr.fy, ppx=intr.ppx, ppy=intr.ppy, coeffs=list(intr.coeffs))
        r = self.tracker.update(dets, t, intr, depth)
        r.update(t=t, dets=dets, source=source, error=error, color=color, intr=intr, depth_mm=depth)   # depth_mm: 손 조각 폭 재기   # ChArUco 캘리브용 원본 + 컬러 내부 파라미터
        r['frame'] = annotate(color, dets, self.cfg['tray_roi'], r)
        self.result.emit(r)

    def run(self):
        if self.mock:
            base = cv2.resize(cv2.imread(os.path.join(HERE, 'assets', 'mock_color.png')), (W, H))
            while self._running:
                self._emit(base, mock_dets(self.mock_cube, self.mock_hand, time.monotonic()), 'MOCK')
                time.sleep(0.1)
            return
        blank = np.zeros((H, W, 3), np.uint8)
        while self._running:
            try:
                p, prof, flt, al = D.start(); scale = prof.get_device().first_depth_sensor().get_depth_scale()
            except Exception as e:
                self._emit(blank, [], 'NONE', f'카메라 열기 실패: {e}')
                for _ in range(30):
                    if not self._running: return
                    time.sleep(0.1)
                continue
            try:
                for _ in range(30): D.grab(p, flt, al)     # 자동 노출 안정화
                while self._running:
                    t0 = time.monotonic()
                    c, d, i = D.grab(p, flt, al); dets, _ = D.detect(c, d, i, scale)
                    self._emit(c, dets, 'REALSENSE', intr=i, depth=d.astype(np.float32) * np.float32(scale * 1000))
                    time.sleep(max(0.0, 0.1 - (time.monotonic() - t0)))
            except Exception as e:
                self._emit(blank, [], 'NONE', f'카메라 오류: {e}')
            finally:
                try: p.stop()
                except Exception: pass
