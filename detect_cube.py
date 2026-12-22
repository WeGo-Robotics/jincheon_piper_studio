"""RealSense 깊이로 책상 위 정사각형 큐브 검출 (색 무관).

  python3 detect_cube.py            1장 찍어서 검출, result.png 저장
  python3 detect_cube.py --live     실시간 창 (q 종료)

방법: 깊이 → 점군 → RANSAC 으로 책상 평면 → 평면 위 높이맵 → 덩어리마다 평면 위 mm 좌표로
      minAreaRect → 가로·세로·높이·회전각. 크기 범위와 정사각형 비율로 큐브 판정.
"""
import sys, numpy as np, cv2, pyrealsense2 as rs

SIDE_MM = (25, 60)        # 큐브 한 변 허용 범위
SQUARE_RATIO = 1.6        # 긴 변 / 짧은 변 최대 (2026-12-21: 1.4 → 1.6, 비스듬히 보면 옆면이 섞여 20x28 로 재짐)
MIN_H_MM = 10             # 평면 위 이 높이 넘어야 물체
MAX_H_MM = 80

def start():
    p = rs.pipeline(); c = rs.config()
    c.enable_stream(rs.stream.color, 848, 480, rs.format.bgr8, 30)
    c.enable_stream(rs.stream.depth, 848, 480, rs.format.z16, 30)
    prof = p.start(c)
    flt = [rs.spatial_filter(), rs.temporal_filter(), rs.hole_filling_filter(1)]
    return p, prof, flt, rs.align(rs.stream.color)

def grab(p, flt, align):
    fs = align.process(p.wait_for_frames())
    d = fs.get_depth_frame()
    for f in flt: d = f.process(d)
    intr = fs.get_color_frame().profile.as_video_stream_profile().intrinsics
    return np.asanyarray(fs.get_color_frame().get_data()), np.asanyarray(d.get_data()), intr

def cloud(depth, intr, scale):
    h, w = depth.shape; u, v = np.meshgrid(np.arange(w), np.arange(h))
    z = depth * scale
    return np.dstack([(u - intr.ppx) / intr.fx * z, (v - intr.ppy) / intr.fy * z, z])   # m, (h,w,3)

def fit_plane(P, iters=300, tol=0.004):
    pts = P[P[..., 2] > 0].reshape(-1, 3)
    pts = pts[np.random.default_rng(0).choice(len(pts), min(20000, len(pts)), replace=False)]
    best, rng = (None, 0), np.random.default_rng(1)
    for _ in range(iters):
        a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(b - a, c - a); nn = np.linalg.norm(n)
        if nn < 1e-9: continue
        n /= nn; k = (np.abs((pts - a) @ n) < tol).sum()
        if k > best[1]: best = ((n, a), k)
    n, a = best[0]
    if n[2] > 0: n = -n            # 법선이 카메라 쪽(위)을 향하게
    return n, a, best[1] / len(pts)

def detect(color, depth, intr, scale):
    P = cloud(depth, intr, scale); n, a, inl = fit_plane(P)
    hmap = ((P - a) @ n) * 1000 * (P[..., 2] > 0)          # 평면 위 높이 mm
    mask = ((hmap > MIN_H_MM) & (hmap < MAX_H_MM)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    e1 = np.cross(n, [0, 1, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1)   # 평면 위 2D 좌표축
    out = []
    for cnt in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        if cv2.contourArea(cnt) < 150: continue
        blob = np.zeros_like(mask); cv2.drawContours(blob, [cnt], -1, 1, -1)
        sel = (blob > 0) & (P[..., 2] > 0)
        pts = P[sel]; hs = hmap[sel]
        top = pts[hs > np.percentile(hs, 30)]                # 윗면 위주(옆면 노이즈 줄임)
        q = (top - a) @ np.c_[e1, e2] * 1000
        (cx, cy), (w, h), ang = cv2.minAreaRect(q.astype(np.float32))
        height = np.percentile(hs, 90); lo, hi = sorted((w, h))
        is_cube = SIDE_MM[0] <= lo and hi <= SIDE_MM[1] and hi / max(lo, 1) <= SQUARE_RATIO and abs(height - (lo + hi) / 2) < 0.4 * hi
        center = pts.mean(0)
        top_c = pts[hs > height - 4].mean(0)                  # 윗면 중심(로봇 터치·파지 기준점)
        axis = np.cos(np.radians(ang)) * e1 + np.sin(np.radians(ang)) * e2   # 큐브 한 변 방향(카메라 좌표, 단위벡터)
        out.append(dict(cube=is_cube, w=w, h=h, height=height, yaw=ang, center_cam_mm=center * 1000,
                        top_cam_mm=top_c * 1000, axis_cam=axis, cnt=cnt))
    return out, inl

def draw(color, res):
    img = color.copy()
    for r in res:
        c = (0, 220, 0) if r['cube'] else (0, 0, 255)
        cv2.drawContours(img, [r['cnt']], -1, c, 2)
        x, y, _, _ = cv2.boundingRect(r['cnt'])
        cv2.putText(img, f"{'CUBE' if r['cube'] else 'obj'} {r['w']:.0f}x{r['h']:.0f}x{r['height']:.0f}mm {r['yaw']:.0f}deg",
                    (x, max(15, y - 6)), 0, 0.5, c, 2)
    return img

if __name__ == '__main__':
    p, prof, flt, align = start(); scale = prof.get_device().first_depth_sensor().get_depth_scale()
    try:
        for _ in range(30): grab(p, flt, align)
        while True:
            color, depth, intr = grab(p, flt, align)
            res, inl = detect(color, depth, intr, scale); img = draw(color, res)
            if '--live' not in sys.argv:
                print(f'평면 inlier {inl*100:.0f}%')
                for r in res:
                    print(f"{'큐브' if r['cube'] else '기타'}: {r['w']:.1f} x {r['h']:.1f} mm, 높이 {r['height']:.1f} mm, "
                          f"회전 {r['yaw']:.1f}°, 카메라 기준 중심 {np.round(r['center_cam_mm']).tolist()} mm")
                cv2.imwrite('result.png', img); break
            cv2.imshow('cube', img)
            if cv2.waitKey(1) == ord('q'): break
    finally:
        p.stop()
