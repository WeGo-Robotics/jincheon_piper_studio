"""캘리브레이션 풀이(합성 데이터)와 트레이 정지 판정."""
import copy, json
import cv2
import numpy as np

from calib import rot_xyz, solve, pose_to_T, cube_in_base, kabsch
from cycle import grasp_targets, choose_rz
from store import MOCK_DEFAULTS
from vision import StabilityTracker, mock_dets


def test_solve_recovers_random_T_ec():
    rng = np.random.default_rng(7)
    T_ec = np.eye(4); T_ec[:3, :3] = rot_xyz(*rng.uniform(-20, 20, 3)); T_ec[:3, 3] = rng.uniform(-70, 70, 3)
    cube = np.array([300.0, 20.0, 30.0])                 # 큐브 윗면(로봇 좌표)
    views = []
    for _ in range(6):
        T_be = pose_to_T([*(cube + [rng.uniform(-80, 80), rng.uniform(-80, 80), rng.uniform(200, 320)]),
                          180 + rng.uniform(-20, 20), rng.uniform(-20, 20), rng.uniform(-60, 60)])
        p_cam = (np.linalg.inv(T_be @ T_ec) @ np.r_[cube, 1])[:3] + rng.normal(0, 0.3, 3)
        views.append({'T_be': T_be.tolist(), 'p_cam': p_cam.tolist()})
    T, err, rms = solve([{'views': views, 'touch': cube.tolist()}])
    dt = np.linalg.norm(T[:3, 3] - T_ec[:3, 3])
    dR = np.degrees(np.arccos(np.clip((np.trace(T[:3, :3].T @ T_ec[:3, :3]) - 1) / 2, -1, 1)))
    assert dt < 3.0 and dR < 0.5, (dt, dR)
    assert rms < 2.0 and len(err) == 6


def test_solve_needs_four_views():
    import pytest
    with pytest.raises(ValueError):
        solve([{'views': [{'T_be': np.eye(4).tolist(), 'p_cam': [0, 0, 1]}] * 3, 'touch': [0, 0, 0]}])


def test_kabsch_exact():
    A = np.random.default_rng(1).normal(size=(10, 3)) * 50; R = rot_xyz(10, -20, 30); t = np.array([1, 2, 3])
    R2, t2 = kabsch(A, A @ R.T + t)
    assert np.allclose(R2, R) and np.allclose(t2, t)


def test_grasp_targets_tool_down_and_offsets():
    cfg = MOCK_DEFAULTS; cube = {k: v for k, v in mock_dets()[0].items() if k != 'cnt'}
    T_be = pose_to_T([260, 0, 300, 180, 0, 0])
    approach, grasp, rpy, top = grasp_targets(T_be, cfg['T_ee_cam'], cube, cfg, 0.0)
    assert np.allclose(top, cube_in_base(T_be, cfg['T_ee_cam'], cube['top_cam_mm']))
    assert np.isclose(grasp[2], top[2] - 15 + 135.8) and np.isclose(approach[2] - grasp[2], cfg['approach_mm'])
    R = rot_xyz(*rpy); assert R[2, 2] < -0.99                 # 공구 z 가 아래
    assert abs(rpy[2]) <= 45                                  # 90° 대칭 중 가장 덜 도는 쪽


def test_choose_rz_nearest():
    assert np.isclose(choose_rz(80, 0), -10)
    assert np.isclose(choose_rz(-15, 170), 165)
    assert np.isclose(choose_rz(10, -100), -80)


def test_tracker_stable_and_hand():
    tr = StabilityTracker([200, 140, 448, 320], n=8, tol_mm=4.0, m=6)
    for i in range(5):
        assert tr.update(mock_dets(t=i * 0.1), i * 0.1)['stable'] is None
    r = tr.update(mock_dets(t=0.5), 0.5)                       # 8 중 6 이면 정지
    assert r['stable'] is not None and r['since'] == 0.0 and r['n'] == 6 and np.isclose(r['stable']['side_mm'], 40)
    r = tr.update(mock_dets(hand=True), 0.8)
    assert r['hand'] and r['stable'] is None and r['n'] == 0
    for i in range(8): tr.update(mock_dets(), 1 + i * 0.1)
    d = mock_dets(); d[0]['top_cam_mm'] = d[0]['top_cam_mm'] + [6, 0, 0]
    r = tr.update(d, 1.8); assert r['stable'] is not None and np.allclose(r['stable']['top_cam_mm'][0], 10, atol=0.5)   # 한 번 튐: 유지, 위치는 중앙값
    assert tr.update(mock_dets(), 1.9)['stable'] is not None
    assert tr.update([], 2.0)['stable'] is not None               # 한 번 놓침: 유지
    assert tr.update(mock_dets(), 2.1)['stable'] is not None
    rs = [tr.update(d, 2.2 + i * 0.1) for i in range(6)]          # 큐브가 6 mm 옮겨짐
    assert rs[1]['stable'] is None                                # 두 프레임 연속 다른 자리면 풀림 (옛 자리로 집지 않음)
    assert rs[-1]['stable'] is not None and np.isclose(rs[-1]['stable']['top_cam_mm'][0], 16, atol=0.5)   # 새 자리 6/8 → 다시 정지


def blob(w, h, height, cx=424, cy=250):
    pts = cv2.boxPoints(((cx, cy), (30, 10), 0)).astype(np.int32).reshape(-1, 1, 2)
    return dict(cube=False, w=w, h=h, height=height, yaw=0.0, center_cam_mm=np.zeros(3), top_cam_mm=np.zeros(3),
                axis_cam=np.array([1.0, 0, 0]), cnt=pts)


def test_hand_rule_any_blob_except_thin_cable():
    """검토 hand_rule.py: 손가락 하나·세 손가락·손끝·편 손이 크기 기준 때문에 손이 아니었고, 실기 케이블(43×7×52, 6×4×79)은
    높이 때문에 손이었음. 이제 손 = ROI 에 걸친 큐브 아닌 덩어리 전부, 짧은 변 < 10 mm 인 가는 것만 '기타'."""
    from vision import is_hand, hand_blobs
    cfg = copy.deepcopy(MOCK_DEFAULTS)
    for w, h, z in ((16, 50, 18), (45, 45, 25), (40, 55, 45), (55, 58, 30), (80, 60, 40)):
        b = blob(w, h, z); assert is_hand(b) and hand_blobs([b], cfg), (w, h, z)
        tr = StabilityTracker(cfg['tray_roi']); assert tr.update(mock_dets() + [b], 0)['hand'], (w, h, z)
    for w, h, z in ((43, 7, 52), (6, 4, 79), (33, 8, 33)):
        b = blob(w, h, z); assert not is_hand(b) and not hand_blobs([b], cfg), (w, h, z)
    assert is_hand(blob(float('nan'), 8, 33))                                             # 치수 못 믿으면 손
    tr = StabilityTracker(cfg['tray_roi'], n=8, tol_mm=4.0, m=6)
    for i in range(6):
        d = mock_dets(t=i * 0.1); d[0].update(w=27.0, h=26.0, height=27.0); r = tr.update(d + [blob(43, 7, 52)], i * 0.1)
        assert not r['hand'] and r['other'] == 1
    assert r['stable'] is not None and r['n'] == 6                 # 큐브 + 케이블 → 정지
    # 가장자리로 들어오는 팔뚝 + 손: 중심은 ROI 밖, 손끝만 ROI 안 → 손
    arm = dict(blob(70, 200, 40), cnt=np.array([[0, 250], [260, 250], [260, 330], [0, 330]], np.int32).reshape(-1, 1, 2))
    roi = cfg['tray_roi']; from vision import in_roi
    assert not in_roi(arm, roi) and hand_blobs([arm], cfg) and StabilityTracker(roi).update(mock_dets() + [arm], 0)['hand']
    far = dict(blob(70, 200, 40), cnt=np.array([[0, 250], [150, 250], [150, 330], [0, 330]], np.int32).reshape(-1, 1, 2))
    assert not hand_blobs([far], cfg)                               # ROI 에 안 걸친 것은 무시
    from vision import CameraWorker
    t = CameraWorker(dict(cfg, stable_mm=4.0, stable_min=5, thin_mm=8.0), mock=True).tracker
    assert (t.n, t.m, t.tol, t.thin) == (8, 5, 4.0, 8.0)
    t = CameraWorker(cfg, mock=True).tracker; assert (t.m, t.thin) == (6, 10.0)       # 새 키가 없는 config 도 기본값


def test_tracker_ignores_outside_roi():
    tr = StabilityTracker([0, 0, 100, 100], n=2)
    r = tr.update(mock_dets(hand=True), 0)                    # 둘 다 ROI 밖
    assert not r['hand'] and r['stable'] is None


def test_touch_translation_keeps_rotation_and_fixes_view_offset(tmp_path):
    """ChArUco 회전은 맞고 위치가 시선 방향으로 20 mm 틀린 경우 (실기 25 mm 오차) → 터치 view 로 위치만 복원, .bak 남김."""
    from calib import Calib, touch_translation
    from store import Store
    T_true = np.eye(4); T_true[:3, :3] = rot_xyz(-15.0, 1.2, -88.9); T_true[:3, 3] = [-65.5, 33.7, 55.9]
    T_bad = T_true.copy(); T_bad[:3, 3] += 20 * T_true[:3, 2]                    # 카메라 시선(z) 방향 20 mm
    store = Store(str(tmp_path / 'c.json'), copy.deepcopy(MOCK_DEFAULTS)); store.data['T_ee_cam'] = T_bad.tolist()
    rng = np.random.default_rng(1); sets = []
    for cube in ([290, 15, 4], [250, -60, 4]):                                    # 터치 세트 2개
        views = []
        for pose in ([150, -35, 305, 180, 30, 180], [170, 0, 300, 175, 25, 170], [140, -60, 290, -175, 35, -170]):
            T_be = pose_to_T(pose); p_cam = (np.linalg.inv(T_be @ T_true) @ np.r_[cube, 1])[:3] + rng.normal(0, 0.5, 3)
            views.append({'T_be': T_be.tolist(), 'p_cam': p_cam.tolist()})
        sets.append({'views': views, 'touch': list(np.add(cube, rng.normal(0, 0.5, 3)))})
    store.data['calib_sets'] = sets + [{'views': [], 'touch': None}]
    out = str(tmp_path / 'T_ee_cam.json'); open(out, 'w').write('{"old": 1}')
    r = Calib(store).refine_translation(out)
    assert not r['why'] and r['rms'] < 2.0 and r['n_views'] == 6 and r['n_orient'] >= 2, r['why']
    assert np.linalg.norm(r['t'] - T_true[:3, 3]) < 1.5 and np.linalg.norm(r['t'] - r['old_t']) > 18
    T = np.array(store.data['T_ee_cam']); assert np.allclose(T[:3, :3], T_true[:3, :3])         # 회전은 그대로
    assert np.allclose(json.load(open(out))['T_ee_cam_mm'], T) and json.load(open(out + '.bak')) == {'old': 1}
    # 같은 자세 view 만 / 회전이 틀린 경우는 저장 안 함
    one = [{'views': [sets[0]['views'][0]] * 3, 'touch': sets[0]['touch']}]
    _, _, _, n_or = touch_translation(one, T_true[:3, :3]); assert n_or == 1
    store.data['calib_sets'] = one; store.data['T_ee_cam'] = T_bad.tolist()
    r = Calib(store).refine_translation(None); assert r['why'] and '다른 자세' in r['why'][0] and store.data['T_ee_cam'] == T_bad.tolist()
    T_rot = T_bad.copy(); T_rot[:3, :3] = rot_xyz(-15.0, 1.2, -78.9)                                  # 회전 10° 틀림
    store.data['calib_sets'] = sets; store.data['T_ee_cam'] = T_rot.tolist()
    r = Calib(store).refine_translation(None); assert any('RMS' in w for w in r['why']), r['rms']


def test_refine_translation_uses_stored_charuco_rotation(tmp_path):
    """터치 보정 회전 출처 = T_ee_cam_charuco (T_ee_cam 회전이 바뀌어 있어도). 키가 없는 예전 config 만 T_ee_cam."""
    from calib import Calib
    from store import Store
    T_true = np.eye(4); T_true[:3, :3] = rot_xyz(-15.0, 1.2, -88.9); T_true[:3, 3] = [-65.5, 33.7, 55.9]
    rng = np.random.default_rng(2); views = []
    for pose in ([150, -35, 305, 180, 30, 180], [170, 0, 300, 175, 25, 170], [140, -60, 290, -175, 35, -170]):
        T_be = pose_to_T(pose); views.append({'T_be': T_be.tolist(),
                                              'p_cam': ((np.linalg.inv(T_be @ T_true) @ np.r_[290, 15, 4, 1])[:3] + rng.normal(0, 0.3, 3)).tolist()})
    store = Store(str(tmp_path / 'c.json'), copy.deepcopy(MOCK_DEFAULTS))
    T_rot = T_true.copy(); T_rot[:3, :3] = rot_xyz(-15.0, 1.2, -78.9)                  # T_ee_cam 회전 10° 틀림
    store.data.update(T_ee_cam=T_rot.tolist(), T_ee_cam_charuco=T_true.tolist(), calib_sets=[{'views': views, 'touch': [290, 15, 4]}])
    r = Calib(store).refine_translation(None)
    assert r['rot_src'] == 'T_ee_cam_charuco' and not r['why'] and np.linalg.norm(r['t'] - T_true[:3, 3]) < 1.5, r
    assert np.allclose(np.array(store.data['T_ee_cam'])[:3, :3], T_true[:3, :3])
    store.data['T_ee_cam_charuco'] = None; store.data['T_ee_cam'] = T_rot.tolist()
    assert Calib(store).refine_translation(None)['rot_src'] == 'T_ee_cam'


def test_hand_watch_finger_mask_and_near_field(tmp_path):
    """실기 grasp_test 6단계: 하강 중 벌린 손가락·근거리 덩어리 → '손' 으로 정지. 손가락 마스크 안은 제외,
    접근 높이 아래는 2 프레임 연속일 때만. 손 모양은 근거리에서도 손, 케이블은 아님."""
    import os
    import vision as V
    from handeye import MOCK_INTR
    T = np.eye(4); T[:3, :3] = rot_xyz(-15.0, 1.2, -88.9); T[:3, 3] = [-65.5, 33.7, 55.9]       # 실기 T_ee_cam
    cfg = dict(copy.deepcopy(MOCK_DEFAULTS), T_ee_cam=T.tolist(), tray_roi=[0, 0, 848, 480])
    mask = V.finger_mask(cfg, MOCK_INTR, 70)
    assert mask is not None and 0 < np.count_nonzero(mask) < mask.size / 2
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    finger = dict(blob(20, 70, 40), cnt=max(cnts, key=cv2.contourArea))                   # 손가락: 마스크 없으면 손
    big = blob(80, 60, 40, cx=120, cy=120); assert V.mask_frac(big, mask) == 0
    res = lambda *ds: dict(dets=list(ds), intr=MOCK_INTR)
    hw = V.HandWatch(cfg)
    assert V.hand_blobs([finger], cfg) and not hw.check(res(finger), 70)                     # 마스크가 손가락을 뺌
    assert hw.check(res(big), 70)                                                           # 멀리: 한 프레임이면 손
    hw.near = True; hw._run = 0
    for _ in range(3): assert not hw.check(res(finger, blob(43, 7, 52, cx=120, cy=120)), 70)   # 손가락·케이블
    for shape in ((16, 50, 18), (40, 55, 45), (80, 60, 40)):                                # 근거리: 손 모양은 2 프레임 연속이면 손
        b = blob(*shape, cx=120, cy=120); hw._run = 0
        assert not hw.check(res(b), 70) and hw.check(res(b), 70), shape
    assert not hw.check(res(), 70)
    assert V.HandWatch(cfg).check(dict(hand=True), 70) and not V.HandWatch(cfg).check(dict(hand=False), 70)   # 덩어리 목록 없으면 비전 판정
    cfg_px = dict(cfg, finger_mask_px=[[[0, 0], [300, 0], [300, 300], [0, 300]]])          # 현장 다각형이 있으면 그것
    assert not V.HandWatch(cfg_px).check(dict(dets=[big], intr=None), 70)
    color = np.zeros((480, 848, 3), np.uint8)
    what, path = V.hand_report(dict(frame=color), [big])
    assert '80×60 mm 높이 40 mm' in what and 'px [' in what and path and os.path.dirname(path) == V.HAND_DIR and os.path.exists(path)


def test_hand_rule_clips_blob_to_roi_real_frame_layout():
    """실기 오판(큐브 24×26×24 가 ROI 안, '손 감지'): ROI 밖 멀티탭+케이블 덩어리(minAreaRect 22×96×77 mm)의 외곽 상자가 ROI 와
    겹쳤고, ROI 안에는 가는 케이블(~7 mm)만 들어옴. 244×418·232×63 덩어리는 외곽 상자만 걸치고 픽셀은 거의 ROI 밖.
    → ROI 안 조각만 재서 기타. 검토: 가장자리로 3/6/9 mm 만 들어온 손가락(15 mm)·팔뚝(60 mm), 카메라에 가까운(들린) 손의
    12 mm 손가락은 손 (폭은 들어온 깊이가 아니라 테두리를 따라, mm/px 는 조각 자신의 깊이로)."""
    from vision import hand_blobs, is_hand
    from handeye import MOCK_INTR
    roi = [200, 140, 448, 320]; cfg = dict(copy.deepcopy(MOCK_DEFAULTS), tray_roi=roi)       # config.json 과 같은 ROI
    mmpp = 300.0 / MOCK_INTR['fx']                                                           # 작업대 300 mm → 0.49 mm/px
    px = lambda mm: int(round(mm / mmpp))
    def poly(*rects, mm=(30.0, 30.0, 30.0), z=300.0):          # 사각형들의 합 → 한 덩어리
        m = np.zeros((480, 848), np.uint8)
        for x0, y0, x1, y1 in rects: m[y0:y1, x0:x1] = 1
        cnt = max(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
        return dict(cube=False, w=mm[0], h=mm[1], height=mm[2], yaw=0.0, center_cam_mm=np.array([0, 0, z]),
                    top_cam_mm=np.zeros(3), axis_cam=np.array([1.0, 0, 0]), cnt=cnt)
    hand = lambda d, depth=None: bool(hand_blobs([d], cfg, intr=MOCK_INTR, depth=depth))
    cube = dict(mock_dets()[0], w=24.0, h=26.0, height=24.0, cnt=cv2.boxPoints(((420, 300), (50, 52), 0)).astype(np.int32).reshape(-1, 1, 2))
    strip = poly((60, 150, 150, 420), (150, 300, 300, 300 + px(7)), mm=(22, 96, 77))   # 멀티탭(밖) + 7 mm 케이블이 ROI 로 100 px
    big = poly((660, 0, 848, 480), (500, 0, 848, 130), mm=(244, 418, 60))             # ㄱ자: 외곽 상자만 ROI 와 겹침
    low = poly((640, 456, 848, 480), mm=(232, 63, 40))                                 # 모서리 8×4 px 만 ROI 안 (< 150 px → 무시)
    dets = [cube, strip, big, low]
    assert not hand_blobs(dets, cfg, intr=MOCK_INTR)
    tr = StabilityTracker(roi, 8, 4.0, 6)
    for i in range(8):
        r = tr.update([dict(cube, top_cam_mm=np.array([10.0, 5.0, 230.0]))] + dets[1:], i * 0.1, MOCK_INTR)
        assert not r['hand'] and r['other'] == 3
    assert r['stable'] is not None
    assert not hand(poly((0, 320, 848, 320 + px(7)), mm=(7, 400, 8)))                      # ROI 를 가로지르는 7 mm 케이블 → 기타
    assert not hand(poly((150, 400, 203, 440), mm=(20, 120, 30)))                           # ROI 안 3×40 px (< 150 px) → 무시
    # 가장자리로 조금만 들어온 손가락·팔뚝: 들어온 깊이 3/6/9 mm 라도 폭(15/60 mm)으로 → 손. 위·왼쪽 가장자리 모두
    for width in (15, 60):
        for depth_in in (3, 6, 9):
            left = poly((0, 280, 200 + px(depth_in), 280 + px(width)), mm=(width, 150, 40))
            top = poly((400, 0, 400 + px(width), 140 + px(depth_in)), mm=(width, 150, 40))
            assert hand(left) and hand(top), (width, depth_in)
            assert StabilityTracker(roi, 8, 4.0, 6).update([cube, left], 0.0, MOCK_INTR)['hand']
    # 들린 손: 손 대부분은 150 mm 로 가까워 덩어리 평균 깊이 155 mm, ROI 로 들어온 12 mm 손가락은 200 mm 깊이
    fw = int(round(12 * MOCK_INTR['fx'] / 200))
    raised = poly((0, 250, 160, 400), (160, 300, 230, 300 + fw), mm=(60, 90, 140), z=155.0)
    depth = np.full((480, 848), 300.0, np.float32); depth[250:400, 0:160] = 150; depth[300:300 + fw, 160:230] = 200
    assert hand(raised, depth)                                       # 조각 깊이 200 mm → 12 mm
    holes = depth.copy(); holes[300:300 + fw, 160:230] = 0           # 손가락 깊이 구멍 → 덩어리(155)·작업대(300) 중 큰 쪽 → 18 mm
    assert hand(raised, holes)
    nan_hand = dict(strip, center_cam_mm=np.array([0, 0, np.nan]), w=np.nan)           # 배율을 못 구하면 손 (안전 쪽)
    assert is_hand(nan_hand, roi=roi, intr=MOCK_INTR) and is_hand(nan_hand, roi=roi)
    assert not hand(strip, depth)                                    # 깊이가 있어도 멀티탭 케이블은 기타
    # 조각 자신의 깊이: 물건 위로 들려(180 mm) ROI 로 들어온 7 mm 케이블 → 기타. 깊이를 모르면 작업대 깊이로 키워 재서 손(안전 쪽)
    cw = int(round(7 * MOCK_INTR['fx'] / 180))
    lifted = poly((0, 200, 230, 200 + cw), mm=(7, 120, 120), z=180.0)
    d2 = np.full((480, 848), 300.0, np.float32); d2[200:200 + cw, 0:230] = 180
    assert not hand(lifted, d2)
    d2[200:200 + cw, 200:230] = 0; assert hand(lifted, d2)            # 조각 깊이 구멍 → max(180, 작업대 300) → 11.7 mm


def test_tracker_hand_block_off_keeps_stability():
    """block=False(hand_block): 손이 보여도 기록을 안 지우고 정지 판정, hand=False·seen=True (그림·로그용)."""
    tr = StabilityTracker([200, 140, 448, 320], 8, 4.0, 6, block=False)
    for i in range(8): r = tr.update(mock_dets(True, True, i * 0.1), i * 0.1)
    assert r['stable'] is not None and not r['hand'] and r['seen'] and r['other'] == 0
    tr.block = True; r = tr.update(mock_dets(True, True, 0.9), 0.9)
    assert r['hand'] and r['stable'] is None
    assert not StabilityTracker([200, 140, 448, 320]).update(mock_dets(True, False, 0), 0)['seen']
