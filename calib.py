"""손목 카메라 → 플랜지(link6) 캘리브레이션. 장치를 직접 열지 않고 워커가 준 값만 씁니다.

절차 (큐브 1개를 책상에 고정, 티칭 모드로 손으로 움직이며):
  view  : 큐브가 보이는 자세 5~8개에서 각각 (위치·기울기를 다르게)
  touch : 닫힌 손가락 끝을 큐브 윗면 중심에 대고
  solve : T_ee_cam 계산, 점별 오차·RMS
  check : 다른 자세에서 큐브 위치(로봇 좌표)를 touch 값과 비교
알고리즘은 ~/output/2026-12-17/01_큐브_인식/calib.py 와 같습니다.
"""
from collections import deque
import numpy as np

FINGERTIP_MM = 135.8          # link6 → 닫힌 손가락 끝 (URDF)
# 터치 위치 보정 저장 조건: view 3개 이상, 서로 10° 이상 다른 플랜지 자세 2개 이상, RMS ≤ 5 mm
MIN_TOUCH_VIEWS, MIN_ORIENT_DEG, MAX_TOUCH_RMS_MM = 3, 10.0, 5.0


def rot_xyz(rx, ry, rz):      # PiPER end pose: extrinsic XYZ (= Rz Ry Rx), 도
    rx, ry, rz = np.radians([rx, ry, rz])
    Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
    Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
    Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def pose_to_T(pose):          # [x, y, z mm, rx, ry, rz 도] → 4x4
    T = np.eye(4); T[:3, :3] = rot_xyz(*pose[3:6]); T[:3, 3] = pose[:3]; return T


def kabsch(A, B):             # B ≈ R A + t
    ca, cb = A.mean(0), B.mean(0); U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    S = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]); R = Vt.T @ S @ U.T
    return R, cb - R @ ca


def solve(sets):
    """sets: [{'views': [{'T_be', 'p_cam'}], 'touch': [x,y,z] | None}] → (T_ee_cam, 점별 오차, RMS)."""
    A, B = [], []
    for s in sets:
        if s['touch'] is None: continue
        for v in s['views']:
            T = np.array(v['T_be']); A.append(v['p_cam'])
            B.append(T[:3, :3].T @ (np.array(s['touch']) - T[:3, 3]))   # 큐브를 플랜지 좌표로
    if len(A) < 4:
        raise ValueError(f'touch 까지 끝난 view 가 {len(A)}개입니다. 4개 이상 필요합니다.')
    A, B = np.array(A, float), np.array(B, float); R, t = kabsch(A, B)
    err = np.linalg.norm((A @ R.T + t) - B, axis=1)
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = t
    return T, err, float(np.sqrt((err ** 2).mean()))


def touch_translation(sets, R_ec):
    """회전 R_ec(ChArUco 결과)는 그대로 두고 위치 t 만 터치로 구함. 터치까지 끝난 모든 세트의 view 를 같이 씀.
    view i:  p_touch = R_be·(R_ec·p_cam + t) + t_be  →  t_i = R_beᵀ(p_touch − t_be) − R_ec·p_cam,  t = 평균 (최소제곱).
    → (t, view 별 잔차 |t_i − t| mm (= 로봇 좌표 큐브 위치 오차), RMS, 서로 MIN_ORIENT_DEG 이상 다른 자세 수)."""
    ts, Rs = [], []
    for s in sets:
        if s['touch'] is None: continue
        for v in s['views']:
            T = np.array(v['T_be'], float); Rs.append(T[:3, :3])
            ts.append(T[:3, :3].T @ (np.asarray(s['touch'], float) - T[:3, 3]) - R_ec @ np.asarray(v['p_cam'], float))
    if not ts: raise ValueError('터치까지 끝난 view 가 없습니다. [뷰 추가] 여러 개 → [터치]')
    ts = np.array(ts); t = ts.mean(0); err = np.linalg.norm(ts - t, axis=1)
    ang = lambda A, B: np.degrees(np.arccos(np.clip((np.trace(A.T @ B) - 1) / 2, -1, 1)))
    distinct = []
    for R in Rs:
        if all(ang(R, D) >= MIN_ORIENT_DEG for D in distinct): distinct.append(R)
    return t, err, float(np.sqrt((err ** 2).mean())), len(distinct)


def cube_in_base(T_be, T_ec, p_cam):
    return (np.asarray(T_be) @ np.asarray(T_ec) @ np.r_[p_cam, 1])[:3]


class Calib:
    """운영자 화면용. 데이터는 store.data['calib_sets'] 에 쌓고 저장합니다."""

    def __init__(self, store):
        self.store = store
        self.buf = deque(maxlen=10)      # 최근 프레임의 화면 중앙 큐브 윗면(카메라 좌표)

    @property
    def sets(self):
        return self.store.data.setdefault('calib_sets', [{'views': [], 'touch': None}])

    def on_vision(self, res):
        cubes = [d for d in res.get('dets', []) if d['cube']]
        self.buf.append(min(cubes, key=lambda d: abs(d['top_cam_mm'][0]) + abs(d['top_cam_mm'][1]))['top_cam_mm']
                        if cubes else None)

    def cube_in_cam(self):
        pts = [p for p in self.buf if p is not None]
        if len(pts) < self.buf.maxlen // 2:
            raise ValueError(f'큐브 검출 부족 ({len(pts)}/{self.buf.maxlen}). 자세를 바꿔 큐브가 잘 보이게 하세요.')
        return np.median(pts, 0)

    def add_view(self, pose):
        pc = self.cube_in_cam(); T = pose_to_T(pose); cur = self.sets[-1]
        cur['views'].append({'T_be': T.tolist(), 'p_cam': pc.tolist()}); self.store.save()
        return f'view {len(cur["views"])} 저장: 큐브(카메라) {np.round(pc, 1).tolist()} mm'

    def touch(self, pose):
        T = pose_to_T(pose); pb = T[:3, :3] @ [0, 0, self.store.data.get('fingertip_mm', FINGERTIP_MM)] + T[:3, 3]
        self.sets[-1]['touch'] = pb.tolist(); self.sets.append({'views': [], 'touch': None}); self.store.save()
        return f'touch 저장: 큐브 윗면(로봇) {np.round(pb, 1).tolist()} mm. 다음 view 는 새 큐브 위치로 쌓입니다.'

    def solve(self):
        T, err, rms = solve(self.sets)
        self.store.data['T_ee_cam'] = T.tolist(); self.store.data['calib_rms_mm'] = rms; self.store.save()
        return err, rms

    def refine_translation(self, out_path=None):
        """[회전은 ChArUco, 위치는 터치로 보정]. 조건을 만족할 때만 config 와 out_path(T_ee_cam.json, 기존은 .bak) 에 저장.
        회전은 ChArUco 결과(store 'T_ee_cam_charuco', ChArUco 저장·마법사 수집 때 따로 보관)를 씀 — 터치로 바뀐 T_ee_cam 을
        다시 쓰지 않음. 그 키가 없는 예전 config 만 T_ee_cam 의 회전을 씀 (rot_src 로 알림).
        → dict(t, old_t, err, rms, n_views, n_orient, rot_src, why[] (비면 저장됨))."""
        src = 'T_ee_cam_charuco' if self.store.data.get('T_ee_cam_charuco') else 'T_ee_cam'
        Tec = self.store.data.get(src)
        if not Tec: raise ValueError('먼저 ChArUco 캘리브레이션으로 회전을 구하세요')
        T = np.array(Tec, float); t, err, rms, n_or = touch_translation(self.sets, T[:3, :3])
        why = []
        if len(err) < MIN_TOUCH_VIEWS: why.append(f'view {len(err)}개 (≥ {MIN_TOUCH_VIEWS})')
        if n_or < 2: why.append(f'서로 {MIN_ORIENT_DEG:.0f}° 이상 다른 자세 {n_or}개 (≥ 2)')
        if rms > MAX_TOUCH_RMS_MM: why.append(f'RMS {rms:.1f} mm > {MAX_TOUCH_RMS_MM:.0f} mm (회전이 틀렸거나 터치·검출 오차)')
        res = dict(t=t, old_t=T[:3, 3].copy(), err=err, rms=rms, n_views=len(err), n_orient=n_or, rot_src=src, why=why)
        if not why:
            T[:3, 3] = t; self.store.data['T_ee_cam'] = T.tolist(); self.store.data['calib_rms_mm'] = round(rms, 2); self.store.save()
            if out_path:
                from handeye import write_out      # handeye 가 calib 를 import 하므로 여기서
                write_out(out_path, dict(T=T, t_std=rms, r_std=None, method='ChArUco 회전 + 터치 위치'), len(err), source='charuco+touch')
        return res

    def check(self, pose):
        Tec = self.store.data.get('T_ee_cam')
        if not Tec: raise ValueError('먼저 solve 하세요.')
        pb = cube_in_base(pose_to_T(pose), Tec, self.cube_in_cam())
        last = [s['touch'] for s in self.sets if s['touch']]
        diff = (pb - last[-1]) if last else None
        return pb, diff

    def reset(self):
        self.store.data['calib_sets'] = [{'views': [], 'touch': None}]; self.store.save()

    def counts(self):
        return sum(len(s['views']) for s in self.sets), sum(1 for s in self.sets if s['touch'])
