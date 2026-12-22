"""ChArUco 보드로 손목 카메라(eye-in-hand) 자동 캘리브레이션.

보드: cv2.aruco.CharucoBoard((7, 5), 0.030, 0.022, DICT_5X5_100) — assets/charuco_7x5_30mm_A4.pdf 를 100% 로 인쇄
순서 (운영자 화면 비전·캘리브 → 'ChArUco 자동 캘리브레이션')
  1. 기준 자세 설정: 보드가 카메라 아래 약 30 cm 가운데 보이는 자세. 관절·끝점·보드 위치 저장
  2. 자세 생성: 보드 중심을 축으로 카메라 리그 전체를 10~25° 기울이고(방위 고르게) 시선축으로 ±15° 돌린 14개
  3. 자동 수집: 자세마다 MOVE_P 10%(고정) → 1초 정지 + 관절 정지 확인 → 5프레임 보드 자세 평균
     '거부'(이동 전 검사)는 건너뜀. 이동 중 중단·비상정지·카메라 끊김은 즉시 멈추고 유지(hold). 끝나면 기준 자세로 복귀
  4. 계산: cv2.calibrateHandEye 5가지 → T_base_board = T_base_flange·T_flange_cam·T_cam_board 의 흩어짐이 가장 작은 것
단위: 로봇 끝점 mm + extrinsic XYZ 도 (R = Rz·Ry·Rx). solvePnP 는 m 라서 board_pose 에서 바로 mm 로 바꿉니다. 모든 4x4 는 mm.
"""
import itertools, json, os, threading, time
import numpy as np, cv2
from PySide6.QtCore import QObject, Signal, Qt

from calib import rot_xyz, pose_to_T, touch_translation, cube_in_base, MIN_TOUCH_VIEWS, MAX_TOUCH_RMS_MM, FINGERTIP_MM
from robot import (check_pose_target, check_wrist, fresh, rot_angle, ik_check, piper_fk, MOCK_POSES, LIMITS, status_fault,
                   CAN_CTRL, MODE_NAMES)
from store import MOCK_DEFAULTS

# 인쇄 배율이 100% 가 아니면 config.json 의 charuco_square_mm 에 실측 칸 크기(50 mm 막대 실측 × 0.6)를 넣음. 마커는 같은 비율.
_SQ_MM = float(json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config.json'))).get('charuco_square_mm', 30.0))
BOARD_SIZE = (7, 5)


def set_board(square_mm):
    """보드 칸 크기(mm) 지정. 실기는 import 때 config.json 값, 시험은 30 mm 로 고정해서 config 값과 무관하게."""
    global SQUARE_M, MARKER_M, BOARD, BOARD_CENTER_MM
    SQUARE_M, MARKER_M = square_mm / 1000, square_mm * 22 / 30 / 1000
    BOARD = cv2.aruco.CharucoBoard(BOARD_SIZE, SQUARE_M, MARKER_M, cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100))
    BOARD_CENTER_MM = np.array([BOARD_SIZE[0] * square_mm / 2, BOARD_SIZE[1] * square_mm / 2, 0.0])


set_board(_SQ_MM)
MAX_BOARD_MM = 450.0            # 기준 자세에서 보드 중심까지 이보다 멀면 거부
JOINT_TOL_DEG = 2.0             # 수집 시작은 저장한 기준 관절에서 이 안일 때만
MIN_CORNERS, MAX_REPROJ_PX = 10, 1.5
SPEED = 10                      # 자동 수집 속도 % (고정)
SETTLE_S, STILL_S, STILL_DEG = 1.0, 0.3, 0.1
N_FRAMES, MIN_FRAMES = 5, 3     # 자세마다 5프레임, 3프레임 이상 검출돼야 샘플
MIN_SAMPLES = 8
CAM_TIMEOUT_S = 0.5
CUBE_WAIT_S = 1.5               # 자세마다 큐브 정지 판정을 기다리는 시간
# 후보: 방위 12 × 기울기 4 × 시선축 회전 3 × 보드 거리 3 = 432개 → IK 로 거른 뒤 15개
N_POSES, N_AZIMUTH, TILTS, ROLLS, DISTS = 15, 12, (10, 18, 26, 35), (-20, 0, 20), (-50, 0, 50)
IK_MARGIN_DEG = 3.0             # 자세 예측은 소프트 한계보다 3° 안쪽까지만 (이동 중 감시는 소프트 한계에서 중단)
MIN_J5_DEG = 10.0               # J5 가 0° 근처면 J4·J6 축이 겹쳐(특이점) 작은 자세 변화에 관절이 크게 돎
MAX_SAVE_MM, MAX_SAVE_DEG = 5.0, 1.0      # 보드 위치 흩어짐이 이보다 크면 저장하지 않음
# 회전 관측도: 이보다 작으면 위치(특히 카메라 시선 방향)를 못 정함 → 자동 저장 안 함. 합성 시험에서 시선축 회전만 + 5° 기울기 =
# 0.06 rad / 16°(위치 오차 4~6 mm), 두 방향 기울기 = 0.35~0.5 rad / 45~54°. 보드 위치 흩어짐은 이 경우에도 0.8 mm 로 정상이라 못 잡음
OBS_MIN_RAD, AXIS_SPREAD_MIN_DEG = 0.15, 25.0
OUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'T_ee_cam.json')     # 프로젝트 폴더 안 (다른 PC·계정에서도 같음). tools/grasp_test.py 기본값
METHODS = [('TSAI', cv2.CALIB_HAND_EYE_TSAI), ('PARK', cv2.CALIB_HAND_EYE_PARK), ('HORAUD', cv2.CALIB_HAND_EYE_HORAUD),
           ('ANDREFF', cv2.CALIB_HAND_EYE_ANDREFF), ('DANIILIDIS', cv2.CALIB_HAND_EYE_DANIILIDIS)]
W, H = 848, 480
MOCK_INTR = dict(fx=615.0, fy=615.0, ppx=424.0, ppy=240.0, coeffs=[0.0] * 5)


# ---------------------------------------------------------------- 보드 검출
def K_dist(intr):
    K = np.array([[intr['fx'], 0, intr['ppx']], [0, intr['fy'], intr['ppy']], [0, 0, 1.0]])
    return K, np.asarray(intr.get('coeffs') or [0.0] * 5, float)[:5]


def board_pose(bgr, intr):
    """컬러 영상 → (T_cam_board 4x4 mm | None, dict(n 코너 수, err_px 재투영 RMS, why 거부 사유))."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    cc, ci, _, _ = cv2.aruco.CharucoDetector(BOARD).detectBoard(gray)
    n = 0 if ci is None else len(ci)
    if n < MIN_CORNERS: return None, dict(n=n, err_px=None, why=f'코너 {n}개 (< {MIN_CORNERS})')
    obj, img = BOARD.matchImagePoints(cc, ci)
    K, dist = K_dist(intr)
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist)
    if not ok: return None, dict(n=n, err_px=None, why='solvePnP 실패')
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    err = float(np.sqrt(np.mean(np.sum((proj - img).reshape(-1, 2) ** 2, 1))))
    if err > MAX_REPROJ_PX: return None, dict(n=n, err_px=err, why=f'재투영 {err:.2f} px (> {MAX_REPROJ_PX})')
    T = np.eye(4); T[:3, :3] = cv2.Rodrigues(rvec)[0]; T[:3, 3] = tvec.ravel() * 1000.0     # m → mm
    return T, dict(n=n, err_px=err, why=None)


def proj(M):
    """3x3 → 가장 가까운 회전 행렬."""
    U, _, Vt = np.linalg.svd(M); return U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt


def mean_T(Ts):
    T = np.eye(4); T[:3, :3] = proj(sum(T_[:3, :3] for T_ in Ts)); T[:3, 3] = np.mean([T_[:3, 3] for T_ in Ts], 0); return T


def T_to_pose(T):
    """4x4 → PiPER 끝점 [x, y, z mm, rx, ry, rz 도] (R = Rz·Ry·Rx 의 역)."""
    R = T[:3, :3]
    rx, ry, rz = np.degrees([np.arctan2(R[2, 1], R[2, 2]), np.arcsin(-np.clip(R[2, 0], -1, 1)), np.arctan2(R[1, 0], R[0, 0])])
    return [float(v) for v in T[:3, 3]] + [float(rx), float(ry), float(rz)]


# ---------------------------------------------------------------- 자세 생성
def rot(axis, deg):
    a = np.asarray(axis, float); return cv2.Rodrigues(a / np.linalg.norm(a) * np.radians(deg))[0]


def rot_info(Rs):
    """플랜지 회전들 → 위치 정보행렬 Σ_{i<j} (R_iᵀR_j − I)ᵀ(R_iᵀR_j − I) (핸드-아이 위치식 (R_A − I)·t = … 의 계수)."""
    M = np.zeros((3, 3))
    for a, b in itertools.combinations(Rs, 2):
        D = a.T @ b - np.eye(3); M += D.T @ D
    return M


def observability(Rs):
    """플랜지 회전들 → (σ_min rad, 회전축 퍼짐 °, 약한 방향(플랜지 좌표)).
    σ_min = 쌓은 (R_ij − I) 의 최소 특이값 / √쌍수 ≈ 가장 약한 방향 둘레의 RMS 회전량. 0 이면 그 방향 위치를 못 정함.
    축 퍼짐 = 상대 회전축들이 주축에서 벗어난 정도 (모두 한 축이면 0°, 평면에 고르게 45°)."""
    n = len(Rs) * (len(Rs) - 1) // 2
    if n == 0: return 0.0, 0.0, np.array([0, 0, 1.0])
    w, V = np.linalg.eigh(rot_info(Rs)); S = np.zeros((3, 3))
    for a, b in itertools.combinations(Rs, 2):
        rv = cv2.Rodrigues(a.T @ b)[0].ravel(); th = np.linalg.norm(rv)
        if th > 1e-9: S += np.outer(rv, rv) / th          # 회전각 가중
    ws = np.clip(np.linalg.eigvalsh(S), 0, None)
    spread = float(np.degrees(np.arctan(np.sqrt((ws[0] + ws[1]) / ws[2])))) if ws[2] > 1e-12 else 0.0
    return float(np.sqrt(max(w[0], 0.0) / n)), spread, V[:, 0]


def tilt_axes(poses, ref, view_f, min_sep_deg=45.0, min_deg=5.0):
    """기준 대비 회전 중 카메라 시선축(플랜지 좌표 view_f)에 수직인 성분(= 기울기)의 축 방향 수 (서로 min_sep 이상)."""
    R0, v, axes = rot_xyz(*ref[3:6]), np.asarray(view_f, float) / np.linalg.norm(view_f), []
    for p in poses:
        rv = cv2.Rodrigues(R0.T @ rot_xyz(*p[3:6]))[0].ravel(); rv = rv - (rv @ v) * v
        if np.degrees(np.linalg.norm(rv)) < min_deg: continue
        a = rv / np.linalg.norm(rv)
        if all(np.degrees(np.arccos(min(1.0, abs(a @ b)))) > min_sep_deg for b in axes): axes.append(a)
    return len(axes)


def gen_poses(T_bf0, T_fc, T_cb0, q0, cfg, n=N_POSES):
    """보드 중심을 축으로 카메라 리그 전체를 돌리고 시선 방향으로 ±50 mm 당긴 플랜지 자세 n개 (카메라는 계속 보드 중심을 봄).
    후보 432개 = 방위 12 × 기울기 10~35° × 시선축 회전 ±20° × 거리 ±50 mm. 작업공간·손가락 끝·IK(기준 관절에서, 소프트 한계·
    회전 ≤ 60°)를 통과하고 |J5| ≥ 10°(손목 특이점 회피)인 것 중에서 위치 정보행렬의 최소 고유값이 가장 커지게 탐욕 선택
    (E-최적: 가장 약한 방향을 키움 → 시선축 회전만 모이는 일을 막고 두 방향 기울기를 넣음).
    순서는 기준 관절에서 관절 공간 최근접. 직전 자세에서 관절 60° 넘게 도는 자세는 건너뛰고 그 자리에서 갈 수 있는 다른 후보로 채움.
    PiPER 는 J5 ±70° 라 30 cm 위에서 똑바로 내려다보는 자세가 안 나와서, 고정 패턴 대신 '되는 것 중에서' 고릅니다.
    T_fc 는 추정값(이전 캘리브 또는 '카메라 = 플랜지')이면 됩니다: 틀린 만큼 보드가 화면에서 조금 밀릴 뿐."""
    T_bc0 = np.asarray(T_bf0) @ np.asarray(T_fc)
    pc = T_cb0[:3, :3] @ BOARD_CENTER_MM + T_cb0[:3, 3]              # 보드 중심 (카메라 좌표, mm)
    pivot = T_bc0[:3, :3] @ pc + T_bc0[:3, 3]
    v = T_bc0[:3, :3] @ (pc / np.linalg.norm(pc))                   # 시선축 (로봇 좌표)
    e1 = T_bc0[:3, 0] - (T_bc0[:3, 0] @ v) * v; e1 /= np.linalg.norm(e1); e2 = np.cross(v, e1)
    mx, feas, p0 = cfg.get('max_joint_change_deg', 60.0), [], T_to_pose(T_bf0)
    for k, tilt, roll, dd in itertools.product(range(N_AZIMUTH), TILTS, ROLLS, DISTS):
        phi = 2 * np.pi * k / N_AZIMUTH
        R = rot(np.cos(phi) * e1 + np.sin(phi) * e2, tilt) @ rot(v, roll)
        A = np.eye(4); A[:3, :3] = R; A[:3, 3] = pivot - R @ pivot - dd * (R @ v)      # dd > 0: 보드에서 멀어짐
        T = A @ T_bf0; p = T_to_pose(T)
        if check_pose_target(p[:3], p[3:], cfg) or check_wrist(p0, p[3:], tool_down=False): continue
        why, q = ik_check(p, q0, max_change=mx, margin=IK_MARGIN_DEG)
        if not why and abs(q[4]) >= MIN_J5_DEG: feas.append((p, q, T[:3, :3]))
    if not feas: return []
    Rs = np.array([f[2] for f in feas]); D = np.einsum('aji,bjk->abik', Rs, Rs) - np.eye(3)     # D[a, b] = R_aᵀR_b − I
    P = np.einsum('abji,abjk->abik', D, D)                      # 쌍 (a, b) 의 위치 정보
    score = lambda Ms: np.linalg.eigvalsh(Ms)[..., 0] + 1e-3 * np.trace(Ms, axis1=-2, axis2=-1)   # 최소 고유값 (처음엔 큰 회전)
    R0 = T_bf0[:3, :3]
    idx = [int(np.argmax([rot_angle(R0, r) for r in Rs]))]; M = np.zeros((3, 3))
    while len(idx) < min(n, len(feas)):
        rest = np.array([i for i in range(len(feas)) if i not in idx])
        cand = M + P[idx][:, rest].sum(0); i = int(rest[np.argmax(score(cand))]); M = M + P[idx, i].sum(0); idx.append(i)
    out, bad, cur, M = [], set(), np.asarray(q0, float), np.zeros((3, 3))
    near = lambda i: np.abs(feas[i][1] - cur).max()            # 최대 관절 차이
    while len(out) < min(n, len(feas)):
        nxt = [i for i in idx if i not in out and i not in bad and near(i) <= mx]
        if nxt: i = min(nxt, key=near)                          # 관절 공간 최근접
        else:      # 고른 자세가 모두 60° 넘게 멀면 그 자리에서 갈 수 있는 다른 후보 중 정보가 가장 큰 것으로 채움
            nxt = [i for i in range(len(feas)) if i not in out and i not in bad and near(i) <= mx]
            if not nxt: break                                   # 더 못 감 → generate 가 12개 미만 경고
            i = max(nxt, key=lambda i: score(M + P[out, i].sum(0)))
        why, q = ik_check(feas[i][0], cur, max_change=mx, margin=IK_MARGIN_DEG)      # 수집 순서대로 이어 푼 해 (predict·로봇 검사와 같음)
        if why or abs(q[4]) < MIN_J5_DEG: bad.add(i); continue
        M = M + P[out, i].sum(0); out.append(i); cur = q
    return [feas[i][0] for i in out]


def predict(poses, start_pose, start_q, cfg):
    """자세 목록 사전 검사 → (사유 | None) 목록. 작업공간·손가락 끝 높이·자세 범위·기준 대비 손목 회전에
    IK(PiPER DH, 수집 순서대로 직전 통과 자세의 관절에서 이어 풂): 소프트 한계(J5 ±68° 포함)·한 번 이동에 관절 60° 넘게 회전."""
    out, q = [], start_q
    for p in poses:
        why = check_pose_target(p[:3], p[3:], cfg) or check_wrist(start_pose, p[3:], tool_down=False)
        if not why:
            why, qn = ik_check(p, q, max_change=cfg.get('max_joint_change_deg', 60.0), margin=IK_MARGIN_DEG)
            if not why: q = qn
        out.append(why)
    return out


def axis_count(poses, ref, min_sep_deg=20.0):
    """기준 자세 대비 회전축이 서로 min_sep 이상 다른 것의 개수 (Tsai/Park 는 회전축이 여러 방향이어야 함)."""
    R0, axes = rot_xyz(*ref[3:6]), []
    for p in poses:
        rv = cv2.Rodrigues(R0.T @ rot_xyz(*p[3:6]))[0].ravel()
        if np.linalg.norm(rv) < 1e-6: continue
        a = rv / np.linalg.norm(rv)
        if all(np.degrees(np.arccos(min(1.0, abs(a @ b)))) > min_sep_deg for b in axes): axes.append(a)
    return len(axes)


# ---------------------------------------------------------------- 계산
def spread(samples, T_fc):
    """T_base_board 흩어짐: (위치 RMS mm, 자세 RMS 도). 보드는 고정이므로 0 이 이상적."""
    Ts = [Tbf @ T_fc @ Tcb for Tbf, Tcb in samples]
    t = np.array([T[:3, 3] for T in Ts]); Rm = mean_T(Ts)[:3, :3]
    return (float(np.sqrt(np.mean(np.sum((t - t.mean(0)) ** 2, 1)))),
            float(np.sqrt(np.mean([rot_angle(Rm, T[:3, :3]) ** 2 for T in Ts]))))


def refine(samples, T):
    """AX = ZB 를 모든 샘플로 한꺼번에 풂(= 보드 위치 흩어짐 최소). 회전은 번갈아 투영, 위치는 선형 최소제곱.
    calibrateHandEye 는 자세 쌍의 상대 운동만 써서 기울기 25° 안팎에서는 위치가 1~3 mm 흔들림 → 최선 결과에서 시작해 다듬음."""
    RX = T[:3, :3]
    for _ in range(20):
        RZ = proj(sum(a[:3, :3] @ RX @ b[:3, :3] for a, b in samples))
        RX = proj(sum(a[:3, :3].T @ RZ @ b[:3, :3].T for a, b in samples))
    A = np.vstack([np.hstack([a[:3, :3], -np.eye(3)]) for a, _ in samples])
    y = np.concatenate([-a[:3, 3] - a[:3, :3] @ RX @ b[:3, 3] for a, b in samples])
    out = np.eye(4); out[:3, :3] = RX; out[:3, 3] = np.linalg.lstsq(A, y, rcond=None)[0][:3]; return out


def solve(samples):
    """samples [(T_base_flange, T_cam_board)] mm → (최선 dict(method, T, t_std, r_std), 방법별 목록 + 최선+LS)."""
    if len(samples) < MIN_SAMPLES: raise ValueError(f'좋은 샘플 {len(samples)}개 — {MIN_SAMPLES}개 이상 필요')
    Rg = [a[:3, :3] for a, _ in samples]; tg = [a[:3, 3].reshape(3, 1) for a, _ in samples]
    Rt = [b[:3, :3] for _, b in samples]; tt = [b[:3, 3].reshape(3, 1) for _, b in samples]
    rows = []
    for name, m in METHODS:
        try:
            R, t = cv2.calibrateHandEye(Rg, tg, Rt, tt, method=m)
            if not (np.all(np.isfinite(R)) and np.all(np.isfinite(t)) and abs(np.linalg.det(R) - 1) < 1e-3):
                raise ValueError('결과가 회전 행렬이 아님')
            T = np.eye(4); T[:3, :3] = R; T[:3, 3] = t.ravel()
            ts, rs = spread(samples, T)
            rows.append(dict(method=name, T=T, t_std=ts, r_std=rs, score=ts + 5.0 * rs))   # 30 cm 에서 1° ≈ 5 mm
        except cv2.error:
            rows.append(dict(method=name, T=None, why='OpenCV 계산 실패 (자세 다양성·잡음)'))
        except ValueError as e:
            rows.append(dict(method=name, T=None, why=str(e)))
    ok = [r for r in rows if r['T'] is not None]
    if not ok: raise ValueError('모든 방법이 실패했습니다')
    b = min(ok, key=lambda r: r['score']); T = refine(samples, b['T']); ts, rs = spread(samples, T)
    rows.append(dict(method=b['method'] + '+LS', T=T, t_std=ts, r_std=rs, score=ts + 5.0 * rs))
    best = dict(min(rows[-1:] + ok, key=lambda r: r['score']))
    # 보드 위치 흩어짐은 회전축이 한 방향뿐이어도 작게 나옴(그 방향 위치가 아무 값이어도 맞음) → 상대 운동으로 따로 검사
    obs, axis_deg, weak_f = observability([a[:3, :3] for a, _ in samples])
    view = np.degrees(np.arccos(min(1.0, abs(weak_f @ best['T'][:3, 2]))))     # 약한 방향과 카메라 시선의 각
    best.update(obs=obs, axis_deg=axis_deg, weak_view_deg=float(view), weak=None)
    if obs < OBS_MIN_RAD or axis_deg < AXIS_SPREAD_MIN_DEG:
        best['weak'] = (f'회전축 부족 — {"시선" if view < 45 else "한"} 방향 거리 불확실 (회전 관측 {obs:.2f} rad < {OBS_MIN_RAD}, '
                        f'축 퍼짐 {axis_deg:.0f}° / 기준 {AXIS_SPREAD_MIN_DEG:.0f}°, 약한 방향 ∠시선 {view:.0f}°)')
    return best, rows


def write_out(path, best, n, source='charuco'):
    """grasp_test 용 {"T_ee_cam_mm": 4x4}. 기존 파일은 .bak 으로 남김."""
    if os.path.exists(path): os.replace(path, path + '.bak')
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump({'T_ee_cam_mm': best['T'].tolist(), 'rms_mm': best['t_std'], 'rot_std_deg': best['r_std'],
                   'method': best['method'], 'samples': n, 'source': source}, f, indent=1)
    os.replace(tmp, path)


# ---------------------------------------------------------------- 영상 공급
class LiveSource:
    """CameraWorker 결과의 원본 컬러 + RealSense 컬러 내부 파라미터. 끊김·오류·0.5 s 넘게 오래되면 None."""

    def __init__(self, camera):
        self.r = None; camera.result.connect(self._on, Qt.DirectConnection)   # 화면 스레드가 막혀 있어도 최신 프레임

    def _on(self, r):
        self.r = r

    def __call__(self):
        r = self.r
        if r is None or r.get('error') or r.get('color') is None or not r.get('intr') or time.monotonic() - r['t'] > CAM_TIMEOUT_S:
            return None
        return dict(color=r['color'], intr=r['intr'], t=r['t'])


PX_SQ, MARGIN_PX = 120, 40       # 보드 그림: 칸당 정수 픽셀 (칸 크기가 28.8 mm 같은 값이어도 그림 크기는 정수)
_BOARD_IMG = {}


def render_board(T_cb, intr, size=(W, H)):
    """mock·시험용: 카메라에서 본 보드 영상을 합성 (평면 호모그래피, 왜곡 없음). 칸 크기와 무관하게 동작."""
    key = (SQUARE_M, MARKER_M)
    if key not in _BOARD_IMG:
        w, h = (BOARD_SIZE[i] * PX_SQ + 2 * MARGIN_PX for i in (0, 1))
        _BOARD_IMG[key] = BOARD.generateImage((w, h), marginSize=MARGIN_PX)
    K, _ = K_dist(intr); ppm = PX_SQ / (SQUARE_M * 1000)        # 보드 그림 픽셀 / mm
    S = np.array([[ppm, 0, MARGIN_PX - 0.5], [0, ppm, MARGIN_PX - 0.5], [0, 0, 1.0]])   # 보드 mm → 보드 그림 픽셀
    Hm = K @ np.column_stack([T_cb[:3, 0], T_cb[:3, 1], T_cb[:3, 3]]) @ np.linalg.inv(S)
    img = cv2.warpPerspective(_BOARD_IMG[key], Hm, size, flags=cv2.INTER_LINEAR, borderValue=90)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def mock_board_T(q=None, T_fc=None):
    """mock 보드 위치: OBSERVE 카메라 시선이 작업대(z=0)와 만나는 곳에 보드 중심, 보드는 작업대에 평평, 영상 가로와 나란히."""
    T_bc = piper_fk(MOCK_POSES['OBSERVE'] if q is None else q) @ np.asarray(MOCK_DEFAULTS['T_ee_cam'] if T_fc is None else T_fc, float)
    o, z = T_bc[:3, 3], T_bc[:3, 2]; c = o - o[2] / z[2] * z
    zb = np.array([0, 0, -1.0]); xb = T_bc[:3, 0] - (T_bc[:3, 0] @ zb) * zb; xb /= np.linalg.norm(xb)
    T = np.eye(4); T[:3, :3] = np.column_stack([xb, np.cross(zb, xb), zb]); T[:3, 3] = c - T[:3, :3] @ BOARD_CENTER_MM
    return T


class MockBoardCam:
    """mock 전용: 로봇 끝점과 '참' T_ee_cam·보드 위치로 보드 영상을 합성(검출·PnP 를 실제로 거침). lost=True → 끊김."""

    def __init__(self, robot, T_fc=None, T_bb=None, intr=MOCK_INTR):
        self.robot, self.intr, self.lost = robot, intr, False
        self.T_fc = np.asarray(MOCK_DEFAULTS['T_ee_cam'] if T_fc is None else T_fc, float)
        self.T_bb = mock_board_T(T_fc=self.T_fc) if T_bb is None else np.asarray(T_bb, float)

    def __call__(self):
        s = self.robot.last
        if self.lost or not fresh(s): return None
        T_cb = np.linalg.inv(pose_to_T(s['pose']) @ self.T_fc) @ self.T_bb
        return dict(color=render_board(T_cb, self.intr), intr=self.intr, t=time.monotonic())


def mock_cube_top(T_fc=None):
    """mock 큐브 윗면 중심(로봇 mm): 보드 가로 방향 중심에서 130 mm (보드 너머, 로봇에서 먼 쪽) 작업대 위 40 mm 큐브.
    카메라가 앞으로 기울어 내려다봐서 먼 쪽이 수집 자세 대부분(16 중 14)에서 화면 안에 들어옴."""
    T_bb = mock_board_T(T_fc=T_fc); c = T_bb[:3, :3] @ BOARD_CENTER_MM + T_bb[:3, 3]
    return c - 130.0 * T_bb[:3, 0] + [0, 0, 40.0]


class MockCubeSource:
    """mock 전용: 고정 큐브를 '참' T_ee_cam 으로 카메라 좌표에 옮김(+0.3 mm 잡음). 화면 밖·피드백 없으면 None."""

    def __init__(self, robot, p_base=None, T_fc=None, intr=MOCK_INTR, seed=0):
        self.robot, self.intr, self.rng = robot, intr, np.random.default_rng(seed)
        self.T_fc = np.asarray(MOCK_DEFAULTS['T_ee_cam'] if T_fc is None else T_fc, float)
        self.p = np.asarray(mock_cube_top(self.T_fc) if p_base is None else p_base, float)

    def __call__(self, since=None):
        s = self.robot.last
        if not fresh(s): return None
        p = (np.linalg.inv(pose_to_T(s['pose']) @ self.T_fc) @ np.r_[self.p, 1])[:3]
        u, v = self.intr['fx'] * p[0] / p[2] + self.intr['ppx'], self.intr['fy'] * p[1] / p[2] + self.intr['ppy']
        if p[2] <= 0 or not (40 <= u <= W - 40 and 40 <= v <= H - 40): return None
        return p + self.rng.normal(0, 0.3, 3)


# ---------------------------------------------------------------- 수집 진행
class Stop(Exception):
    pass


class HandEye(QObject):
    """운영자 화면용. 수집은 별도 스레드(직선 코드)에서, 로봇 명령은 RobotWorker 큐로."""
    changed = Signal()
    log = Signal(str)

    def __init__(self, robot, store, source, out_path=None, parent=None):
        super().__init__(parent)
        self.robot, self.store, self.source, self.out_path = robot, store, source, out_path
        self.settle_s, self.still_s = SETTLE_S, STILL_S
        self.start = None            # dict(joints, pose, T_cb)
        self.poses = []              # dict(pose, check, status todo|move|ok|skip|fail, info)
        self.samples = []            # [(T_base_flange, T_cam_board)] mm
        self.cube_source = None      # 마법사: cube_source(since) → 큐브 윗면 중심(카메라 mm) | None. 자세마다 큐브 view 도 기록
        self.cube_views = []         # [{'T_be', 'p_cam'}] (calib.touch_translation 형식)
        self.best = self.rows = None; self.saved = False
        self.running = False; self.cur = None; self.msg = '보드를 카메라 아래 약 30 cm 가운데에 두고 [기준 자세 설정]'
        self._done, self._cv = {}, threading.Condition()
        self._stop = threading.Event(); self._why = None; self._fail = False
        robot.cmd_done.connect(self._on_done, Qt.DirectConnection)
        robot.aborted.connect(lambda why: self.stop(f'로봇 정지: {why}', halt=False, fail=True), Qt.DirectConnection)
        robot.estopped.connect(lambda: self.stop('비상정지', halt=False), Qt.DirectConnection)

    # -------- 운영 API (화면 스레드)
    def set_base(self):
        if self.running: return '수집 중입니다'
        s = self.robot.last
        if not fresh(s): return '로봇 피드백이 없습니다'
        try: Ts, infos = self.capture()
        except Stop as e: return str(e)
        if len(Ts) < MIN_FRAMES:
            return f'보드 검출 실패 ({len(Ts)}/{N_FRAMES}): {infos[-1]["why"] if infos else "영상 없음"}'
        T_cb = mean_T(Ts); d = np.linalg.norm(T_cb[:3, :3] @ BOARD_CENTER_MM + T_cb[:3, 3])
        if d > MAX_BOARD_MM: return f'보드가 너무 멂: {d:.0f} mm (> {MAX_BOARD_MM:.0f} mm). 약 30 cm 로 가까이'
        self.start = dict(joints=list(s['joints']), pose=list(s['pose']), T_cb=T_cb)
        self.poses, self.best, self.rows = [], None, None   # 샘플은 유지: 보드가 고정이면 여러 기준 자세의 샘플을 합쳐 계산
        return self._say(f'기준 자세 저장 · 누적 샘플 {len(self.samples)}개 · 보드 중심까지 {d:.0f} mm · 코너 {min(i["n"] for i in infos if i["why"] is None)}개')

    def generate(self):
        if self.running: return '수집 중입니다'
        if not self.start: return '먼저 [기준 자세 설정]'
        T_fc = np.asarray(self.store.data.get('T_ee_cam') or np.eye(4), float)   # 추정값: 이전 캘리브 또는 카메라=플랜지
        poses = gen_poses(pose_to_T(self.start['pose']), T_fc, self.start['T_cb'], self.start['joints'], self.store.data)
        checks = predict(poses, self.start['pose'], self.start['joints'], self.store.data)
        self.poses = [dict(pose=p, check=c, status='todo', info='') for p, c in zip(poses, checks)]
        self.best, self.rows = None, None
        n_ok = sum(not p['check'] for p in self.poses)
        good = [p['pose'] for p in self.poses if not p['check']]
        obs, axis_deg, _ = observability([rot_xyz(*p[3:6]) for p in good])
        warn = '' if n_ok >= 12 else ' — 도달 가능한 자세가 적음: 기준 자세를 바꾸세요 (보드를 조금 앞·아래로, 손목이 덜 꺾이게)'
        if n_ok >= 2 and (obs < OBS_MIN_RAD or axis_deg < AXIS_SPREAD_MIN_DEG): warn += ' — 회전축 부족: 위치가 불확실해짐. 기준 자세를 바꾸세요'
        return self._say(f'자세 {len(poses)}개 생성 · 예측 통과 {n_ok}개 · 회전 관측 {obs:.2f} rad · 축 퍼짐 {axis_deg:.0f}° · '
                         f'기울기축 {tilt_axes(good, self.start["pose"], T_fc[:3, 2])}방향' + warn)

    def run_async(self):
        if self.running: return '이미 수집 중입니다'
        if not self.poses: return '먼저 [자세 생성]'
        why = self.not_ready()
        if why: return f'자동 수집 거부: {why}'
        if not any(p['status'] == 'todo' for p in self.poses): return '남은 자세가 없습니다. [자세 생성] 으로 다시 만드세요'
        d = self.start_offset()
        if d is None or d > JOINT_TOL_DEG:
            return f'기준 자세에서만 시작합니다 (관절 차이 {d if d is not None else float("nan"):.1f}° > {JOINT_TOL_DEG:.0f}°) — [기준 자세로]'
        self.running = True; self._stop.clear(); self._why = None; self._fail = False
        self._rgen = self.robot.gen          # 이 세대로만 명령: 그 뒤 halt·비상정지가 있었으면 로봇이 실행하지 않음
        with self._cv: self._done.clear()
        threading.Thread(target=self._run, daemon=True).start()
        self._say('자동 수집 시작'); return None

    def not_ready(self):
        """자동 수집 전·매 자세 전: 워커 READY, 피드백·오류 없음, CAN 모드. 문제 없으면 None (티칭 모드면 워커는 READY 여도 거부)."""
        s = self.robot.last
        if self.robot.state != 'READY': return f'로봇이 준비 상태가 아님 ({self.robot.state}) — [CAN 모드 전환]'
        f = status_fault(s)
        if f: return f
        if s.get('ctrl_mode') != CAN_CTRL:
            return f'CAN 모드가 아님 ({MODE_NAMES.get(s.get("ctrl_mode"), s.get("ctrl_mode"))}) — 티칭 모드를 끄고 [CAN 모드 전환]'
        return None

    def start_offset(self):
        """현재 관절과 저장한 기준 관절의 최대 차이(도). 피드백이 없으면 None."""
        s = self.robot.last
        if not self.start or not fresh(s): return None
        return float(np.abs(np.subtract(s['joints'], self.start['joints'])).max())

    def go_start(self):
        """기준 자세로 관절 이동 (속도 10%). 수집 중이 아닐 때만."""
        if self.running or not self.start: return '기준 자세가 없거나 수집 중입니다'
        self.robot.move_joints(self.start['joints'], speed=SPEED); return self._say('기준 자세로 이동')

    def stop(self, why='운영자 중지', halt=True, fail=False):
        """어느 스레드에서나. 수집을 멈추고 halt=True 면 로봇을 그 자리에 유지(hold)."""
        if not self.running or self._stop.is_set(): return
        self._why, self._fail = why, fail; self._stop.set()
        if halt: self.robot.halt(f'캘리브 중지: {why}')
        with self._cv: self._cv.notify_all()

    def compute(self, force=False):
        """계산 → 흩어짐·회전 관측도가 기준 안이면 저장. force=True([그래도 저장]): 회전축 부족이어도 저장 (흩어짐 기준은 그대로)."""
        if self.running: return '수집 중입니다'
        try: best, rows = solve(self.samples)
        except ValueError as e: return self._say(f'계산 불가: {e}')
        self.best, self.rows, self.saved = best, rows, False
        p = T_to_pose(best['T'])
        q = (f'{best["method"]} · 샘플 {len(self.samples)} · 보드 위치 흩어짐 {best["t_std"]:.2f} mm / {best["r_std"]:.2f}° · '
             f'회전 관측 {best["obs"]:.2f} rad · 축 퍼짐 {best["axis_deg"]:.0f}° · T_ee_cam t={np.round(p[:3], 1).tolist()} '
             f'RX {p[3]:.1f} RY {p[4]:.1f} RZ {p[5]:.1f}')
        if best['t_std'] > MAX_SAVE_MM or best['r_std'] > MAX_SAVE_DEG:
            return self._say(f'저장 안 함: {q} (기준 {MAX_SAVE_MM} mm / {MAX_SAVE_DEG}°). 보드 고정·인쇄 크기 확인 후 다시 수집')
        if best['weak'] and not force:
            return self._say(f'저장 안 함: {best["weak"]} — {q}. 기준 자세를 바꿔 더 모으거나, 회전만 쓰고 위치는 큐브 터치로 보정')
        self.store.data['T_ee_cam'] = best['T'].tolist(); self.store.data['calib_rms_mm'] = round(best['t_std'], 2)
        self.store.data['T_ee_cam_charuco'] = best['T'].tolist()      # 터치 위치 보정이 쓰는 회전 (따로 보관)
        self.store.save(); self.saved = True
        if self.out_path: write_out(self.out_path, best, len(self.samples))
        return self._say(f'저장{" (회전축 부족 무시, 운영자 확인)" if best["weak"] else ""}: {q}' + (f' → {self.out_path}' if self.out_path else ''))

    # -------- 내부
    def _say(self, m):
        self.msg = m; self.log.emit(f'[캘리브] {m}'); self.changed.emit(); return m

    def _on_done(self, cid, ok, msg, res):
        if not self.running: return
        with self._cv:
            self._done[cid] = (ok, msg); self._cv.notify_all()

    def _check(self):
        if self._stop.is_set(): raise Stop(self._why)
        if self.source() is None:
            self.stop('카메라 영상 끊김'); raise Stop(self._why)

    def _call(self, fn, *a, **kw):
        cid = fn(*a, gen=self._rgen, **kw)
        if self._stop.is_set(): self.robot.halt('캘리브 중지')   # 정지가 제출 직전에 끼었어도 (세대가 이미 막지만 한 번 더)
        with self._cv:
            while cid not in self._done:
                self._check(); self._cv.wait(0.05)
            return self._done.pop(cid)

    def _wait(self, sec):
        t0 = time.monotonic()
        while time.monotonic() - t0 < sec:
            self._check(); time.sleep(0.02)

    def _still(self):
        """관절이 STILL_S 동안 STILL_DEG 안에 머무는지 피드백으로 확인 → 그때의 T_base_flange."""
        t0, hist = time.monotonic(), []
        while True:
            self._check(); s = self.robot.last
            if not fresh(s): self.stop('로봇 피드백 없음'); raise Stop(self._why)
            now = time.monotonic(); hist = [h for h in hist if now - h[0] <= self.still_s] + [(now, s['joints'], s['pose'])]
            if now - t0 >= self.still_s and np.ptp([h[1] for h in hist], 0).max() < STILL_DEG:
                return pose_to_T(hist[-1][2])
            if now - t0 > 3.0: self.stop('정지 확인 안 됨 (관절이 계속 움직임)'); raise Stop(self._why)
            time.sleep(0.02)

    def _cube(self, since):
        t0 = time.monotonic()
        while time.monotonic() - t0 < CUBE_WAIT_S:
            self._check(); pc = self.cube_source(since)
            if pc is not None: return pc
            time.sleep(0.05)
        return None

    def capture(self, n=N_FRAMES):
        """새 프레임 n장에서 보드 자세 → (검출된 T_cam_board 목록, 프레임별 정보). 수집 중이면 정지·끊김 확인."""
        Ts, infos, last_t, t0 = [], [], None, time.monotonic()
        while len(infos) < n and time.monotonic() - t0 < 3.0:
            if self.running: self._check()
            f = self.source()
            if f is None: raise Stop('카메라 영상 없음')
            if f['t'] == last_t: time.sleep(0.02); continue
            last_t = f['t']; T, info = board_pose(f['color'], f['intr']); infos.append(info)
            if T is not None: Ts.append(T)
            time.sleep(0.02)
        return Ts, infos

    def _set(self, i, status, info=''):
        self.poses[i].update(status=status, info=info); self.changed.emit()

    def _run(self):
        try:
            for i, p in enumerate(self.poses):
                if p['status'] != 'todo': continue
                self._check(); self.cur = i
                if p['check']: self._set(i, 'skip', p['check']); continue
                why = self.not_ready()               # 오류·티칭 모드면 다음 자세로 가지 않고 멈춤 (자세를 '건너뜀' 으로 버리지 않음)
                if why: self.stop(why); raise Stop(why)
                self._set(i, 'move', '이동 중')
                ok, msg = self._call(self.robot.move_pose, p['pose'][:3], p['pose'][3:], linear=False, speed=SPEED,
                                     tool_down=False)
                if not ok:      # '거부:' = 목표 검사(이 자세가 안 됨) → 건너뜀. '거부(준비 안 됨)' 오류·상태·중단 → 멈춤
                    if msg.startswith('거부:'): self._set(i, 'skip', msg); continue
                    raise Stop(self._why or msg)
                t_arrive = time.monotonic()
                self._set(i, 'move', '정지 대기')
                self._wait(self.settle_s); T_bf = self._still()
                Ts, infos = self.capture()
                if len(Ts) < MIN_FRAMES:
                    why = next((x['why'] for x in reversed(infos) if x['why']), '영상 없음')
                    self._set(i, 'fail', f'보드 {len(Ts)}/{N_FRAMES} 프레임: {why}'); continue
                self.samples.append((T_bf, mean_T(Ts)))
                good = [x for x in infos if x['why'] is None]
                info = f'코너 {min(x["n"] for x in good)} · {np.mean([x["err_px"] for x in good]):.2f} px'
                if self.cube_source is not None:          # 같은 자세에서 큐브도 (도착 뒤 정지 판정된 것만)
                    pc = self._cube(t_arrive); self.poses[i]['cube'] = pc is not None
                    if pc is not None: self.cube_views.append({'T_be': T_bf.tolist(), 'p_cam': [float(x) for x in pc]})
                    info += ' · 큐브 ✓' if pc is not None else ' · 큐브 –'
                self._set(i, 'ok', info)
            self.cur = None; self._check(); self._say('기준 자세로 복귀')
            ok, msg = self._call(self.robot.move_joints, self.start['joints'], speed=SPEED)
            if not ok: raise Stop(self._why or msg)
            self._say(f'수집 끝: 좋은 샘플 {len(self.samples)}개' + ('' if len(self.samples) >= MIN_SAMPLES else f' (계산에는 {MIN_SAMPLES}개 필요)'))
        except Stop as e:
            why = str(e)
            if not self._stop.is_set(): self.stop(why)                    # 명령 실패 → 그 자리 유지
            if self.cur is not None:      # 로봇 쪽 중단(도달 불가 등)은 다음 수집에서 건너뜀, 그 외는 다시 시도
                self._set(self.cur, 'fail' if self._fail else 'todo', why)
            self._say(f'중지: {why} — 팔은 그 자리에 유지')
        except Exception as e:            # 예상 못한 오류도 유지 후 멈춤
            self.stop(f'내부 오류 {e!r}'); self._say(f'중지: 내부 오류 {e!r}')
        finally:
            self.running = False; self.cur = None; self.changed.emit()


# ---------------------------------------------------------------- 캘리브레이션 마법사
WIZ_CORNERS, WIZ_DIST_MM, WIZ_J5_MARGIN = 15, (250.0, 350.0), 5.0
WIZ_MIN_GOOD, WIZ_MIN_CUBE = 10, MIN_TOUCH_VIEWS
WIZ_TOUCH_WARN_MM, WIZ_CHECK_MM = 10.0, 5.0
WIZ_SHIFT_MM = 8.0              # 터치 보정이 ChArUco 위치에서 이보다 많이 옮기면 자동 저장 안 함 (터치 실수 의심, 운영자 확인)
WIZ_SENS_MIN = 0.5              # 보드 확인: 감도 2·sin(θ/2) 이 이 이상(자세 차이 ≥ ~30°)일 때만 일치/불일치, 아니면 '참고'


def _ck(text, ok):
    return dict(text=text, ok=bool(ok))


class Wizard(QObject):
    """캘리브레이션 마법사 (운영자 화면 비전·캘리브 첫 카드).
    1 준비 → 2 시작 자세(티칭) → 3 자동 수집(ChArUco 보드 + 같은 자세의 큐브 view) → 4 터치 1회 → 5 계산(자동:
    회전은 ChArUco, 위치는 터치 1회 + 큐브 view 로 최소제곱, 회전 관측도 검사) → 6 확인(선택).
    진행 데이터(시작 자세·샘플·큐브 view·터치·결과)는 store.data['wizard'] 에 저장해서 앱을 다시 켜도 이어 갑니다."""
    changed = Signal()
    log = Signal(str)
    TITLES = ['준비', '시작 자세', '자동 수집', '터치 1회', '계산', '확인 (선택)']

    def __init__(self, robot, store, source, cube_source, out_path=None, parent=None):
        super().__init__(parent)
        self.robot, self.store, self.cube_source, self.out_path = robot, store, cube_source, out_path
        self.he = HandEye(robot, store, source, out_path=None, parent=self); self.he.cube_source = cube_source
        self.he.changed.connect(self._on_he); self.he.log.connect(self.log)
        self.msg, self._was_running = '', False
        self._restore()

    @property
    def d(self):
        return self.store.data.setdefault('wizard', {})

    def _restore(self):
        d = self.d; st = d.get('start')
        if d.get('check') and 'verdict' not in d['check']: d.update(check=None, bviews=None)    # 예전 판정 방식 기록은 버림
        self.he.start = dict(joints=st['joints'], pose=st['pose'], T_cb=np.array(st['T_cb'])) if st else None
        self.he.samples = [(np.array(a), np.array(b)) for a, b in d.get('samples') or []]
        self.he.cube_views = list(d.get('cube_views') or [])

    def _persist(self):
        self.d.update(samples=[[a.tolist(), b.tolist()] for a, b in self.he.samples], cube_views=list(self.he.cube_views))
        self.store.save()

    def _say(self, m):
        self.msg = m; self.log.emit(f'[마법사] {m}'); self.changed.emit(); return m

    def step(self):
        d = self.d
        if not d.get('prepared'): return 1
        if not d.get('start'): return 2
        if not d.get('collected'): return 3
        if d.get('touch') is None: return 4
        if not (d.get('result') or {}).get('ok'): return 5
        return 6

    # -------- 실시간 확인 (화면 타이머에서, 0.5 s 마다)
    def look(self):
        f = self.he.source(); n, dist = 0, None
        if f is not None:
            T, info = board_pose(f['color'], f['intr']); n = info['n']
            if T is not None: dist = float(np.linalg.norm(T[:3, :3] @ BOARD_CENTER_MM + T[:3, 3]))
        return dict(corners=n, dist=dist, cube=self.cube_source(None), cam=f is not None)

    def checks(self, step, look):
        s, n = self.robot.last, look['corners']
        if step == 1:
            return [_ck(f'로봇 연결 · CAN 모드 ({self.robot.state})', fresh(s) and self.robot.state == 'READY'),
                    _ck(f'보드 검출: 코너 {n}개 (≥ {WIZ_CORNERS})', n >= WIZ_CORNERS),
                    _ck('큐브 검출: 정지 · 트레이 영역 안', look['cube'] is not None)]
        if step == 2:
            lo, hi = LIMITS[4]; j5 = s['joints'][4] if fresh(s) else None
            margin = min(hi - j5, j5 - lo) if j5 is not None else -1
            d = look['dist']
            return [_ck(f'보드까지 {d:.0f} mm ({WIZ_DIST_MM[0]:.0f}~{WIZ_DIST_MM[1]:.0f})' if d else '보드까지 거리: 보드 안 보임',
                        d is not None and WIZ_DIST_MM[0] <= d <= WIZ_DIST_MM[1]),
                    _ck(f'보드 코너 {n}개 (≥ {WIZ_CORNERS})', n >= WIZ_CORNERS),
                    _ck('큐브 보임', look['cube'] is not None),
                    _ck(f'J5 {j5:.0f}° · 한계까지 {margin:.0f}° (≥ {WIZ_J5_MARGIN:.0f})' if j5 is not None else 'J5: 피드백 없음',
                        margin >= WIZ_J5_MARGIN)]
        return []

    # -------- 단계 동작
    def prepare(self, look):
        bad = [c['text'] for c in self.checks(1, look) if not c['ok']]
        if bad: return self._say('준비 안 됨: ' + ', '.join(bad))
        self.d['prepared'] = True; self.store.save()
        return self._say('준비 완료 · 다음: 티칭 모드로 팔을 옮겨 보드와 큐브가 화면에 다 보이게')

    def save_start(self, look):
        if self.he.running: return '수집 중입니다'
        bad = [c['text'] for c in self.checks(2, look) if not c['ok']]
        if bad: return self._say('시작 자세 저장 안 함: ' + ', '.join(bad))
        self.he.start, self.he.poses, self.he.samples, self.he.cube_views = None, [], [], []
        m = self.he.set_base()
        if not self.he.start: return self._say(f'시작 자세 저장 실패: {m}')
        st = self.he.start
        self.d.update(start=dict(joints=list(st['joints']), pose=list(st['pose']), T_cb=st['T_cb'].tolist()), samples=[],
                      cube_views=[], collected=False, report=None, charuco=None, touch=None, result=None, check=None,
                      bviews=None, check2=None, view2=None)
        self.store.save()
        return self._say('시작 자세 저장 · 티칭 모드를 끄고 [CAN 모드 전환] 하면 [자동 수집 시작] 이 켜집니다')

    def collect(self):
        """자동 수집 시작 (멈췄던 수집이면 남은 자세부터). 팔이 움직이므로 화면에서 확인 창을 거친 뒤 호출."""
        if self.he.running: return '수집 중입니다'
        if not any(p['status'] == 'todo' and not p['check'] for p in self.he.poses):
            self.he.generate()
        err = self.he.run_async()
        if err: return self._say(err)
        self._was_running = True; self.d['report'] = None; self.changed.emit(); return None

    def _on_he(self):
        if self._was_running and not self.he.running:
            self._was_running = False; self._persist(); self._evaluate()
        self.changed.emit()

    def _evaluate(self):
        left = [p for p in self.he.poses if p['status'] == 'todo' and not p['check']]
        if left:
            self.d.update(collected=False, report=dict(done=False, ok=False, text=f'멈춤: {self.he.msg}', tips=[
                f'남은 자세 {len(left)}개 — 원인을 해결하고 [기준 자세로] → [자동 수집 시작] 으로 이어서']))
            self.store.save(); return self._say(f'자동 수집 멈춤 · 남은 자세 {len(left)}개 · {self.he.msg}')
        n, nc = len(self.he.samples), len(self.he.cube_views)
        obs, axis_deg, _ = observability([a[:3, :3] for a, _ in self.he.samples])
        reach = sum(not p['check'] for p in self.he.poses); fail = sum(p['status'] == 'fail' for p in self.he.poses)
        tips = []
        if reach < WIZ_MIN_GOOD:
            tips.append(f'도달 가능한 자세 {reach}개: 시작 자세에서 손목(J5)을 덜 꺾고 팔을 보드 쪽으로 조금 내리세요 → [시작 자세 다시]')
        if fail >= 3: tips.append(f'보드를 못 본 자세 {fail}개: 보드가 화면 가운데 오게 시작 자세를 잡고 반사를 줄이세요')
        if obs < OBS_MIN_RAD or axis_deg < AXIS_SPREAD_MIN_DEG:
            tips.append('회전축 부족: 시작 자세를 보드 쪽으로 더 기울이세요 (카메라가 보드를 비스듬히 내려다보게) → [시작 자세 다시]')
        if nc < WIZ_MIN_CUBE: tips.append(f'큐브가 보인 자세 {nc}개: 큐브를 보드 바로 옆, 화면 안쪽에 두세요')
        ok = n >= WIZ_MIN_GOOD and nc >= WIZ_MIN_CUBE and obs >= OBS_MIN_RAD and axis_deg >= AXIS_SPREAD_MIN_DEG
        if n < WIZ_MIN_GOOD and not tips: tips.append(f'좋은 샘플 {n}개 (≥ {WIZ_MIN_GOOD}): 보드·큐브를 테이프로 고정하고 [다시 수집]')
        text = f'좋은 샘플 {n}개 · 큐브 view {nc}개 · 회전 관측 {obs:.2f} rad · 축 퍼짐 {axis_deg:.0f}°'
        charuco = None
        if ok:
            try:
                best, _ = solve(self.he.samples)
            except ValueError as e:
                ok = False; tips.append(f'계산 실패: {e} → [다시 수집]')
            else:
                charuco = best['T'].tolist(); text += f' · 보드 흩어짐 {best["t_std"]:.1f} mm / {best["r_std"]:.2f}°'
                if best['t_std'] > MAX_SAVE_MM or best['r_std'] > MAX_SAVE_DEG:
                    ok = False; charuco = None; tips.append('보드 위치가 흔들림: 보드를 테이프로 고정하고 [다시 수집]')
        self.d.update(collected=ok, charuco=charuco, report=dict(done=True, ok=ok, text=text, tips=tips))
        if charuco: self.store.data['T_ee_cam_charuco'] = charuco      # 회전 출처 (터치 보정은 이 회전을 씀)
        self.store.save()
        return self._say(('자동 수집 합격 · ' if ok else '자동 수집 다시 필요 · ') + text + ('' if ok else ' — ' + ' / '.join(tips)))

    def _clear_collection(self):
        self.he.poses, self.he.samples, self.he.cube_views = [], [], []
        self.d.update(samples=[], cube_views=[], collected=False, report=None, charuco=None, touch=None, result=None,
                      check=None, bviews=None, check2=None, view2=None)

    def redo_collect(self):
        """[다시 수집]: 같은 시작 자세에서 샘플만 지우고 다시 (시작 자세는 유지)."""
        if self.he.running: return '수집 중입니다'
        self._clear_collection(); self.store.save()
        return self._say('샘플을 지웠습니다 · 시작 자세 그대로 [자동 수집 시작] (시작 자세가 아니면 [기준 자세로])')

    def restart_start(self):
        """[시작 자세 다시]: 시작 자세부터 다시 잡기 (안내가 시작 자세를 바꾸라고 할 때)."""
        if self.he.running: return '수집 중입니다'
        self._clear_collection(); self.he.start = None; self.d['start'] = None; self.store.save()
        return self._say('시작 자세부터 다시: 티칭 모드로 팔을 옮기세요')

    def charuco_T(self):
        T = self.d.get('charuco')
        return np.array(T, float) if T else None

    def expected_top(self):
        """ChArUco 결과로 본 큐브 윗면(로봇 mm, 큐브 view 평균). 터치 위치 안내용."""
        T = self.charuco_T()
        if T is None or not self.he.cube_views: return None
        return np.mean([cube_in_base(v['T_be'], T, v['p_cam']) for v in self.he.cube_views], 0)

    def tip(self, pose):
        return (pose_to_T(pose) @ np.r_[0, 0, self.store.data.get('fingertip_mm', FINGERTIP_MM), 1])[:3]

    def touch(self, pose):
        if self.step() != 4: return self._say('지금은 터치 단계가 아닙니다')
        p = self.tip(pose); e = self.expected_top()
        self.d.update(touch=p.tolist(), result=None); self.store.save()
        self._say(f'터치 저장: 손가락 끝 {np.round(p, 1).tolist()} mm' +
                  (f' (ChArUco 예상과 {np.linalg.norm(p - e):.1f} mm)' if e is not None else ''))
        return self.compute()

    def compute(self, force=False):
        """회전 = 수집 때 구한 ChArUco(d['charuco']), 위치 = 터치 1회 + 큐브 view 최소제곱. 합격이면 자동 저장.
        터치 보정이 ChArUco 위치를 8 mm 넘게 옮기면 터치 실수일 수 있어 저장하지 않고 두 값을 보여 줌 → force=True([보정 저장])."""
        d = self.d; Tc = self.charuco_T()
        if Tc is None or d.get('touch') is None: return self._say('계산할 수 없습니다: 수집 결과나 터치가 없습니다')
        t, err, rms, n_or = touch_translation([{'views': self.he.cube_views, 'touch': d['touch']}], Tc[:3, :3])
        shift = float(np.linalg.norm(t - Tc[:3, 3])); why, todo, redo = [], [], 4
        if len(err) < MIN_TOUCH_VIEWS or n_or < 2:
            why.append(f'큐브 view {len(err)}개 · 다른 자세 {n_or}개'); todo.append('큐브를 보드 옆 화면 안쪽에 두고 [다시 수집]'); redo = 2
        if rms > MAX_TOUCH_RMS_MM:
            why.append(f'큐브 위치가 view 마다 다름 (RMS {rms:.1f} mm > {MAX_TOUCH_RMS_MM:.0f})')
            todo.append('큐브·보드가 움직였는지 확인하고 [다시 수집]'); redo = 2
        base = dict(err_mm=rms, shift_mm=shift, t_charuco=Tc[:3, 3].tolist(), t_touch=t.tolist(), n_views=len(err), n_orient=n_or)
        if why:
            d['result'] = dict(base, ok=False, why=why, todo=todo, redo=redo); self.store.save()
            return self._say('불합격 · ' + ' / '.join(why) + ' · 할 일: ' + ' / '.join(todo))
        T = Tc.copy(); T[:3, 3] = t
        if shift > WIZ_SHIFT_MM and not force:
            d['result'] = dict(base, ok=False, pending=True, T=T.tolist(), redo=4,
                               why=[f'터치 보정이 ChArUco 위치를 {shift:.1f} mm 옮김 (> {WIZ_SHIFT_MM:.0f} mm)'],
                               todo=['손가락 끝이 큐브 윗면 정가운데였는지 확인 → 맞으면 [보정 저장], 아니면 [다시 하기] 로 터치부터'])
            self.store.save()
            return self._say(f'확인 필요 · 터치 보정 {shift:.1f} mm (> {WIZ_SHIFT_MM:.0f}) · ChArUco t={np.round(Tc[:3, 3], 1).tolist()} '
                             f'/ 터치 t={np.round(t, 1).tolist()} · 저장 안 함')
        d['result'] = dict(base, ok=True, T=T.tolist(), forced=bool(force and shift > WIZ_SHIFT_MM))
        d.update(check=None, bviews=None)     # 보드 확인은 저장된 T 로 계산한 값이라 새 T 면 다시
        self.store.data['T_ee_cam'] = T.tolist(); self.store.data['calib_rms_mm'] = round(rms, 2); self.store.save()
        if self.out_path:
            write_out(self.out_path, dict(T=T, t_std=rms, r_std=None, method='마법사: ChArUco 회전 + 터치 위치'),
                      len(self.he.samples), source='wizard')
        p = T_to_pose(T)
        return self._say(f'합격{" (운영자 확인)" if d["result"]["forced"] else ""} · 예상 오차 {rms:.1f} mm (큐브 view {len(err)}개 흩어짐) · '
                         f'터치로 위치 {shift:.1f} mm 보정 · 저장 T_ee_cam t={np.round(t, 1).tolist()} RX {p[3]:.1f} RY {p[4]:.1f} RZ {p[5]:.1f}'
                         + (f' → {self.out_path}' if self.out_path else ''))

    def redo(self):
        r = self.d.get('result') or {}
        if r.get('redo') == 2: return self.redo_collect()
        self.d.update(touch=None, result=None, check=None, bviews=None, check2=None, view2=None); self.store.save()
        return self._say('터치부터 다시')

    def board_ref(self, T):
        """수집 샘플마다 T_base_flange·T·T_cam_board 의 보드 원점(로봇 mm) 평균, 플랜지 회전 평균(투영 안 한 산술 평균)."""
        P = [(a @ T @ b)[:3, 3] for a, b in self.he.samples]
        return np.mean(P, 0), np.mean([a[:3, :3] for a, _ in self.he.samples], 0)

    def verify(self, pose):
        """[보드 확인]: 지금 자세에서 보드를 새로 검출해서 verify_board."""
        try: Ts, _ = self.he.capture(3)
        except Stop as e: return self._say(f'[보드 확인] {e}')
        return self.verify_board(pose, mean_T(Ts) if Ts else None)

    def verify_board(self, pose, T_cb):
        """[보드 확인] (참고용, ⑥ 합격을 막지 않음): 지금 자세에서 본 보드 원점(로봇 좌표) − 수집 샘플 평균.
        T_ee_cam 위치 오차 δ 는 차이 ≈ (R_지금 − R_평균)·δ 로만 보여서 δ ≈ 차이 / s (s = 감도, 2·sin(자세 차이/2)),
        불확실성 ± σ_d / s (σ = 수집 때 보드 원점 흩어짐, σ_d = σ·√(1 + 1/N)). s < 0.5 면 잡음이 커서 '참고' 만,
        s ≥ 0.5 이면 차이 > 3σ_d → 불일치, 아니면 일치."""
        if T_cb is None: return self._say('[보드 확인] 보드가 안 보입니다')
        if len(self.he.samples) < 2: return self._say('[보드 확인] 수집 샘플이 없습니다')
        T = np.array(self.store.data['T_ee_cam'], float); T_bf = pose_to_T(pose)
        P = np.array([(a @ T @ b)[:3, 3] for a, b in self.he.samples]); ref = P.mean(0); N = len(P)
        sigma = float(np.sqrt(np.mean(np.sum((P - ref) ** 2, 1)))); sd = sigma * np.sqrt(1 + 1 / N)
        R_mean = np.mean([a[:3, :3] for a, _ in self.he.samples], 0)
        diff = (T_bf @ T @ np.asarray(T_cb))[:3, 3] - ref; dist = float(np.linalg.norm(diff))
        sens = float(np.linalg.svd(T_bf[:3, :3] - R_mean, compute_uv=False)[0]); ang = float(rot_angle(proj(R_mean), T_bf[:3, :3]))
        delta, band = dist / max(sens, 1e-6), sd / max(sens, 1e-6)
        verdict = '참고' if sens < WIZ_SENS_MIN else '불일치' if dist > 3 * sd else '일치'
        v = dict(diff=diff.tolist(), dist=dist, ang=ang, sens=sens, delta=delta, band=band, verdict=verdict)
        views = [x for x in self.d.get('bviews') or [] if isinstance(x, dict)] + [v]
        self.d.update(bviews=views, check=dict(v, n=len(views), sigma=sigma, ok=None if verdict == '참고' else verdict == '일치'))
        self.store.save()
        return self._say(f'[보드 확인] {verdict} (참고용) · 보드 원점 차이 {np.round(diff, 1).tolist()} ({dist:.1f} mm, 잡음 σ {sd:.1f} mm) · '
                         f'자세 차이 {ang:.0f}° (감도 {sens:.2f}) → 위치 오차 δ ≈ {delta:.0f} ± {band:.0f} mm'
                         + ('' if sens >= WIZ_SENS_MIN else ' · 30° 이상 다른 자세에서만 일치/불일치 판정'))

    def see_cube2(self, pose, cube):
        """선택 확인 ①: 큐브를 다른 자리에 두고 [큐브 보기]. cube = dict(p_cam, side_mm, n, n_need) 또는 거부 사유(str).
        정지 n_need/n_need 이고 ROI 안 큐브 1개일 때만(화면에서 확인). 카메라 점·자세를 저장하고 예상 손가락 끝(윗면) 좌표를 보여 줌."""
        if not isinstance(cube, dict): return self._say(f'[큐브 보기] 거부: {cube or "큐브 정지 판정 없음"}')
        if cube['n'] < cube['n_need']: return self._say(f'[큐브 보기] 거부: 정지 {cube["n"]}/{cube["n_need"]} — 큐브와 팔을 그대로 두고 잠시 뒤')
        pb = cube_in_base(pose_to_T(pose), np.array(self.store.data['T_ee_cam'], float), cube['p_cam'])
        tz = self.store.data.get('table_z_mm', 0.0); odd = not tz - 10 <= pb[2] <= tz + 150
        self.d.update(view2=dict(pb=pb.tolist(), p_cam=np.asarray(cube['p_cam'], float).tolist(), pose=list(pose),
                                 side_mm=cube.get('side_mm'), odd=odd), check2=None)
        self.store.save()
        return self._say(f'[큐브 보기] 큐브 {cube.get("side_mm", 0):.0f} mm · 정지 {cube["n"]}/{cube["n_need"]} · 예상 손가락 끝(윗면) '
                         f'X {pb[0]:.0f} Y {pb[1]:.0f} Z {pb[2]:.0f} mm'
                         + (f' — 이상: Z 가 작업대({tz:.0f} mm) 근처가 아님 → 캘리브·검출 확인' if odd else
                            ' · 이제 손가락 끝을 윗면 가운데에 대고 [두 번째 터치]'))

    def touch2(self, pose):
        """⑥ 확인의 합격 기준: 두 번째 자리 터치 → 카메라로 본 위치와 차이 ≤ 5 mm (첫 터치와 독립)."""
        v = self.d.get('view2')
        if not v: return self._say('[두 번째 터치] 먼저 [큐브 보기]')
        diff = np.asarray(v['pb']) - self.tip(pose); dist = float(np.linalg.norm(diff)); ok = dist <= WIZ_CHECK_MM
        self.d['check2'] = dict(ok=ok, dist=dist, diff=diff.tolist()); self.store.save()
        return self._say(f'[두 번째 터치] {"합격" if ok else "불합격"} · 카메라 − 터치 {np.round(diff, 1).tolist()} ({dist:.1f} mm, 기준 {WIZ_CHECK_MM:.0f} mm)')

    def reset(self):
        if self.he.running: return '수집 중입니다'
        self.store.data['wizard'] = {}; self.he.start, self.he.poses, self.he.samples, self.he.cube_views = None, [], [], []
        self.store.save(); return self._say('처음부터 다시 시작합니다')
