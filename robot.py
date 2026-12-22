"""PiPER 로봇 워커 (QThread). 50 Hz 상태 방출, 명령 큐, slow_test.py 의 안전 로직.

안전 규칙 (~/output/2026-12-16/03_PiPER_저속시험/slow_test.py 에서 옮김 + 검토 반영)
  - MotionCtrl_2(0x01, move_mode, speed, 0x00) + JointCtrl/EndPoseCtrl 을 100 Hz 로 반복 전송
  - 매 주기: 오류 코드≠0, 상태≠NORMAL, 모드≠CAN_CTRL, 피드백 끊김(>0.5 s), 관절이 [시작, 목표]±3° 밖,
    시간 초과, 화면 하트비트 끊김(>0.5 s) → 중단 → hold()(최신 측정 관절 재전송) → SAFE_STOP
    피드백이 끊긴 경우는 옛 관절을 보내지 않음(제어기는 마지막 목표를 유지할 수 있음)
  - 워커 루프가 0.3 s 넘게 멈추면 감시 스레드가 hold 후 SAFE_STOP
  - 관절 한계 = 펌웨어 한계 (LIMIT_MARGIN_DEG = 0), 속도 1~40 %, 직교 목표는 작업공간 박스·작업대 위·공구 아래·손목 뒤집힘 없음만 허용
  - 비상정지(빨간 버튼) = 즉시 HOLD 래치: 큐·동작 취소, 측정 관절을 100 Hz 로 계속 보냄, 정지 확인
    강제 감속 정지 = MotionCtrl_1(0x01) (팔이 천천히 내려감), 전원 리셋 = MotionCtrl_1(0x02) (팔이 떨어짐). 둘 다 별도 동작
판단 로직은 순수 함수(check_*, status_fault, joint_step, pose_step)로 분리해 pytest 가 하드웨어 없이 검사합니다.
"""
import collections, fcntl, itertools, math, os, queue, threading, time
import numpy as np, cv2
from PySide6.QtCore import QThread, Signal

from calib import rot_xyz, pose_to_T

FW_LIMITS = [(-150, 150), (0, 180), (-170, 0), (-100, 100), (-70, 70), (-120, 120)]   # piper_sdk JointCtrl 표, 도
LIMIT_MARGIN_DEG = 0.0     # 2026-12-21 사용자 결정: 펌웨어 한계까지 (전에는 2°)
LIMITS = [(lo + LIMIT_MARGIN_DEG, hi - LIMIT_MARGIN_DEG) for lo, hi in FW_LIMITS]     # 소프트 한계
TOL_DEG = 0.3          # 관절 도달 판정
DEV_DEG = 3.0          # 시작~목표 구간 밖 허용
SPEED_DEFAULT, SPEED_MAX = 20, 40
STALE_S = 0.5          # 피드백 끊김
WORKER_STALL_S = 0.3   # 워커 루프 멈춤
GUI_STALL_S = 0.5      # 화면 하트비트 끊김
POSE_TOL_MM, POSE_TOL_DEG = 2.0, 1.0
LINE_DEV_MM = 15.0     # MOVE_L 직선 경로 이탈 허용
BOX_MARGIN_MM = 30.0   # MOVE_P 중 작업공간 박스 바깥 허용 여유
GRIPPER_MAX_MM = 70.0
LINEAR_RESEND_S = 0.3  # MOVE_L 은 SDK 데모처럼 처음 0.3 s 만 반복 전송(재계획 방지), 이후 감시만
TOOL_DOWN_TOL_DEG = 20.0   # 직교 목표는 공구 아래(RX≈±180, RY≈0)만
WRIST_MAX_DEG = 90.0       # 현재 대비 yaw·전체 회전 상한 (J4/J6 뒤집힘 방지용 단순 규칙)
TIP_CLEAR_MM = 5.0         # 손가락 끝 ≥ 작업대 + 5 mm
FLOOR_SLACK_MM = 3.0       # 이동 중: 바닥선 아래 이만큼까지는 내려가는 중일 때만 중단 (파지 직후 4.9 mm 측정으로 들어 올리기가 막히지 않게)
MAX_JOINT_CHANGE_DEG = 60.0   # 직교 이동 중 어느 관절이든 시작 대비 이만큼 넘게 돌면 중단 (cfg max_joint_change_deg)
LOCK_DIR = os.path.expanduser('~/.cache/jincheon_piper_studio')
SETTLE_DEG, SETTLE_WIN_S, SETTLE_TIMEOUT_S = 0.3, 0.3, 2.0   # 비상정지 후 정지 확인
CAN_CTRL, NORMAL = 0x01, 0x00
JOG_AHEAD_DEG = 3.0    # 연속 조그: 목표는 측정값보다 이만큼만 앞 (화면·워커가 멈춰도 이 이상 안 감)
JOG_REFRESH_S = 0.2    # 연속 조그: 화면 갱신(jog_refresh)이 이만큼 끊기면 유지
JOG_SPEED_MAX = 10     # 연속 조그 속도 상한 % (속도 설정이 더 낮으면 그 값)
JOG_TRAVEL_MAX_DEG, JOG_TIME_MAX_S = 30.0, 10.0   # 연속 조그 한 번 누름 상한 (다시 누르면 이어서)
NOT_READY = '거부(준비 안 됨)'   # 로봇 상태 때문에 거부 (목표가 틀려서 거부한 '거부:' 와 구분: 자동 수집은 이걸 받으면 멈춤)

MODE_NAMES = {0: '대기', 1: 'CAN', 2: '티칭', 3: '이더넷', 4: 'WiFi', 5: '리모컨', 6: '연동 티칭', 7: '오프라인 궤적'}
ARM_STATUS_NAMES = {0: '정상', 1: '비상정지', 2: '해 없음', 3: '특이점', 4: '목표 한계 초과', 5: '관절 통신 이상',
                    6: '브레이크 미해제', 7: '충돌', 8: '티칭 과속', 9: '관절 상태 이상', 10: '기타 이상',
                    11: '티칭 기록', 12: '티칭 실행', 13: '티칭 일시정지', 14: '주제어기 과열', 15: '저항 과열'}
STALE_NOTE = '피드백 없음 — 유지 명령 안 보냄. 제어기가 마지막 목표로 계속 갈 수 있음 → 물리 비상정지 대기'


# ---------------------------------------------------------------- 순수 판단 함수
def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def _out(v, lo, hi):
    return max(lo - v, v - hi, 0.0)


def check_joint_target(q, current=None):
    """소프트 한계 안만 허용. 단, 현재 값이 이미 밖이면 그보다 더 밖으로 나가지 않는 목표는 허용(안쪽으로 돌아오는 조그)."""
    if len(q) != 6: return '관절 값 6개가 필요합니다'
    for i, (v, (lo, hi)) in enumerate(zip(q, LIMITS)):
        if not np.isfinite(v): return f'J{i+1} 목표가 숫자가 아님'
        if lo <= v <= hi: continue
        if current is not None and _out(v, lo, hi) <= _out(current[i], lo, hi) + 1e-6: continue
        return f'J{i+1} 목표 {v:.1f}° 가 한계 [{lo:.0f}, {hi:.0f}]° 밖'
    return None


def check_speed(speed):
    if not (isinstance(speed, (int, float)) and 1 <= speed <= SPEED_MAX):
        return f'속도 {speed}% 는 허용 범위 1~{SPEED_MAX}% 밖'
    return None


def tip_z(xyz, rpy, fingertip_mm):
    return float(xyz[2] + (rot_xyz(*rpy) @ [0, 0, fingertip_mm])[2])


def check_pose_target(xyz, rpy, cfg):
    ws = cfg['workspace']
    for k, v in zip('xyz', xyz):
        lo, hi = ws[k]
        if not lo <= v <= hi:
            return f'{k.upper()} 목표 {v:.0f} mm 가 작업공간 [{lo}, {hi}] 밖'
    if not all(-180 <= a <= 180 for a in rpy):
        return f'자세 각도 {rpy} 가 ±180° 밖'
    tz, floor = tip_z(xyz, rpy, cfg.get('fingertip_mm', 135.8)), cfg.get('table_z_mm', 0.0) + TIP_CLEAR_MM
    if tz < floor:
        return f'손가락 끝 Z {tz:.0f} mm 가 작업대+{TIP_CLEAR_MM:.0f} mm ({floor:.0f}) 아래'
    return None


def flange_yaw(R):
    return math.degrees(math.atan2(R[1, 0], R[0, 0]))


def rot_angle(Ra, Rb):
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1))))


def check_wrist(cur_pose, rpy, tool_down=True):
    """손목 뒤집힘 방지(단순 규칙): 목표는 공구 아래(RX≈±180, RY≈0), 목표 yaw 가 현재 플랜지 yaw ±90° 안,
    현재→목표 전체 회전 ≤ 90°. J4/J6 가 90° 넘게 돌 동작을 미리 거부합니다(IK 없이 근사).
    tool_down=False 는 핸드-아이 캘리브 자세(기울어진 공구)용: 공구 아래 조건만 빼고 회전 상한은 그대로."""
    if tool_down and (abs(wrap180(rpy[0] - 180)) > TOOL_DOWN_TOL_DEG or abs(rpy[1]) > TOOL_DOWN_TOL_DEG):
        return f'공구가 아래를 향하지 않는 목표 RX {rpy[0]:.0f}° RY {rpy[1]:.0f}° (RX≈±180, RY≈0 만 허용)'
    Rc, Rt = rot_xyz(*cur_pose[3:6]), rot_xyz(*rpy)
    dy = wrap180(flange_yaw(Rt) - flange_yaw(Rc))
    if abs(dy) > WRIST_MAX_DEG: return f'yaw 변화 {dy:.0f}° > {WRIST_MAX_DEG:.0f}° (손목 뒤집힘 위험)'
    da = rot_angle(Rc, Rt)
    if da > WRIST_MAX_DEG: return f'자세 변화 {da:.0f}° > {WRIST_MAX_DEG:.0f}° (손목 뒤집힘 위험)'
    return None


# ---------------------------------------------------------------- PiPER 기구학 (IK 사전 검사·mock 용)
# piper_sdk 0.6.1 kinematics/piper_fk.py (dh_is_offset=1). 수정 DH: T_i = Rx(α)·Tx(a)·Rz(θ+θ0)·Tz(d), 결과는 link6 플랜지
DH_A = [0, 0, 285.03, -21.98, 0, 0]
DH_ALPHA = [0, -math.pi / 2, 0, math.pi / 2, -math.pi / 2, math.pi / 2]
DH_THETA0 = [0, -math.pi * 172.22 / 180, -102.78 / 180 * math.pi, 0, 0, 0]
DH_D = [123, 0, 0, 250.75, 0, 91]


def _fk_frames(q_rad):
    T, out = np.eye(4), []
    for al, a, th0, d, q in zip(DH_ALPHA, DH_A, DH_THETA0, DH_D, q_rad):
        ca, sa, ct, st = math.cos(al), math.sin(al), math.cos(q + th0), math.sin(q + th0)
        T = T @ np.array([[ct, -st, 0, a], [st * ca, ct * ca, -sa, -sa * d], [st * sa, ct * sa, ca, ca * d], [0, 0, 0, 1]])
        out.append(T)
    return out


def piper_fk(q_deg):
    """관절(도) → 플랜지 4x4 (mm)."""
    return _fk_frames(np.radians(q_deg))[-1]


def pose_from_T(T):
    """4x4 → 끝점 [x, y, z mm, rx, ry, rz 도] (R = Rz·Ry·Rx 의 역)."""
    R = T[:3, :3]
    rx, ry, rz = np.degrees([math.atan2(R[2, 1], R[2, 2]), math.asin(-min(1.0, max(-1.0, R[2, 0]))), math.atan2(R[1, 0], R[0, 0])])
    return [float(v) for v in T[:3, 3]] + [float(rx), float(ry), float(rz)]


def piper_ik(T_t, q_seed, iters=100):
    """감쇠 최소제곱 IK, 시작값(보통 현재 관절)에서 가장 가까운 해 → (관절 도, 수렴 여부).
    자세 오차는 회전 벡터(log map)로 잼: 반대칭 부분만 보면 180° 뒤집힌 해도 '수렴'으로 보이기 때문."""
    q = np.radians(np.asarray(q_seed, float)); L = 200.0          # 회전 1 rad ≈ 200 mm 가중
    for _ in range(iters):
        fr = _fk_frames(q); Te = fr[-1]
        dp = T_t[:3, 3] - Te[:3, 3]; w = cv2.Rodrigues(T_t[:3, :3] @ Te[:3, :3].T)[0].ravel()
        if np.linalg.norm(dp) < 0.01 and np.linalg.norm(w) < 1e-5: return np.degrees(q), True
        J = np.zeros((6, 6))
        for i, F in enumerate(fr):
            z = F[:3, 2]; J[:3, i] = np.cross(z, Te[:3, 3] - F[:3, 3]); J[3:, i] = z * L
        e = np.r_[dp, w * L]
        dq = J.T @ np.linalg.solve(J @ J.T + 0.25 * np.eye(6), e)
        q = q + dq * min(1.0, 0.3 / max(np.abs(dq).max(), 1e-12))  # 한 번에 최대 0.3 rad
    fr = _fk_frames(q)[-1]
    ok = np.linalg.norm(T_t[:3, 3] - fr[:3, 3]) < 0.1 and rot_angle(T_t[:3, :3], fr[:3, :3]) < 0.05
    return np.degrees(q), bool(ok)


def ik_check(pose, q_seed, q_ref=None, max_change=MAX_JOINT_CHANGE_DEG, margin=0.0):
    """직교 목표의 IK 사전 검사 (q_seed 에서 가장 가까운 해) → (거부 사유 | None, 관절 해). 회전량은 q_ref(기본 q_seed) 대비.
    margin: 소프트 한계보다 이만큼 안쪽까지만 허용 (이동 중 감시는 소프트 한계에서 중단하므로 여유).
    펌웨어가 다른 해를 고를 수도 있어서 이동 중에도 관절을 감시합니다(pose_step)."""
    q, ok = piper_ik(pose_to_T(pose), q_seed)
    if not ok: return 'IK 거부: 해 없음 (도달 불가)', q
    for i, (v, (lo, hi)) in enumerate(zip(q, LIMITS)):
        if not lo + margin <= v <= hi - margin:
            return f'IK 거부: J{i+1} {v:.1f}° 필요 (한계 [{lo + margin:.0f}, {hi - margin:.0f}]°)', q
    d = np.abs(q - np.asarray(q_seed if q_ref is None else q_ref, float))
    if d.max() > max_change: return f'IK 거부: J{int(d.argmax())+1} {d.max():.0f}° 회전 필요 (> {max_change:.0f}°)', q
    return None, q


def jog_space(q, q_now, cfg):
    """조그 목표 관절 q 의 손가락 끝 바닥(작업대+5 mm)·작업공간 박스(+이동 중 여유) 검사 (FK).
    지금(q_now)보다 나빠지지 않으면 허용: 바닥 아래여도 올라가는 목표, 박스 밖이어도 안쪽으로 오는 목표. → 사유 | None"""
    ft, floor, ws = cfg.get('fingertip_mm', 135.8), cfg.get('table_z_mm', 0.0) + TIP_CLEAR_MM, cfg['workspace']

    def measure(qq):
        T = piper_fk(qq); p = T[:3, 3]
        out = sum(max(ws[k][0] - BOX_MARGIN_MM - v, 0.0, v - ws[k][1] - BOX_MARGIN_MM) for k, v in zip('xyz', p))
        return float((T @ [0, 0, ft, 1])[2]), out, p
    tz, out, p = measure(q); tz0, out0, _ = measure(q_now)
    if tz < floor and tz < tz0 - 0.1:
        return f'바닥 한계: 손가락 끝 Z {tz:.0f} mm < 작업대+{TIP_CLEAR_MM:.0f} mm ({floor:.0f})'
    if out > 0.1 and out > out0 + 0.1:
        return f'작업공간 한계: 플랜지 {np.round(p).astype(int).tolist()} mm 가 작업공간(+{BOX_MARGIN_MM:.0f} mm) 밖'
    return None


def interp_pose(a, b, f):
    """끝점 a→b 의 f 지점 (위치 직선, 자세 slerp)."""
    Ra, Rb = rot_xyz(*a[3:6]), rot_xyz(*b[3:6]); rv = cv2.Rodrigues(Ra.T @ Rb)[0]
    T = np.eye(4); T[:3, :3] = Ra @ cv2.Rodrigues(rv * f)[0]; T[:3, 3] = np.add(a[:3], np.subtract(b[:3], a[:3]) * f)
    return pose_from_T(T)


def check_path_ik(start_pose, target, q_now, linear, max_change=MAX_JOINT_CHANGE_DEG):
    """MOVE_P 는 목표만, MOVE_L 은 직선 위 4점까지 IK 를 이어 풀어 관절 한계·회전량 검사. 통과면 None."""
    q = q_now
    for f in ((0.25, 0.5, 0.75, 1.0) if linear else (1.0,)):
        why, q = ik_check(interp_pose(start_pose, target, f), q, q_now, max_change)
        if why: return why if f == 1.0 else f'{why} (직선 경로 {f:.0%} 지점)'
    return None


def joint_watch(q, q_start, max_change):
    """직교 이동 중 관절 감시: 소프트 한계 밖으로 더 나가거나 시작 대비 max_change 넘게 돌면 사유."""
    for i, (v, v0, (lo, hi)) in enumerate(zip(q, q_start, LIMITS)):
        if _out(v, lo, hi) > _out(v0, lo, hi) + 0.5:
            return f'J{i+1} {v:.1f}° 가 한계 [{lo:.0f}, {hi:.0f}]° 밖'
        if abs(v - v0) > max_change:
            return f'J{i+1} 이 시작 대비 {abs(v - v0):.0f}° 회전 (> {max_change:.0f}°, 손목 뒤집힘 의심)'
    return None


def can_lock(can='can0', lock_dir=LOCK_DIR):
    """can0 단독 사용 파일 잠금 (app.py·grasp_test.py 공통). 이미 쓰는 프로그램이 있으면 RuntimeError. 반환한 fd 를 닫으면 풀림."""
    os.makedirs(lock_dir, exist_ok=True)
    fd = os.open(os.path.join(lock_dir, f'{can}.lock'), os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd); raise RuntimeError(f'다른 프로그램이 {can} 을 쓰는 중 (앱 또는 grasp_test 를 먼저 끄세요)')
    os.ftruncate(fd, 0); os.write(fd, str(os.getpid()).encode()); return fd


def status_fault(s):
    """slow_test.check_ok + 연결 끊김. 문제 없으면 None."""
    if not s.get('connected'): return '로봇 연결 없음'
    if s.get('stale'): return f'피드백 끊김 ({s.get("age_s", 0):.1f}s > {STALE_S}s)'
    if s['err_code'] != 0: return f'오류 코드 {s["err_code"]}'
    if s['arm_status'] != NORMAL: return f'로봇 상태 이상: {ARM_STATUS_NAMES.get(s["arm_status"], s["arm_status"])}'
    if s['ctrl_mode'] != CAN_CTRL: return f'제어 모드 {MODE_NAMES.get(s["ctrl_mode"], s["ctrl_mode"])} (CAN 아님)'
    return None


def fresh(s):
    return bool(s.get('connected')) and not s.get('stale') and time.monotonic() - s.get('t', 0) < STALE_S


def joint_step(s, start, target, elapsed, timeout):
    """관절 이동 한 주기 판단 → ('abort', 사유) | ('done', None) | ('go', None). 순서는 slow_test.move 와 같음."""
    f = status_fault(s)
    if f: return 'abort', f
    q = s['joints']
    for i in range(6):
        lo, hi = sorted((start[i], target[i]))
        if not lo - DEV_DEG <= q[i] <= hi + DEV_DEG:
            return 'abort', f'J{i+1} 이상 이동 {q[i]:.1f}° (허용 {lo - DEV_DEG:.1f}~{hi + DEV_DEG:.1f}°)'
    if max(abs(a - b) for a, b in zip(q, target)) < TOL_DEG: return 'done', None
    if elapsed > timeout: return 'abort', f'시간 초과 {timeout:.0f}s, 오차 {[round(a - b, 1) for a, b in zip(q, target)]}'
    return 'go', None


def pose_error(a, b):
    """(위치 오차 mm, 자세 오차 도). 오일러 ±180° 감김에 영향받지 않게 회전행렬로 비교."""
    return float(np.linalg.norm(np.subtract(a[:3], b[:3]))), rot_angle(rot_xyz(*a[3:6]), rot_xyz(*b[3:6]))


def seg_dist(p, a, b):
    p, a, b = (np.asarray(v, float) for v in (p, a, b)); ab = b - a; L = ab @ ab
    t = 0.0 if L < 1e-9 else float(np.clip((p - a) @ ab / L, 0, 1))
    return float(np.linalg.norm(p - (a + t * ab)))


def pose_step(s, start, target, linear, elapsed, timeout, cfg, q_start=None):
    """직교 이동 한 주기 판단. 상태 → 관절(한계·시작 대비 변화) → 손가락 끝 높이 → 경로(직선/박스) → 도달/시간."""
    f = status_fault(s)
    if f: return 'abort', f
    if q_start is not None:
        f = joint_watch(s['joints'], q_start, cfg.get('max_joint_change_deg', MAX_JOINT_CHANGE_DEG))
        if f: return 'abort', f
    ft = cfg.get('fingertip_mm', 135.8); floor = cfg.get('table_z_mm', 0.0) + TIP_CLEAR_MM
    tz = tip_z(s['pose'][:3], s['pose'][3:6], ft)
    if tz < floor and (tz < floor - FLOOR_SLACK_MM or tip_z(target[:3], target[3:6], ft) < tz
                       or tz < tip_z(start[:3], start[3:6], ft) - 1.0):      # 깊이 들어갔거나, 목표가 더 아래거나, 시작보다 내려감
        return 'abort', f'손가락 끝 Z {tz:.1f} mm 가 작업대+{TIP_CLEAR_MM:.0f} mm ({floor:.0f}) 아래'
    ws = cfg['workspace']; p = s['pose'][:3]
    if linear:
        d = seg_dist(p, start[:3], target[:3])
        if d > LINE_DEV_MM: return 'abort', f'직선 경로 이탈 {d:.0f} mm'
    else:
        for k, v in zip('xyz', p):
            lo, hi = ws[k]
            if not lo - BOX_MARGIN_MM <= v <= hi + BOX_MARGIN_MM:
                return 'abort', f'작업공간 이탈 {k.upper()}={v:.0f} mm'
    dp, da = pose_error(s['pose'], target)
    if dp < POSE_TOL_MM and da < POSE_TOL_DEG: return 'done', None
    if elapsed > timeout: return 'abort', f'시간 초과 {timeout:.0f}s, 오차 {dp:.1f} mm / {da:.1f}°'
    return 'go', None


# ---------------------------------------------------------------- 장치 백엔드
class PiperArm:
    """piper_sdk 래퍼. 단위 변환(0.001° / 0.001 mm)은 여기서만."""

    def __init__(self, can='can0'):
        self._lock_fd = can_lock(can)          # 두 프로그램이 동시에 can0 에 명령하지 않게 (포트 열기 전)
        try:
            from piper_sdk import C_PiperInterface_V2
            self.p = C_PiperInterface_V2(can); self.p.ConnectPort(); time.sleep(0.5)
        except Exception:
            os.close(self._lock_fd); raise

    def read(self):
        st = self.p.GetArmStatus(); s = st.arm_status
        jm = self.p.GetArmJointMsgs(); j = jm.joint_state
        e = self.p.GetArmEndPoseMsgs().end_pose; g = self.p.GetArmGripperMsgs().gripper_state
        return dict(ctrl_mode=int(s.ctrl_mode), arm_status=int(s.arm_status), err_code=int(s.err_code),
                    joints=[getattr(j, f'joint_{i}') / 1000 for i in range(1, 7)],
                    pose=[getattr(e, k) / 1000 for k in ('X_axis', 'Y_axis', 'Z_axis', 'RX_axis', 'RY_axis', 'RZ_axis')],
                    gripper_mm=g.grippers_angle / 1000, enabled=all(self.p.GetArmEnableStatus()),
                    ts=(st.time_stamp, jm.time_stamp))

    def motion_joint(self, q, speed):
        self.p.MotionCtrl_2(0x01, 0x01, int(speed), 0x00); self.p.JointCtrl(*[int(round(v * 1000)) for v in q])

    def motion_pose(self, pose, speed, linear):
        self.p.MotionCtrl_2(0x01, 0x02 if linear else 0x00, int(speed), 0x00)
        self.p.EndPoseCtrl(*[int(round(v * 1000)) for v in pose])

    def gripper(self, width_mm, effort):
        self.p.GripperCtrl(int(round(width_mm * 1000)), int(effort), 0x01, 0)

    def enable(self):
        self.p.EnableArm(7)

    def soft_stop(self):        # SDK piper_ctrl_stop: 팔이 천천히 내려감
        self.p.MotionCtrl_1(0x01, 0, 0)

    def power_reset(self):      # = SDK ResetPiper: 관절 힘이 풀려 팔이 떨어짐
        self.p.MotionCtrl_1(0x02, 0, 0)

    def close(self):
        try: self.p.DisconnectPort()
        finally: os.close(self._lock_fd)


# mock 자세 (실제 PiPER 기구학 기준). OBSERVE: 플랜지 약 [120, 0, 240] mm, 공구가 앞으로 40° 기운 채 트레이를 내려다봄
# → mock 큐브(카메라 [10, 5, 230] mm)는 로봇 [286, -55, 27] mm. 접근 자세(큐브 위 80 mm, 공구 아래)는 J5 ≈ 65°
MOCK_POSES = {'OBSERVE': [0.0, 40.75, -24.61, 0.0, 38.87, 0.0],
              'HOPPER_APPROACH': [-60.0, 40.75, -24.61, 0.0, 38.87, 0.0],
              'HOPPER_DROP': [-60.0, 50.0, -30.0, 0.0, 40.0, 0.0]}


class MockArm:
    """하드웨어 없는 팔 (PiPER DH 기구학). 관절 이동은 관절 보간, 직교 이동은 끝점 보간 + 매 주기 IK.
    IK 가 안 풀리면 펌웨어처럼 '해 없음'(arm_status 2)으로 멈춤. sent 에 모든 명령 기록(테스트용)."""

    def __init__(self, time_scale=1.0, q=None):
        self.time_scale = time_scale; self.q = list(MOCK_POSES['OBSERVE'] if q is None else q)
        self.pose = pose_from_T(piper_fk(self.q)); self.grip = 0.0
        self.ctrl_mode, self.arm_status, self.err_code = 0, NORMAL, 0
        self.enabled, self.enable_ok = False, True       # enable_ok=False: EnableArm 이 듣지 않음
        self.jt = self.pt = self.gt = None; self.speed = SPEED_DEFAULT
        self.grip_block = 40.0      # 닫힐 때 이 폭에서 멈춤(큐브). None = 빈 손
        self.freeze = False          # True 면 피드백 갱신 중단(통신 끊김 흉내)
        self.ts = 0; self._t = time.monotonic(); self.sent = []; self._last = None

    def _step(self):
        now = time.monotonic(); dt = (now - self._t) * self.time_scale; self._t = now
        if self.arm_status == NORMAL and self.ctrl_mode == CAN_CTRL and self.enabled:
            if self.jt is not None:
                v = 150.0 * self.speed / 100 * dt
                self.q = [c + max(-v, min(v, t - c)) for c, t in zip(self.q, self.jt)]
                self.pose = pose_from_T(piper_fk(self.q))
            elif self.pt is not None:
                v, w = 400.0 * self.speed / 100 * dt, math.radians(150.0 * self.speed / 100 * dt)
                d = np.subtract(self.pt[:3], self.pose[:3]); n = float(np.linalg.norm(d))
                Rc = rot_xyz(*self.pose[3:]); rv = cv2.Rodrigues(Rc.T @ rot_xyz(*self.pt[3:]))[0]; a = float(np.linalg.norm(rv))
                T = np.eye(4); T[:3, 3] = self.pt[:3] if n <= v else np.add(self.pose[:3], d / n * v)
                T[:3, :3] = Rc @ cv2.Rodrigues(rv * (1.0 if a <= w else w / a))[0]
                q, ok = piper_ik(T, self.q, iters=30)
                if ok: self.q, self.pose = [float(x) for x in q], pose_from_T(T)
                else: self.arm_status, self.pt = 2, None          # 해 없음
        if self.gt is not None:
            g = 100.0 * dt; tgt = self.gt
            if self.grip_block is not None and tgt < self.grip_block <= self.grip: tgt = self.grip_block
            self.grip += max(-g, min(g, tgt - self.grip))
        if not self.freeze: self.ts += 1

    def read(self):
        self._step()
        if self.freeze and self._last:
            return dict(self._last)      # 통신 끊김: 같은 값·같은 타임스탬프
        self._last = dict(ctrl_mode=self.ctrl_mode, arm_status=self.arm_status, err_code=self.err_code,
                          joints=list(self.q), pose=list(self.pose), gripper_mm=self.grip, enabled=self.enabled,
                          ts=(self.ts,))
        return dict(self._last)

    def motion_joint(self, q, speed):
        self.sent.append(('joint', tuple(q), speed))
        if self.arm_status == NORMAL: self.ctrl_mode = CAN_CTRL
        self.jt, self.pt, self.speed = list(q), None, speed

    def motion_pose(self, pose, speed, linear):
        self.sent.append(('pose', tuple(pose), linear)); self.pt, self.jt, self.speed = list(pose), None, speed

    def gripper(self, width_mm, effort):
        self.sent.append(('gripper', width_mm)); self.gt = width_mm

    def enable(self):
        self.sent.append(('enable',)); self.enabled = self.enabled or self.enable_ok

    def soft_stop(self):
        self.sent.append(('soft_stop',)); self.arm_status = 1; self.jt = self.pt = None

    def power_reset(self):
        self.sent.append(('power_reset',)); self.arm_status = NORMAL; self.ctrl_mode = 0; self.enabled = False
        self.jt = self.pt = None

    def close(self):
        pass


# ---------------------------------------------------------------- 워커
class RobotWorker(QThread):
    snapshot = Signal(dict)                     # 50 Hz 상태
    cmd_done = Signal(int, bool, str, object)   # (명령 id, 성공, 메시지, 결과)
    aborted = Signal(str)                       # 동작 중단 → SAFE_STOP
    estopped = Signal()
    log = Signal(str)

    def __init__(self, cfg, arm_factory=None, gripper_s=1.5, parent=None):
        super().__init__(parent)
        self.cfg = cfg                          # store.data (speed, workspace, table_z_mm, move_timeout_s, grip_effort)
        self._factory = arm_factory or PiperArm
        self.gripper_s = gripper_s
        self.arm = None; self._closed = False
        self._q = queue.Queue()
        self._lock = threading.RLock()          # 장치 I/O
        self._slock = threading.RLock()         # 상태 전이
        self._estop = threading.Event()
        self._gen = 0; self._ids = itertools.count(1); self._running = True
        self._hold_q = self._hold_g = None; self._hold_stream = False; self._estop_t = 0.0
        self._jog_id = 0; self._jog_live = None; self._jog_t = 0.0      # 연속 조그 (누르는 동안만)
        self._settle = collections.deque(); self.settled = False; self._settle_warned = False
        self._beat = time.monotonic(); self._gui_beat = None
        self.state, self.msg = 'SAFE_STOP', '시작: CAN 모드 전환 필요'
        self._last_ts = None; self._fresh = []; self._emit_t = 0.0
        self.last = self._disconnected('연결 전')

    # -------- 공개 API (어느 스레드에서나)
    def submit(self, kind, gen=None, **kw):
        """gen: 호출자가 잡아 둔 세대. 그 사이 halt·비상정지가 있었으면 실행하지 않고 취소 (정지와 제출 사이 경쟁 방지)."""
        cid = next(self._ids); self._q.put((cid, kind, kw, self._gen if gen is None else gen)); return cid

    @property
    def gen(self): return self._gen

    def set_can_mode(self): return self.submit('can_mode')
    def jog(self, joint, delta, speed=None): return self.submit('jog', joint=joint, delta=delta, speed=speed)

    def jog_start(self, joint, direction, speed=None):
        """연속 조그(누르는 동안): 소프트 한계 쪽으로. 화면이 jog_refresh() 를 20~50 Hz 로 불러야 계속 감.
        jog_stop() 이나 갱신이 JOG_REFRESH_S 끊기면 측정 관절로 유지."""
        self._jog_id += 1; self._jog_live = self._jog_id; self._jog_t = time.monotonic()
        return self.submit('jog_cont', joint=joint, direction=direction, speed=speed, jid=self._jog_id)

    def jog_refresh(self): self._jog_t = time.monotonic()
    def jog_stop(self): self._jog_live = None
    def move_joints(self, target, speed=None, gen=None): return self.submit('move_joints', gen, target=list(target), speed=speed)
    def move_pose(self, xyz, rpy, linear=False, speed=None, tool_down=True, gen=None):
        return self.submit('move_pose', gen, xyz=list(xyz), rpy=list(rpy), linear=linear, speed=speed, tool_down=tool_down)
    def gripper(self, width_mm, gen=None): return self.submit('gripper', gen, width_mm=width_mm)

    def heartbeat(self):
        """화면 QTimer 가 주기적으로 부름. 한 번이라도 부르면 동작 중 0.5 s 끊김을 감시."""
        self._gui_beat = time.monotonic()

    def estop(self):
        """비상정지 = 즉시 HOLD 래치. 큐·동작 취소, 최신 측정 관절을 해제 전까지 100 Hz 로 보냄. 0x01/0x02 는 안 보냄."""
        with self._slock:
            if self.state == 'ESTOP':
                return
            self._estop.set(); self._gen += 1
            s = self.last
            self._hold_q = list(s['joints']) if fresh(s) else None
            self._hold_g = float(s['gripper_mm']) if fresh(s) else None    # 그리퍼도 지금 폭에서 멈춤 (닫던 중이면 더 안 닫고, 열지 않음)
            self._hold_stream = True; self._settle.clear(); self.settled = False; self._settle_warned = False
            self._estop_t = time.monotonic(); self.state = 'ESTOP'
            self.msg = '비상정지: 현재 위치 유지(HOLD) 중' if self._hold_q else f'비상정지: {STALE_NOTE}'
            q, g = self._hold_q, self._hold_g
        if q is not None and self.arm is not None:
            try: self._send_hold(q, timeout=0.05, g=g)   # 첫 프레임은 누른 스레드에서 바로(워커가 잠금을 쥐고 멈췄어도 화면은 안 멈춤)
            except Exception as e: self.log.emit(f'비상정지 유지 전송 실패: {e}')
        self._drain('비상정지'); self.log.emit(f'[로봇] {self.msg}'); self.estopped.emit()

    def estop_reset(self):
        """정지 유지 해제: 유지 전송만 멈춤(제어기는 마지막 유지 목표를 그대로 가짐). 다시 움직이려면 CAN 모드 전환."""
        with self._slock:
            if self.state != 'ESTOP': return False
            self._hold_stream = False; self._hold_q = self._hold_g = None; self._estop.clear()
            self.state, self.msg = 'SAFE_STOP', '정지 유지 해제됨 — CAN 모드 전환 필요'
        self.log.emit(f'[로봇] {self.msg}'); return True

    def soft_stop(self):
        """강제 감속 정지 MotionCtrl_1(0x01): 팔이 천천히 내려감. 이후 전원 리셋 → CAN 모드 전환 필요."""
        with self._slock:
            self._estop.set(); self._gen += 1; self._hold_stream = False
            self.state, self.msg = 'ESTOP', '강제 감속 정지(0x01) — 팔이 천천히 내려감. 전원 리셋 후 CAN 모드 전환'
        self._arm_call('soft_stop'); self._drain('강제 감속 정지'); self.log.emit(f'[로봇] {self.msg}'); self.estopped.emit()

    def power_reset(self):
        """전원 리셋 MotionCtrl_1(0x02) = SDK ResetPiper: 관절 힘이 풀려 팔이 떨어짐. 동작 중에는 거부."""
        with self._slock:
            if self.state == 'MOVING': return False
            self._gen += 1; self._hold_stream = False; self._hold_q = self._hold_g = None; self._estop.clear()
            self.state, self.msg = 'SAFE_STOP', '전원 리셋(0x02) 보냄 — 관절 힘 풀림. CAN 모드 전환으로 다시 활성화'
        self._arm_call('power_reset'); self._drain('전원 리셋'); self.log.emit(f'[로봇] {self.msg}'); return True

    def halt(self, why='정지'):
        """현재 동작·대기 명령 취소 → hold (비상정지 아님)."""
        with self._slock: self._gen += 1
        self._drain(why)

    def emergency_hold(self, why):
        """창 닫힘·예외·종료에서 호출(어느 스레드든). 동작 취소 + 최신 측정 관절·그리퍼 폭으로 유지 프레임 + SAFE_STOP."""
        if self.arm is None or self._closed: return
        with self._slock:
            if self.state == 'ESTOP': return          # 이미 유지 중
            self._gen += 1; self.state, self.msg = 'SAFE_STOP', f'비상 유지: {why}'
        self._drain(why)
        s = self.last
        if fresh(s):
            for _ in range(10):
                try: self._send_hold(s['joints'], timeout=0.05, g=s['gripper_mm'])
                except Exception: break
                time.sleep(0.01)
        try: self.aborted.emit(self.msg)
        except Exception: pass

    def stop(self):
        self.halt('종료'); self._running = False; self.wait(3000)

    # -------- 내부: 상태
    def _drain(self, why):
        while True:
            try: cid, *_ = self._q.get_nowait()
            except queue.Empty: return
            self.cmd_done.emit(cid, False, f'취소됨({why})', None)

    def _safe_state(self, msg):
        with self._slock:
            if self.state != 'ESTOP': self.state, self.msg = 'SAFE_STOP', msg
        self.log.emit(f'[로봇] SAFE_STOP: {msg}')

    def _enter_moving(self, gen):
        """READY → MOVING 만. 비상정지·취소가 끼어들면 False (ESTOP 을 MOVING 으로 덮지 않음)."""
        with self._slock:
            if self._estop.is_set() or gen != self._gen or self.state != 'READY': return False
            self.state = 'MOVING'; return True

    def _leave_moving(self):
        with self._slock:
            if self.state == 'MOVING': self.state = 'READY'

    def _disconnected(self, why):
        return dict(connected=False, stale=True, age_s=0.0, ctrl_mode=-1, arm_status=-1, err_code=0, enabled=False,
                    joints=[0.0] * 6, pose=[0.0] * 6, gripper_mm=0.0, state=self.state, msg=why, t=time.monotonic(),
                    settled=self.settled)

    def _poll(self):
        self._beat = time.monotonic()
        try:
            with self._lock:
                raw = self.arm.read()
        except Exception as e:
            s = self._disconnected(f'읽기 실패: {e}')
        else:
            now = time.monotonic(); ts = raw.pop('ts')
            if self._last_ts is None: self._fresh = [0.0] * len(ts)
            for i, t in enumerate(ts):
                if t and (self._last_ts is None or t != self._last_ts[i]): self._fresh[i] = now
            self._last_ts = ts; age = now - min(self._fresh)
            s = dict(raw, connected=True, stale=age > STALE_S, age_s=age, state=self.state, msg=self.msg, t=now,
                     settled=self.settled)
        self.last = s
        if time.monotonic() - self._emit_t >= 0.02:
            self._emit_t = time.monotonic(); self.snapshot.emit(dict(s))
        return s

    # -------- 내부: 전송
    def _hold_speed(self):
        return int(min(max(self.cfg.get('speed', SPEED_DEFAULT), 1), SPEED_MAX))

    def _send_hold(self, q, timeout=-1, g=None):
        """관절 유지 프레임. g: 그리퍼도 이 폭(측정값)으로 유지 — 비상정지·비상 유지·안전정지에서 닫기를 멈춤(열지 않음)."""
        got = self._lock.acquire(timeout=timeout)   # 워커가 잠금을 쥔 채 멈췄으면 잠금 없이라도 보냄
        try:
            self.arm.motion_joint(q, self._hold_speed())
            if g is not None: self.arm.gripper(float(g), self.cfg.get('grip_effort', 1000))
        finally:
            if got: self._lock.release()

    def _arm_call(self, name):
        try:
            with self._lock:
                if self.arm: getattr(self.arm, name)()
        except Exception as e:
            self.log.emit(f'{name} 전송 실패: {e}')

    def _send(self, gen, fn):
        with self._lock:
            if self._estop.is_set() or gen != self._gen: return False
            fn(self.arm); return True

    def _hold(self, grip=False):
        """slow_test.hold: 최신 측정 관절을 20회(0.2 s) 재전송. 피드백이 끊겼거나 비상정지 중이면 보내지 않음.
        grip: 그리퍼도 측정 폭으로 유지 (안전정지 _abort). 취소·조그 멈춤은 관절만 — 쥔 큐브의 조이는 목표를 안 바꿈."""
        s = self._poll()
        if not fresh(s) or self._estop.is_set(): return False
        q, g = list(s['joints']), (s['gripper_mm'] if grip else None)
        for _ in range(20):
            if self._estop.is_set(): return True
            self._send_hold(q, g=g); time.sleep(0.01)
        return True

    def _abort(self, why):
        try: held = self._hold(grip=True)
        except Exception as e:
            held = False; self.log.emit(f'hold 실패: {e}')
        if not held and not self._estop.is_set(): why = f'{why} ({STALE_NOTE})'
        self._safe_state(why); self.aborted.emit(why)
        return False, why, None

    def _guard(self, gen):
        """매 동작 주기: 비상정지 / 취소 / 화면 하트비트."""
        if self._estop.is_set(): return (False, '비상정지', None)
        if gen != self._gen:
            self._hold(); self._leave_moving(); return (False, '정지됨(취소)', None)
        if self._gui_beat is not None and time.monotonic() - self._gui_beat > GUI_STALL_S:
            return self._abort(f'화면 응답 없음 (하트비트 >{GUI_STALL_S}s)')
        return None

    # -------- 내부: 루프
    def run(self):
        threading.Thread(target=self._watchdog, daemon=True).start()
        while self._running:
            if self.arm is None:
                try:
                    self.arm = self._factory(); self.log.emit('[로봇] 연결됨')
                except Exception as e:
                    self.last = self._disconnected(f'연결 실패: {e}'); self.snapshot.emit(dict(self.last))
                    for _ in range(20):
                        if not self._running: break
                        self._beat = time.monotonic(); time.sleep(0.1)
                    continue
            s = self._poll()
            if self.state == 'ESTOP': self._estop_tick(s)
            try: cmd = self._q.get(timeout=0.01)
            except queue.Empty: continue
            self._exec(*cmd)
        self._closed = True
        if self.arm:
            try: self.arm.close()
            except Exception: pass

    def _estop_tick(self, s):
        """비상정지 래치 중: 유지 목표를 계속 보내고 관절이 멈췄는지 확인. 피드백 끊김이면 보내지 않음."""
        if not self._hold_stream or not fresh(s): return
        with self._slock:
            if not self._hold_stream or self.state != 'ESTOP': return
            if self._hold_q is None:
                self._hold_q, self._hold_g = list(s['joints']), float(s['gripper_mm']); self.msg = '비상정지: 현재 위치 유지(HOLD) 중'
            q, g = self._hold_q, self._hold_g
        self._send_hold(q, g=g)
        now = time.monotonic(); self._settle.append((now, list(s['joints'])))
        while self._settle and now - self._settle[0][0] > SETTLE_WIN_S: self._settle.popleft()
        if self.settled: return
        span = np.ptp(np.array([j for _, j in self._settle]), axis=0).max() if len(self._settle) > 1 else 99
        if now - self._estop_t >= SETTLE_WIN_S and span < SETTLE_DEG:
            self.settled = True; self.msg = '비상정지: 유지 중 — 정지 확인됨'; self.log.emit(f'[로봇] {self.msg}')
        elif now - self._estop_t > SETTLE_TIMEOUT_S and not self._settle_warned:
            self._settle_warned = True
            self.msg = '비상정지: 관절이 아직 움직임 — 강제 감속 정지 또는 물리 비상정지'; self.log.emit(f'[로봇] {self.msg}')

    def _watchdog(self):
        """워커 루프가 WORKER_STALL_S 넘게 멈추면(동작 중) SDK 최신 측정값으로 유지 후 SAFE_STOP."""
        tripped = False
        while self._running:
            time.sleep(0.05)
            late = time.monotonic() - self._beat > WORKER_STALL_S
            if late and self.state == 'MOVING' and not tripped:
                tripped = True; self._stall_hold()
            elif not late:
                tripped = False

    def _stall_hold(self):
        with self._slock:
            if self.state != 'MOVING': return
            self._gen += 1; self.state, self.msg = 'SAFE_STOP', f'로봇 워커 멈춤 (>{WORKER_STALL_S}s) — 유지'
        try:
            raw = self.arm.read()       # SDK 값은 자체 수신 스레드가 갱신
            ts = raw.pop('ts')[-1]                   # 관절 메시지 타임스탬프 (SDK 수신 스레드가 워커와 따로 갱신)
            ok = bool(ts) and (self._last_ts is None or ts != self._last_ts[-1])   # 새 관절 프레임일 때만 그 값으로 유지
        except Exception:
            ok = False
        if ok:
            for _ in range(10):
                try: self._send_hold(raw['joints'], timeout=0.02, g=raw.get('gripper_mm'))
                except Exception: break
                time.sleep(0.01)
        self.log.emit(f'[로봇] {self.msg}'); self.aborted.emit(self.msg)

    def _exec(self, cid, kind, kw, gen):
        if gen != self._gen:
            self.cmd_done.emit(cid, False, '취소됨', None); return
        try:
            ok, msg, res = getattr(self, '_do_' + kind)(gen, **kw)
        except Exception as e:      # 내부 오류도 정지로 끝냄
            ok, msg, res = self._abort(f'내부 오류: {e!r}')
        self.cmd_done.emit(cid, ok, msg, res)

    def _speed(self, speed):
        return speed if speed is not None else self.cfg.get('speed', SPEED_DEFAULT)

    def _not_ready(self):
        if self.state == 'ESTOP' or self._estop.is_set(): return '비상정지 유지 중 (해제 필요)'
        if self.state == 'SAFE_STOP': return f'안전정지 상태 — CAN 모드 전환 필요 ({self.msg})'
        if self.state == 'MOVING': return '다른 동작 중'
        return status_fault(self._poll())

    # -------- 명령
    def _do_can_mode(self, gen):
        if self.state == 'ESTOP' or self._estop.is_set(): return False, '거부: 비상정지 유지 중 — 먼저 [정지 해제]', None
        if self.state == 'MOVING': return False, '거부: 동작 중', None
        s = self._poll()
        if not fresh(s): return False, '거부: 로봇 피드백 없음', None
        with self._lock:
            if self._estop.is_set(): return False, '거부: 비상정지', None
            self.arm.enable()
        speed = self._hold_speed(); t0 = time.monotonic(); ok_since = None
        while time.monotonic() - t0 < 3.0:
            if self._estop.is_set(): return False, '비상정지', None
            if gen != self._gen: return False, '취소됨', None
            s = self._poll()
            if not fresh(s):
                self._safe_state(f'CAN 모드 전환 중 {STALE_NOTE}'); return False, 'CAN 모드 전환 실패: 피드백 끊김', None
            # 현재 측정 자세를 목표로 보내 모드 전환 순간 예전 목표로 튀지 않게 함
            self._send(gen, lambda a, q=s['joints']: a.motion_joint(q, speed))
            if status_fault(s) is None and s.get('enabled'):
                ok_since = ok_since or time.monotonic()
                if time.monotonic() - ok_since > 0.2:
                    with self._slock:
                        if self.state in ('SAFE_STOP', 'READY') and not self._estop.is_set() and gen == self._gen:
                            self.state, self.msg = 'READY', 'CAN 모드'
                    self.log.emit('[로봇] READY: CAN 모드'); return True, 'CAN 모드 전환 완료', None
            else:
                ok_since = None
            time.sleep(0.01)
        s = self._poll()
        why = status_fault(s) or ('모터 활성 확인 안 됨 (EnableArm 피드백)' if not s.get('enabled') else '시간 초과')
        self._safe_state(f'CAN 모드 전환 실패: {why}')
        return False, f'CAN 모드 전환 실패: {why}', None

    def _jog_limit(self, joint, direction, q):
        """조그 방향의 소프트 한계 → (한계 값, 이미 한계면 사유)."""
        lim = LIMITS[joint][1 if direction > 0 else 0]
        if direction * (lim - q) < TOL_DEG:
            why = f'J{joint+1} 한계 도달 ({q:.1f}°, 한계 {lim:.0f}°)'; self.log.emit(f'[로봇] {why}'); return lim, why
        return lim, None

    def _do_jog(self, gen, joint, delta, speed=None):
        """단계 조그. 목표가 소프트 한계를 넘으면 한계까지만 (이미 한계면 그 방향 거부, 안쪽으로는 허용)."""
        if not 0 <= joint < 6 or not delta: return False, f'거부: 관절 {joint} / {delta}°', None
        q = list(self._poll()['joints']); cur = q[joint]; lo, hi = LIMITS[joint]
        clamp = None
        if lo <= cur <= hi:                  # 한계 밖에서 안쪽으로 오는 조그는 check_joint_target 규칙 그대로
            lim, why = self._jog_limit(joint, np.sign(delta), cur)
            if why: return False, f'거부: {why}', None
            if np.sign(delta) * (cur + delta - lim) > 0: clamp = lim
        q_now = list(q); q[joint] = clamp if clamp is not None else cur + delta
        why = jog_space(q, q_now, self.cfg)
        if why: self.log.emit(f'[로봇] J{joint+1} 조그 {why}'); return False, f'거부: {why}', None
        ok, msg, res = self._do_move_joints(gen, q, speed, timeout=8.0)
        if ok and clamp is not None:
            msg = f'J{joint+1} 한계 도달 {clamp:.0f}° (요청 {delta:+.0f}° 중 {clamp - cur:+.1f}°)'; self.log.emit(f'[로봇] {msg}')
        return ok, msg, res

    def _do_jog_cont(self, gen, joint, direction, speed=None, jid=None):
        """연속 조그: 매 주기 목표 = 측정 ± min(3°, 한계까지, 한 번 누름 30° 남은 만큼). 목표의 손가락 끝이 바닥 아래·박스 밖으로
        나빠지면 앞섬을 줄이고(3 → 0.2°), 그래도 안 되면 유지. 뗌·갱신 끊김·한계·바닥·30°/10 s → 측정 관절로 유지.
        관절 감시(joint_step)·비상정지·세대·화면 하트비트는 다른 이동과 같음."""
        if not 0 <= joint < 6 or direction not in (-1, 1): return False, f'거부: 조그 J{joint+1} 방향 {direction}', None
        if self._jog_live != jid: return True, '조그 멈춤(시작 전에 뗌)', None
        speed = min(self._speed(speed), self.cfg.get('jog_speed_max', JOG_SPEED_MAX))
        nr = self._not_ready()
        if nr: return False, f'{NOT_READY}: {nr}', None
        err = check_speed(speed)
        if err: return False, f'거부: {err}', None
        start = list(self.last['joints']); lim, why = self._jog_limit(joint, direction, start[joint])
        if why: return False, f'거부: {why}', None

        def step(q_meas, room):
            """앞선 목표 (줄여 가며 바닥·박스 검사) → (목표, 사유)."""
            a, why = min(JOG_AHEAD_DEG, room), None
            for _ in range(5):
                target = list(start); target[joint] = q_meas[joint] + direction * a
                why = jog_space(target, q_meas, self.cfg)
                if not why: return target, None
                a /= 2
            return None, why
        _, why = step(start, JOG_AHEAD_DEG)
        if why: self.log.emit(f'[로봇] J{joint+1} 조그 {why}'); return False, f'거부: {why}', None
        if not self._enter_moving(gen): return False, f'{NOT_READY}: {self.state}', None

        def hold(msg):
            self._hold(); self._leave_moving(); self.log.emit(f'[로봇] {msg}'); return True, msg, list(self.last['joints'])
        t0 = time.monotonic()
        while True:
            r = self._guard(gen)
            if r: return r
            s = self._poll(); q = s['joints'][joint]
            left = direction * (lim - q); travel = JOG_TRAVEL_MAX_DEG - abs(q - start[joint])
            target, why = step(s['joints'], max(min(left, travel), 0.0))
            act, why2 = joint_step(s, start, target or s['joints'], 0.0, float('inf'))
            if act == 'abort': return self._abort(why2)
            if left < TOL_DEG: return hold(f'J{joint+1} 한계 도달 {lim:.0f}° — 유지')
            if self._jog_live != jid: return hold(f'J{joint+1} 조그 멈춤 {q:.1f}°')
            if time.monotonic() - self._jog_t > JOG_REFRESH_S:
                return hold(f'조그 갱신 끊김 (>{JOG_REFRESH_S}s) — J{joint+1} {q:.1f}° 유지')
            if travel < TOL_DEG or time.monotonic() - t0 > JOG_TIME_MAX_S:
                return hold(f'J{joint+1} 한 번 누름 상한 ({JOG_TRAVEL_MAX_DEG:.0f}° / {JOG_TIME_MAX_S:.0f} s) — 유지, 다시 누르면 이어서')
            if why: return hold(f'J{joint+1} {why} — 유지')
            self._send(gen, lambda a: a.motion_joint(target, speed))
            time.sleep(0.01)

    def _do_move_joints(self, gen, target, speed=None, timeout=None):
        speed = self._speed(speed)
        nr = self._not_ready()
        if nr: return False, f'{NOT_READY}: {nr}', None
        err = check_joint_target(target, self.last['joints']) or check_speed(speed)
        if err: return False, f'거부: {err}', None
        timeout = timeout or self.cfg.get('move_timeout_s', 25)
        start = list(self.last['joints']); t0 = time.monotonic()
        if not self._enter_moving(gen): return False, f'{NOT_READY}: {self.state}', None
        while True:
            r = self._guard(gen)
            if r: return r
            s = self._poll()
            act, why = joint_step(s, start, target, time.monotonic() - t0, timeout)
            if act == 'abort': return self._abort(why)
            if act == 'done':
                self._leave_moving(); return True, '도달', list(s['joints'])
            self._send(gen, lambda a: a.motion_joint(target, speed))
            time.sleep(0.01)

    def _do_move_pose(self, gen, xyz, rpy, linear=False, speed=None, timeout=None, tool_down=True):
        speed = self._speed(speed)
        target = list(xyz) + list(rpy); mx = self.cfg.get('max_joint_change_deg', MAX_JOINT_CHANGE_DEG)
        nr = self._not_ready()
        if nr: return False, f'{NOT_READY}: {nr}', None
        err = (check_pose_target(xyz, rpy, self.cfg) or check_wrist(self.last['pose'], rpy, tool_down)
               or check_speed(speed) or check_path_ik(self.last['pose'], target, self.last['joints'], linear, mx))
        if err: return False, f'거부: {err}', None
        timeout = timeout or self.cfg.get('move_timeout_s', 25)
        start, q_start = list(self.last['pose']), list(self.last['joints']); t0 = time.monotonic()
        if not self._enter_moving(gen): return False, f'{NOT_READY}: {self.state}', None
        while True:
            r = self._guard(gen)
            if r: return r
            s = self._poll(); el = time.monotonic() - t0
            act, why = pose_step(s, start, target, linear, el, timeout, self.cfg, q_start)
            if act == 'abort': return self._abort(why)
            if act == 'done':
                self._leave_moving(); return True, '도달', list(s['pose'])
            if not linear or el < LINEAR_RESEND_S:
                self._send(gen, lambda a: a.motion_pose(target, speed, linear))
            time.sleep(0.01)

    def _do_gripper(self, gen, width_mm):
        if not 0 <= width_mm <= GRIPPER_MAX_MM: return False, f'거부: 그리퍼 폭 {width_mm} mm (0~{GRIPPER_MAX_MM:.0f})', None
        err = self._not_ready()
        if err: return False, f'거부: {err}', None
        if not self._enter_moving(gen): return False, f'{NOT_READY}: {self.state}', None
        effort = self.cfg.get('grip_effort', 1000); t0 = time.monotonic()
        while time.monotonic() - t0 < self.gripper_s:
            r = self._guard(gen)
            if r: return r
            s = self._poll(); f = status_fault(s)
            if f: return self._abort(f)
            self._send(gen, lambda a: a.gripper(width_mm, effort))
            time.sleep(0.01)
        w = self._poll()['gripper_mm']; self._leave_moving()
        return True, f'그리퍼 {w:.1f} mm', w


class MockRobot(RobotWorker):
    """같은 인터페이스·시그널, 하드웨어 대신 MockArm. --mock 과 테스트용."""

    def __init__(self, cfg, time_scale=1.0, parent=None):
        self.mock_arm = MockArm(time_scale)
        super().__init__(cfg, arm_factory=lambda: self.mock_arm, gripper_s=1.5 / time_scale, parent=parent)
