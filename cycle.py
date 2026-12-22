"""자동 사이클 상태머신 (QObject, GUI 스레드).

IDLE → WAIT_OBJECT → PICK → MOVE_HOPPER → DROP → RETURN → WAIT_OBJECT
PAUSED   : 트레이 근처 동작(접근·하강·파지·상승) 중 손 감지, 카메라 오류/끊김, 운영자 일시정지.
           손 없는 새 영상 N프레임 뒤에 '시작'을 눌러야 이어감
SAFE_STOP: 로봇 동작 중단(오류·모드·통신·이탈·시간 초과) 또는 비상정지. 새 명령을 보내지 않음
파지 실패: 다시 검출해서 한 번 더 → 실패면 대기로(같은 자리 큐브는 트레이가 비거나 옮겨질 때까지 다시 집지 않음)
순서는 제너레이터(_program)로 쓰고, 로봇 cmd_done / 비전 결과가 한 단계씩 진행시킵니다.
"""
import math, time
import numpy as np
from PySide6.QtCore import QObject, QTimer, Signal

from calib import pose_to_T, cube_in_base, rot_xyz
from robot import (TIP_CLEAR_MM, flange_yaw, ik_check, check_path_ik, piper_fk, pose_from_T, fresh,
                   check_pose_target, check_wrist, interp_pose)
from vision import HandWatch, hand_report

STEPS = ['감지', '위치인식', '픽업', '투입구 정렬', '투입', '원위치 복귀']
ACTIVE = ('WAIT_OBJECT', 'PICK', 'MOVE_HOPPER', 'DROP', 'RETURN')
TOOL_DOWN_RX = -179.9     # SDK 데모(piper_ctrl_moveL.py)와 같은 '공구 아래' 자세
CAM_TIMEOUT_S = 0.5       # 트레이 근처 동작 중 영상이 이만큼 끊기면 일시정지
BLOCK_MM = 10.0           # 파지 포기한 큐브와 같은 자리로 보는 거리(카메라 좌표)
APPROACH_MM = 45.0        # 기본 접근 높이: 공구 아래로 큐브 위 80 mm 면 J5 67~71° 라 트레이 대부분에서 IK 거부
CLEAR_FRAMES = 5         # 하강 직전 접근 자세에서 손 없는 프레임이 이만큼 연속이어야 MOVE_L 하강
LOW_MM, RETREAT_MM = 30.0, 80.0   # 시작할 때 플랜지가 OBSERVE 보다 30 mm 넘게 낮으면 먼저 80 mm 곧게 위로


class CycleError(Exception):
    pass


class PickRefused(CycleError):
    """이 큐브 자리는 못 집음(트레이 범위·바닥·IK). 로봇 문제가 아니라 연속 운전은 끝내지 않고 다음 큐브를 기다림."""


def hold_gripper(robot, cfg):
    """그리퍼가 움직이는 중 멈춤(일시정지·정지·손 감지): 지금 측정 폭을 목표로 바로 보냄 → 더 닫지도 열지도 않음
    (열면 큐브를 떨어뜨림). 먼저 halt/emergency_hold 로 워커의 그리퍼 반복 전송을 끊은 뒤 부름(세대가 바뀌어 더 안 보냄).
    shortcut: robot.py 밖에서 워커 잠금으로 arm 에 직접 보냄, robot.py 에 그리퍼 유지 API 를 두면 그걸로 바꿈.
    → 보낸 폭 | None (피드백 없음·연결 전이면 안 보냄)"""
    s = robot.last
    if robot.arm is None or not fresh(s): return None
    w = float(s['gripper_mm'])
    got = robot._lock.acquire(timeout=0.1)       # robot._send_hold 처럼: 워커가 잠금을 쥔 채 멈췄어도 보냄
    try:
        for _ in range(3): robot.arm.gripper(w, cfg.get('grip_effort', 1000))
    except Exception:
        return None
    finally:
        if got: robot._lock.release()
    return w


def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def choose_rz(yaw_deg, rz_now):
    """큐브는 90° 대칭 → yaw+k·90 중 현재 플랜지 yaw(≈J6)에서 가장 덜 돌리는 값 (|변화| ≤ 45°)."""
    best = min((yaw_deg + k * 90 for k in range(-4, 5)), key=lambda c: abs(wrap180(c - rz_now)))
    return wrap180(best)


def grasp_targets(T_be, T_ec, cube, cfg, rz_now):
    """OBSERVE 자세 T_be 에서 본 큐브 → (접근 xyz, 파지 xyz, rpy, 큐브 윗면 base xyz). mm/도."""
    top = cube_in_base(T_be, T_ec, cube['top_cam_mm'])
    axis = np.asarray(T_be)[:3, :3] @ np.asarray(T_ec)[:3, :3] @ np.asarray(cube['axis_cam'], float)
    rz = choose_rz(math.degrees(math.atan2(axis[1], axis[0])), rz_now)
    grasp = [float(top[0]), float(top[1]), float(top[2] - cfg['grasp_depth_mm'] + cfg['fingertip_mm'])]
    approach = [grasp[0], grasp[1], grasp[2] + cfg.get('approach_mm', APPROACH_MM)]
    return approach, grasp, [TOOL_DOWN_RX, 0.0, rz], top


def check_pick(top, grasp, rpy, cfg):
    """집을 위치 검사: 큐브 XY 가 트레이 박스(로봇 좌표) 안, 손가락 끝 Z ≥ 작업대 + 5 mm. 문제 없으면 None."""
    tb = cfg['tray_box']
    if not (tb['x'][0] <= top[0] <= tb['x'][1] and tb['y'][0] <= top[1] <= tb['y'][1]):
        return f'큐브 위치 ({top[0]:.0f}, {top[1]:.0f}) mm 가 트레이 영역 {tb} 밖'
    tip = grasp[2] + (rot_xyz(*rpy) @ [0, 0, cfg['fingertip_mm']])[2]
    floor = cfg.get('table_z_mm', 0.0) + TIP_CLEAR_MM
    if tip < floor:
        return f'손가락 끝 목표 Z {tip:.0f} mm 가 작업대+{TIP_CLEAR_MM:.0f} mm ({floor:.0f}) 아래'
    return None


HOPPER_SEGS = 4           # 투입구 직선을 이만큼 나눠 MOVE_L: 펌웨어가 자세를 위치보다 먼저 돌려도 J5 가 한계에 안 닿게 (한 번에: 87°, 4구간: 66°)


def hopper_line(P, cfg):
    """투입구 직선 경로: TOP(티칭한 HOPPER_APPROACH 그대로) ↔ DROP 을 MOVE_L 로 내려가고 올라옴 (HOPPER_SEGS 구간).
    티칭 두 점은 손가락 끝이 위아래로 나란함(실기 설정: 수평 2.5 mm / 수직 146 mm) → 큐브가 곧게 내려감.
    플랜지를 수직으로 내리면(DROP XY 위에서) 손목이 펴지며 큐브가 62 mm 옆에서 비스듬히 들어가서 쓰지 않음.
    move_pose 가 할 검사(작업공간·손목·직선 IK)를 운전 전에 미리 하고, 구간마다 자세 먼저/위치 먼저 돈 경우도 IK 검사.
    기본은 꺼짐(cfg hopper_linear=True 일 때만): 자세 RX 가 ±180° 를 넘어가는데(-179.3 → +179.7) 실기 펌웨어가 MOVE_L 에서
    오일러 각을 어떻게 보간하는지 미확인 → 빈 손·저속·비상정지 대기로 먼저 확인한 뒤 켬. 꺼져 있으면 예전 관절 이동. → (사유 | None, 내려가는 점들[..., DROP], 올라오는 점들[..., TOP]). 예외를 내지 않음."""
    try:
        mx = cfg.get('max_joint_change_deg', 60.0)
        drop = pose_from_T(piper_fk(P['HOPPER_DROP'])); top = pose_from_T(piper_fk(P['HOPPER_APPROACH']))
        why = None if cfg.get('hopper_linear', False) else '설정 hopper_linear 꺼짐 (기본)'
        if not why and top[2] <= drop[2]: why = f'투입 자세 Z {drop[2]:.0f} mm 가 접근 높이 {top[2]:.0f} mm 이상'
        pts = [top] + [interp_pose(top, drop, k / HOPPER_SEGS) for k in range(1, HOPPER_SEGS)] + [drop]
        for seq, q in ((pts, P['HOPPER_APPROACH']), (pts[::-1], P['HOPPER_DROP'])):
            for a, b in zip(seq, seq[1:]):
                if why: break
                why = (check_pose_target(b[:3], b[3:], cfg) or check_wrist(a, b[3:], False) or check_path_ik(a, b, q, True, mx)
                       or ik_check(a[:3] + b[3:], q, max_change=mx)[0] or ik_check(b[:3] + a[3:], q, max_change=mx)[0])
                q = ik_check(b, q, max_change=999)[1]
        return why, pts[1:], pts[-2::-1]
    except Exception as e:          # 검사 오류도 예전 경로로 (사이클은 멈추지 않음)
        return f'검사 오류 {e!r}', None, None


class Cycle(QObject):
    state_changed = Signal(str)
    step_changed = Signal(int)       # 0 = 없음, 1..6
    count_changed = Signal(int)
    log = Signal(str)
    message = Signal(str)            # 체험 화면 안내 문구

    def __init__(self, robot, store, parent=None):
        super().__init__(parent)
        self.robot, self.store = robot, store
        self.state, self.step, self.count = 'IDLE', 0, 0
        self.snap = None; self.vision = None
        self.hands = HandWatch(store.data); self._clear_n = 0; self._seen = False     # 손 감시 (손가락 마스크, 근거리 규칙은 vision.HandWatch)
        self._gen = None; self._op = None; self._pending = None
        self._resume = None; self._paused_from = None
        self._watch_hand = False; self._wait_since = 0.0
        self._vis_t = 0.0; self._clear = 0; self._blocked = None; self._block_msg = False
        robot.cmd_done.connect(self._on_done)
        robot.snapshot.connect(self._on_snap)
        robot.aborted.connect(self._safe_stop)
        robot.estopped.connect(lambda: self._safe_stop('비상정지'))
        self._cam_timer = QTimer(self); self._cam_timer.timeout.connect(self._check_camera); self._cam_timer.start(100)

    @property
    def running(self):
        return self._gen is not None or self.state == 'PAUSED'

    # ------------------------------------------------ 운영 API
    def start(self):
        if self.state == 'PAUSED': return self.resume()
        if self._gen is not None: return False
        miss = self.store.missing_for_cycle()
        if miss: return self._refuse('설정 누락: ' + ', '.join(miss))
        if self.robot.state != 'READY': return self._refuse('로봇이 준비 상태가 아닙니다 (CAN 모드 전환 필요)')
        self.log.emit('사이클 시작'); self._gen = self._program(); self._advance(None); return True

    def stop(self):
        was = self.running; op = self._op
        self._gen = self._op = self._resume = None; self._watch_hand = False; self.hands.near = False
        if self._pending is not None:
            grip = op is not None and op[:2] == ('cmd', 'gripper')
            self._pending = None; self.robot.halt('사이클 정지')
            if grip: self._grip_hold()
        self._set('IDLE', 0)
        if was: self.log.emit('사이클 정지'); self.message.emit('정지했습니다')

    def pause(self, reason='운영자 일시정지'):
        if self.state not in ACTIVE or self._gen is None: return
        self._paused_from = self.state; self._resume = None; self._clear = 0
        self._set('PAUSED', self.step); self.log.emit(f'일시정지: {reason}'); self.message.emit(reason)
        if self._pending is not None:
            self.robot.halt('일시정지')       # → hold, cmd_done(False) 가 오면 재개 시 재전송
            if self._op and self._op[:2] == ('cmd', 'gripper'): self._grip_hold()

    def _grip_hold(self):
        w = hold_gripper(self.robot, self.store.data)
        self.log.emit(f'그리퍼 지금 폭 {w:.1f} mm 로 유지 (닫기·열기 멈춤)' if w is not None else '그리퍼 유지 못 보냄 (피드백 없음)')

    def resume(self):
        if self.state != 'PAUSED': return False
        n = int(self.store.data.get('stable_frames', 8))
        if self._clear < n or time.monotonic() - self._vis_t > CAM_TIMEOUT_S:
            return self._refuse(f'카메라 확인 중 — 손 없는 새 영상 {n}프레임 필요 ({min(self._clear, n)}/{n})')
        if self._pending is not None: return self._refuse('정지 처리 중입니다. 잠시 후 다시 누르세요')
        if self.robot.state != 'READY': return self._refuse('로봇이 준비 상태가 아닙니다')
        self._set(self._paused_from, self.step); self.log.emit('재개')
        how, val = self._resume or ('reissue', None); self._resume = None
        if how == 'advance': self._advance(val)
        else: self._issue(self._op)
        return True

    # ------------------------------------------------ 입력
    def _on_snap(self, s):
        self.snap = s

    def _hand(self, res):
        """감시 중이면 HandWatch(손가락 마스크·근거리 2 프레임), 아니면 비전의 손 판정. 손이면 덩어리를 기록·영상 저장."""
        if not self._watch_hand: return bool(res.get('hand'))
        s = self.snap; grip = s['gripper_mm'] if s and s.get('connected') else self.store.data.get('gripper_open_mm', 70)
        blobs = self.hands.check(res, grip)
        if self.hands.ignored_new and self.state in ACTIVE:
            self.log.emit(f'손 감지 (손 감지 정지 꺼짐 — 계속): {hand_report(res, self.hands.ignored, save=False)[0]}')
        if blobs and self.state in ACTIVE:
            what, path = hand_report(res, blobs)
            self.log.emit(f'손 판정{" (근거리 2프레임)" if self.hands.near else ""}: {what}' + (f' → {path}' if path else ''))
        return bool(blobs)

    def on_vision(self, res):
        self.vision = res; self._vis_t = time.monotonic()
        bad, hand = bool(res.get('error')), self._hand(res)
        if res.get('seen') and not self._seen and not res.get('hand') and self._gen is not None and not self._watch_hand:
            self.log.emit('트레이에 손·물체 보임 (손 감지 정지 꺼짐 — 계속)')
        self._seen = bool(res.get('seen'))
        self._clear = 0 if bad or hand else self._clear + 1
        if self._blocked is not None and not bad and not hand and res.get('n', 0) == 0:
            self._blocked = None          # 트레이가 비었음 → 다시 집어도 됨
        if self._gen is None: return
        if self._watch_hand and self.state in ACTIVE and (bad or hand):
            self.pause('카메라 오류 — 안전을 위해 멈춤' if bad else '손 감지 — 작업 영역에서 손을 치워 주세요'); return
        if self.state in ACTIVE and self._op and self._op[0] == 'clear':      # 하강 직전 손 없는 프레임 확인
            self._clear_n += 1
            if self._clear_n >= self._op[1]:
                self._op = None; self.log.emit(f'하강 전 손 확인: {CLEAR_FRAMES}프레임 손 없음'); self._advance(None)
            return
        if self.state in ACTIVE and self._op and self._op[0] == 'cube':
            st = res.get('stable')
            if st is None or res['since'] < self._wait_since: return
            if not self._op[1] and self._blocked is not None and \
                    np.linalg.norm(np.asarray(st['top_cam_mm']) - self._blocked) < BLOCK_MM:
                if not self._block_msg:
                    self._block_msg = True; self.message.emit('이 자리의 큐브는 집을 수 없어요. 꺼냈다가 가운데에 다시 놓아 주세요')
                return
            self._op = None; self._advance(st)

    def _check_camera(self):
        if self._gen is not None and self._watch_hand and self.state in ACTIVE and \
                time.monotonic() - self._vis_t > CAM_TIMEOUT_S:
            self.pause('카메라 영상 끊김 — 안전을 위해 멈춤')

    def _on_done(self, cid, ok, msg, res):
        if cid != self._pending: return
        self._pending = None
        if self._gen is None: return
        if self.state == 'PAUSED':
            self._resume = ('advance', (msg, res)) if ok else ('reissue', None); return
        if ok: return self._advance((msg, res))
        if self.robot.state in ('SAFE_STOP', 'ESTOP'): return self._safe_stop(msg)
        self._abandon(f'명령 실패: {msg}')

    # ------------------------------------------------ 진행
    def _advance(self, value):
        try:
            op = self._gen.send(value)
        except StopIteration:
            self._gen = None; self._set('IDLE', 0); return
        except CycleError as e:
            return self._abandon(str(e))
        self._op = op; self._issue(op)

    def _issue(self, op):
        if op[0] == 'cmd':
            self._pending = getattr(self.robot, op[1])(**op[2])
        elif op[0] == 'cube':
            self._wait_since = time.monotonic()
        elif op[0] == 'clear':
            self._clear_n = 0

    def _safe_stop(self, why):
        if not self.running: return
        self._gen = self._op = self._pending = self._resume = None; self._watch_hand = False
        self.hands.near = False; self._grip_hold()      # 로봇 유지 경로도 그리퍼를 잡지만, 사이클 쪽에서도 지금 폭 유지 (열지 않음)
        self._set('SAFE_STOP', self.step); self.log.emit(f'안전 정지: {why}'); self.message.emit('안전 정지 — 담당자를 불러 주세요')

    def _abandon(self, why):
        self._gen = self._op = self._resume = None; self._watch_hand = False; self.hands.near = False
        self._set('IDLE', 0); self.log.emit(f'사이클 중단: {why}'); self.message.emit(why)

    def _refuse(self, why):
        self.log.emit(f'시작 불가: {why}'); self.message.emit(why); return False

    def _set(self, state, step):
        if state != self.state: self.state = state; self.state_changed.emit(state)
        if step != self.step: self.step = step; self.step_changed.emit(step)

    # ------------------------------------------------ 순서
    def _cmd(self, name, **kw):
        return ('cmd', name, kw)

    def _targets(self, cube):
        c = self.store.data; s = self.snap
        if s is None or not s.get('connected') or s.get('stale'):
            raise CycleError('로봇 자세를 읽을 수 없습니다')
        rz_now = flange_yaw(rot_xyz(*s['pose'][3:6]))
        approach, grasp, rpy, top = grasp_targets(pose_to_T(s['pose']), c['T_ee_cam'], cube, c, rz_now)
        mx = c.get('max_joint_change_deg', 60.0)
        why = check_pick(top, grasp, rpy, c)
        if not why:      # IK 사전 검사: 접근(MOVE_P, 현재 관절에서) → 하강(MOVE_L) 이 소프트 한계·회전 60° 안에서 풀리는지
            why, qa = ik_check(approach + rpy, s['joints'], max_change=mx)
            why = why or check_path_ik(approach + rpy, grasp + rpy, qa, True, mx)
        if why: raise PickRefused(f'집기 거부: {why}')
        self.log.emit(f'큐브 {cube["side_mm"]:.0f} mm, 윗면(로봇) {np.round(top, 1).tolist()} mm, 파지 RZ {rpy[2]:.1f}°')
        return approach, grasp, rpy

    def _program(self):
        c = self.store.data; P = c['poses']; s = self.snap
        hop_why, hop_down, hop_up = hopper_line(P, c)       # 자세는 운전 중 안 바뀜 → 시작할 때 한 번만 판단
        self.log.emit(f'투입구 직선 경로 불가: {hop_why} → 예전 관절 이동으로 진행' if hop_why else
                      f'투입구 직선 경로: 접근 Z {hop_up[-1][2]:.1f} → 투입 Z {hop_down[-1][2]:.1f} mm (MOVE_L {HOPPER_SEGS}구간)')
        if s and fresh(s) and s['pose'][2] < piper_fk(P['OBSERVE'])[2, 3] - LOW_MM:
            # 낮은 자세(예: 파지 중 정지)에서 바로 관절 이동하면 트레이를 쓸 수 있음 → 먼저 곧게 위로 (작업공간·IK 검사 거침)
            self._set('RETURN', 6); self.message.emit('먼저 위로 빠져요')
            yield self._cmd('move_pose', xyz=[s['pose'][0], s['pose'][1], s['pose'][2] + RETREAT_MM], rpy=s['pose'][3:6],
                            linear=True, tool_down=False)
        self._set('RETURN', 6); self.message.emit('준비 자세로 이동합니다')
        yield self._cmd('move_joints', target=P['OBSERVE'])
        while True:
            self._set('WAIT_OBJECT', 1); self.message.emit('트레이에 큐브를 올려 주세요'); self._block_msg = False
            cube = yield ('cube', False)
            grasped = refused = False
            for attempt in (1, 2):
                if attempt == 2:      # 다시 검출: OBSERVE 로 돌아가 새 정지 큐브로 목표를 다시 계산
                    self._set('PICK', 2); self.message.emit('다시 찾고 있어요')
                    yield self._cmd('move_joints', target=P['OBSERVE'])
                    cube = yield ('cube', True)
                self._set('PICK', 2)
                try:
                    approach, grasp, rpy = self._targets(cube)
                except PickRefused as e:
                    if not c.get('continuous', False): raise
                    # 연속 운전: 사이클을 끝내지 않음. 팔은 OBSERVE 그대로(여기까지 이 큐브로 움직인 것 없음 / 2회차는 이미 OBSERVE 복귀),
                    # 같은 자리 큐브는 옮겨지거나 트레이가 빌 때까지 다시 안 봄
                    self._blocked = np.asarray(cube['top_cam_mm'], float); refused = True
                    self.log.emit(f'{e} → 다음 큐브 대기'); break
                self._set('PICK', 3); self.message.emit('큐브를 집고 있어요')
                self._watch_hand = True       # 접근·하강·파지·상승 내내 손/카메라 감시
                yield self._cmd('gripper', width_mm=c['gripper_open_mm'])
                yield self._cmd('move_pose', xyz=approach, rpy=rpy, linear=False)
                yield ('clear', CLEAR_FRAMES)       # 접근 자세에서 손 없는 프레임 연속 확인 뒤에만 하강
                self.hands.near = True              # 접근 높이 아래(하강·파지·상승): 근거리 손 규칙
                yield self._cmd('move_pose', xyz=grasp, rpy=rpy, linear=True)
                _, width = yield self._cmd('gripper', width_mm=0)
                grasped = abs(width - cube['side_mm']) <= c['grip_tol_mm']
                self.log.emit(f'파지 {attempt}회: 폭 {width:.1f} mm / 큐브 {cube["side_mm"]:.0f} mm → {"성공" if grasped else "실패"}')
                if not grasped:
                    yield self._cmd('gripper', width_mm=c['gripper_open_mm'])
                yield self._cmd('move_pose', xyz=approach, rpy=rpy, linear=True)
                self.hands.near = False; self._watch_hand = False
                if grasped: break
            if refused: continue
            if not grasped:
                self._blocked = np.asarray(cube['top_cam_mm'], float)
                self.message.emit('큐브를 잡지 못했어요. 다시 놓아 주세요'); self.log.emit('파지 2회 실패 → 대기')
                self._set('RETURN', 6)
                yield self._cmd('move_joints', target=P['OBSERVE'])
                if not c.get('continuous', False):        # 한 번 시작 = 한 사이클 → 대기(IDLE)
                    self.message.emit('큐브를 잡지 못했어요. 다시 놓고 시작을 눌러 주세요'); return
                continue
            self._blocked = None
            self._set('MOVE_HOPPER', 4); self.message.emit('투입구로 옮기고 있어요')
            yield self._cmd('move_joints', target=P['HOPPER_APPROACH'])
            if hop_why:          # 예전 흐름 (실기 검증된 관절 이동)
                yield self._cmd('move_joints', target=P['HOPPER_DROP'])
            else:                # 안으로는 곧게 아래로
                for p in hop_down: yield self._cmd('move_pose', xyz=p[:3], rpy=p[3:], linear=True, tool_down=False)
            self._set('DROP', 5); self.message.emit('투입!')
            yield self._cmd('gripper', width_mm=c['gripper_open_mm'])
            if hop_why: yield self._cmd('move_joints', target=P['HOPPER_APPROACH'])
            else:
                for p in hop_up: yield self._cmd('move_pose', xyz=p[:3], rpy=p[3:], linear=True, tool_down=False)
            self._set('RETURN', 6); self.message.emit('원위치로 돌아가요')
            yield self._cmd('move_joints', target=P['OBSERVE'])
            self.count += 1; self.count_changed.emit(self.count); self.log.emit(f'사이클 완료 (누적 {self.count})')
            if not c.get('continuous', False):            # config continuous=False(기본): 시작 한 번에 한 사이클
                self.message.emit('한 사이클 완료 — 시작을 누르면 다시'); return
