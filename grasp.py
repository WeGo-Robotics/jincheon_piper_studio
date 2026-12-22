"""단일 파지 시험 9단계 — tools/grasp_test.py(터미널)와 운영자 화면 [단일 파지 시험] 카드가 같이 쓰는 한 구현.

next() 는 다음 한 단계만 실행합니다(사람이 단계마다 확인). 속도 10% 고정.
안전: robot.RobotWorker 검사 그대로(관절 한계·이동 중 관절 감시, 작업공간, 손가락 끝 ≥ 작업대+5 mm, 손목 뒤집힘,
피드백 끊김·오류 시 정지) + ③ IK 사전 검사 + ④~⑧ 손 감지(vision.HandWatch: 손가락 마스크 제외, 접근 높이 아래는
2 프레임 연속)·카메라 오류/끊김 → 유지(emergency_hold) + 그리퍼 지금 폭 유지. ⑥ 하강 직전 손 없는 5 프레임.
"""
import time
import numpy as np
from PySide6.QtCore import QObject, QTimer, Signal

from robot import MODE_NAMES, ARM_STATUS_NAMES, fresh, flange_yaw, check_pose_target, check_wrist, ik_check, check_path_ik
from calib import pose_to_T, rot_xyz
from cycle import grasp_targets, check_pick
from vision import HandWatch, hand_report

SPEED = 10
CAM_TIMEOUT_S = 0.5
CLEAR_FRAMES = 5          # 하강 직전 접근 자세에서 손 없는 프레임 연속 (cycle.CLEAR_FRAMES 와 같음)
FEEDBACK_S, CUBE_S, CLEAR_S, CMD_S = 5.0, 15.0, 3.0, 60.0
CHECK_EYE = '손가락 중심이 큐브 중심 위에 있는지 눈으로 확인 후 [다음 단계]'


def status_lines(s, state):
    return [f'연결 {s["connected"]}  지연 {s.get("age_s", 0):.2f}s  모드 {MODE_NAMES.get(s["ctrl_mode"], s["ctrl_mode"])}  '
            f'상태 {ARM_STATUS_NAMES.get(s["arm_status"], s["arm_status"])}  오류 {s["err_code"]}  모터 활성 {s.get("enabled")}',
            f'관절 {np.round(s["joints"], 1).tolist()} °',
            f'끝점 {np.round(s["pose"], 1).tolist()} (mm, °)  그리퍼 {s["gripper_mm"]:.1f} mm  로봇 {state}']


class GraspRunner(QObject):
    """res[n] = dict(ok=True|False|None(진행 중), lines=[...], warn=bool). 실패한 단계는 다시 시도할 수 있고,
    안전 정지(tripped) 뒤에는 [처음부터](reset) 만. Qt 이벤트 루프(앱 또는 grasp_test 의 processEvents)에서 돎."""
    changed = Signal()
    log = Signal(str)

    def __init__(self, robot, cfg, parent=None):
        super().__init__(parent)
        self.robot, self.cfg, self.vis, self.vis_t = robot, cfg, None, 0.0
        robot.cmd_done.connect(self._on_done)
        self._timer = QTimer(self); self._timer.timeout.connect(self._tick); self._timer.start(50)
        self.reset()

    # ------------------------------------------------ 상태
    def reset(self):
        self.n, self.res, self.cube, self.plan, self.grip_ok = 1, {}, None, None, None
        self.watch, self.tripped, self.clean_n = False, None, 0
        self.hands = HandWatch(self.cfg)
        self._phase = self._cid = None; self._t0 = 0.0
        self.changed.emit()

    @property
    def busy(self):
        return self._phase is not None

    @property
    def active(self):
        """시작했고 아직 끝·[처음부터] 전: 사이클·마법사·조그를 막음."""
        return self.busy or 1 < self.n <= 9

    def title(self, n):
        p = self.plan; dz = f'{p["approach"][2] - p["grasp"][2]:.0f} mm ' if p else ''
        return ['상태 읽기', 'CAN 모드 전환 (현재 자세 유지, 모터 활성)', '정지한 큐브 검출 → 목표 계산 (팔은 안 움직임)',
                f'그리퍼 열기 {self.cfg["gripper_open_mm"]} mm', f'MOVE_P 큐브 위 {dz}로 이동 (속도 {SPEED}%)',
                f'MOVE_L 파지 높이로 하강 (속도 {SPEED}%)', '그리퍼 닫기', f'MOVE_L {dz}위로 (속도 {SPEED}%)',
                '현재 위치 유지 (hold) 후 종료'][n - 1]

    def why_not(self):
        """[다음 단계] 를 못 누르는 이유 | None."""
        n, st = self.n, self.robot.state
        if self.busy: return '진행 중'
        if self.tripped: return f'안전 정지: {self.tripped} — [처음부터]'
        if n > 9: return '끝 — [처음부터]'
        if n > 1 and not self.res.get(n - 1, {}).get('ok'): return '이전 단계가 OK 아님'
        if n == 2 and st not in ('SAFE_STOP', 'READY'): return f'로봇 {st}'
        if n >= 3 and st != 'READY': return f'로봇 {st} (준비 아님)'
        return None

    # ------------------------------------------------ 진행
    def next(self):
        why = self.why_not()
        if why: self.log.emit(f'거부: {why}'); return False
        n = self.n; self._t0 = time.monotonic(); self.res[n] = dict(ok=None, lines=['진행 중…'], warn=False)
        if n == 1: self._phase = 'feedback'
        elif n == 2: self._cmd(self.robot.set_can_mode())
        elif n == 3: self._phase = 'cube'
        elif n == 4:
            self.watch = True; self.vis_t = time.monotonic()        # 여기부터 상승까지 손·카메라 감시
            self._cmd(self.robot.gripper(self.cfg['gripper_open_mm']))
        elif n == 5: self._move('approach', False)
        elif n == 6: self.clean_n = 0; self._phase = 'clear'         # 손 없는 5 프레임 → 근거리 규칙 켜고 하강
        elif n == 7: self._cmd(self.robot.gripper(0))
        elif n == 8: self._move('lift', True)
        else:
            self.robot.halt('파지 시험 끝')
            g = self.res.get(7, {}).get('lines', ['—'])[-1]
            self._finish(9, [f'결과: {"파지 OK" if self.grip_ok else "파지 실패"} — {g}'], warn=not self.grip_ok)
        self.changed.emit(); self._tick(); return True

    def abort(self, why='운영자 중단'):
        """[유지 후 중단]: 시작한 뒤면 유지(emergency_hold) + 그리퍼 지금 폭 유지, 그리고 1단계로."""
        if self.active and not self.tripped: self._trip(why)
        self.reset()

    def _cmd(self, cid):
        self._cid, self._phase, self._t0 = cid, 'cmd', time.monotonic()

    def _move(self, key, linear):
        p = self.plan; self._cmd(self.robot.move_pose(p[key], p['rpy'], linear=linear, speed=SPEED))

    def _finish(self, n, lines, ok=True, warn=False):
        self._phase = self._cid = None
        self.res[n] = dict(ok=ok, lines=lines, warn=warn)
        for l in lines: self.log.emit(l)
        if ok: self.n = n + 1
        self.changed.emit()

    def _fail(self, n, lines):
        self._finish(n, lines if isinstance(lines, list) else [lines], ok=False)

    def _trip(self, why):
        if self.tripped: return
        self.tripped, self.watch = why, False; self.hands.near = False
        self.robot.emergency_hold(why)                  # 관절 + 그리퍼 지금 폭 유지 (닫던 중이면 그 폭에서 멈춤, 열지 않음)
        s = self.robot.last; w = s['gripper_mm'] if fresh(s) else None
        self._fail(self.n, [f'안전 정지: {why} → 현재 위치 유지'] + ([f'그리퍼 지금 폭 {w:.1f} mm 로 유지'] if w is not None else []))

    def _on_done(self, cid, ok, msg, res):
        if cid != self._cid or self.tripped: return
        n, s = self.n, self.robot.last
        if not ok: return self._fail(n, f'실패: {msg}')
        if n == 2: return self._finish(2, status_lines(s, self.robot.state))
        if n == 4: return self._finish(4, [f'그리퍼 {res:.1f} mm'])
        if n == 7:
            side, tol = self.cube['side_mm'], self.cfg['grip_tol_mm']; self.grip_ok = abs(res - side) <= tol
            return self._finish(7, [f'폭 {res:.1f} mm / 큐브 {side:.1f} mm → {"파지 OK" if self.grip_ok else "파지 실패"} '
                                    f'(허용 ±{tol} mm)'], warn=not self.grip_ok)
        if n == 8: self.watch = False; self.hands.near = False
        p = self.plan[{5: 'approach', 6: 'grasp', 8: 'lift'}[n]]
        self._finish(n, [f'목표 플랜지 {np.round(p, 1).tolist()} mm'] + status_lines(s, self.robot.state))

    def on_vision(self, r):
        self.vis, self.vis_t = r, time.monotonic()
        if self._phase == 'cube':
            if r.get('error'): return self._fail(3, f'카메라 오류: {r["error"]}')
            if not r.get('hand') and r.get('stable') is not None and r['since'] >= self._t0: self._plan(r['stable'])
            return
        if not self.watch: return
        if r.get('error'): return self._trip(f'카메라 오류: {r["error"]}')
        s = self.robot.last
        blobs = self.hands.check(r, s['gripper_mm'] if fresh(s) else self.cfg['gripper_open_mm'])
        if self.hands.ignored_new:
            self.log.emit(f'손 감지 (손 감지 정지 꺼짐 — 계속): {hand_report(r, self.hands.ignored, save=False)[0]}')
        if blobs:
            what, path = hand_report(r, blobs)
            self.log.emit(f'손 판정{" (근거리 2프레임)" if self.hands.near else ""}: {what}' + (f' → {path}' if path else ''))
            return self._trip('손 감지')
        self.clean_n += 1
        if self._phase == 'clear' and self.clean_n >= CLEAR_FRAMES:
            self.log.emit(f'하강 전 손 확인: {CLEAR_FRAMES}프레임 손 없음')
            self.hands.near = True; self._move('grasp', True)              # 접근 높이 아래(하강·파지·상승): 근거리 손 규칙

    def _tick(self):
        ph, now = self._phase, time.monotonic()
        if ph == 'feedback':
            s = self.robot.last
            if fresh(s): self._finish(1, status_lines(s, self.robot.state))
            elif now - self._t0 > FEEDBACK_S: self._fail(1, status_lines(s, self.robot.state) + ['로봇 피드백 없음'])
        elif ph is None: return
        elif self.watch and now - self.vis_t > CAM_TIMEOUT_S: self._trip('카메라 영상 끊김')
        elif ph == 'cube' and now - self._t0 > CUBE_S: self._fail(3, f'{CUBE_S:.0f}s 안에 정지한 큐브를 못 찾음 (손·ROI·조명 확인)')
        elif ph == 'clear' and now - self._t0 > CLEAR_S: self._trip('하강 전 손 확인 시간 초과')
        elif ph == 'cmd' and now - self._t0 > CMD_S: self._trip('응답 시간 초과')

    def _plan(self, cube):
        c, s = self.cfg, self.robot.last
        if not fresh(s): return self._fail(3, '로봇 피드백 없음')
        rz_now = flange_yaw(rot_xyz(*s['pose'][3:6]))
        approach, grasp, rpy, top = grasp_targets(pose_to_T(s['pose']), np.asarray(c['T_ee_cam'], float), cube, c, rz_now)
        lift = list(approach)          # 접근 높이로 다시 올림 (80 mm 위는 J5 한계에 걸림)
        why = check_pick(top, grasp, rpy, c) or check_wrist(s['pose'], rpy)
        for p in (approach, grasp, lift):
            why = why or check_pose_target(p, rpy, c)
        # IK 사전 검사 (PiPER DH, 현재 관절에서 이어서): 소프트 한계(J5 ±68° 등), 한 번 이동에 관절 60° 넘게 회전 금지
        mx = c.get('max_joint_change_deg', 60.0)
        w1, qa = ik_check(approach + rpy, s['joints'], max_change=mx)
        w2, qg = ik_check(grasp + rpy, qa, max_change=mx)
        why = why or w1 or check_path_ik(approach + rpy, grasp + rpy, qa, True, mx) or w2 \
            or check_path_ik(grasp + rpy, lift + rpy, qg, True, mx)
        lines = [f'큐브 한 변 {cube["side_mm"]:.1f} mm, 윗면(카메라) {np.round(cube["top_cam_mm"], 1).tolist()} mm',
                 f'윗면(로봇) {np.round(top, 1).tolist()} mm',
                 f'플랜지 목표: 접근 {np.round(approach, 1).tolist()}  파지 {np.round(grasp, 1).tolist()}  '
                 f'자세 {np.round(rpy, 1).tolist()}  (손가락 끝 {c["fingertip_mm"]} mm 아래)',
                 f'예상 관절(IK): 접근 {np.round(qa, 1).tolist()}  파지 {np.round(qg, 1).tolist()}']
        if why: return self._fail(3, lines + [f'목표 거부: {why}'])
        self.cube, self.plan = cube, dict(approach=approach, grasp=grasp, lift=lift, rpy=rpy, top=top, qa=qa, qg=qg)
        self._finish(3, lines)
