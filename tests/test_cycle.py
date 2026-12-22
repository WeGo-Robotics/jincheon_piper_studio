"""자동 사이클: MockRobot + 합성 검출 (하드웨어 없음)."""
import copy, time
import pytest

from robot import MockRobot
from store import Store, MOCK_DEFAULTS
from cycle import Cycle, check_pick, hopper_line
from vision import StabilityTracker, mock_dets
from conftest import wait_until

MOTION = ('pose', 'gripper')
# 투입구 수직 경로 시험 자세. conftest 의 mock 자세(robot.MOCK_POSES)는 DROP 이 APPROACH 보다 높아 예전 흐름
REAL_HOPPER = {'HOPPER_APPROACH': [-52.0, 71.93, -64.8, 4.81, 57.28, -10.6], 'HOPPER_DROP': [-52.11, 97.41, -64.8, 4.69, 59.62, -13.75]}   # config.json 실기
# 움직이는 시험은 실기 APPROACH 와 같은 자세로 (+20, -20, -100) mm 아래 DROP (자세 변화 0°, J5 33~57°). 실기 자세는 test_hopper_line_real_poses 에서 계산만
LINE_HOPPER = {'HOPPER_APPROACH': REAL_HOPPER['HOPPER_APPROACH'], 'HOPPER_DROP': [-51.14, 81.06, -49.64, 6.62, 33.02, -12.81]}


class Rig:
    def __init__(self, qapp, tmp_path, time_scale=20, **cfg):
        d = copy.deepcopy(MOCK_DEFAULTS); d.update(cfg)
        self.app = qapp; self.store = Store(str(tmp_path / 'c.json'), d)
        self.robot = MockRobot(self.store.data, time_scale=time_scale); self.cyc = Cycle(self.robot, self.store)
        self.logs, self.states, self.steps, self.msgs = [], [], [], []
        self.cyc.log.connect(self.logs.append); self.cyc.state_changed.connect(self.states.append)
        self.cyc.step_changed.connect(self.steps.append); self.cyc.message.connect(self.msgs.append)
        self.tracker = StabilityTracker(self.store.data['tray_roi'], 8, 3.0)
        self.cube, self.hand, self.feed, self.error = True, False, True, None; self._t = 0.0
        self.robot.start()
        self.robot.set_can_mode()
        assert wait_until(qapp, lambda: self.robot.state == 'READY', 5)

    def frame(self, now):
        if self.error:
            return dict(stable=None, hand=False, n=0, since=None, t=now, dets=[], source='NONE', error=self.error)
        return self.track(mock_dets(self.cube, self.hand, now), now)

    def track(self, dets, now):          # CameraWorker._emit 처럼 검출 목록도 실음
        return dict(self.tracker.update(dets, now), dets=dets, t=now)

    def pump(self, cond, timeout=15.0):
        def step():
            now = time.monotonic()
            if self.feed and now - self._t > 0.02:
                self._t = now; self.cyc.on_vision(self.frame(now))
            return cond()
        return wait_until(self.app, step, timeout)

    def sent(self, kind=None, k=0):
        return [m for m in self.robot.mock_arm.sent[k:] if kind is None or m[0] == kind]

    def close(self):
        self.cyc.stop(); self.robot.stop()


@pytest.fixture
def rig(qapp, tmp_path):
    r = Rig(qapp, tmp_path); yield r; r.close()


@pytest.fixture
def line_rig(qapp, tmp_path):
    r = Rig(qapp, tmp_path, hopper_linear=True, poses=dict(copy.deepcopy(MOCK_DEFAULTS['poses']), **LINE_HOPPER)); yield r; r.close()


def after_grasp(rig):
    """마지막 파지 닫기(그리퍼 0)부터 보낸 관절·직교·그리퍼 명령. 100 Hz 반복은 하나로, 관절은 (종류, 목표)만."""
    s = rig.sent(); i = max(k for k, m in enumerate(s) if m == ('gripper', 0)); out = []
    for m in s[i:]:
        m = m[:2] if m[0] == 'joint' else m
        if not out or out[-1] != m: out.append(m)
    return out


def test_happy_path_counts_one(rig):
    assert rig.cyc.start()
    assert rig.pump(lambda: rig.cyc.count == 1, 20), (rig.cyc.state, rig.logs[-5:])
    for s in ('WAIT_OBJECT', 'PICK', 'MOVE_HOPPER', 'DROP', 'RETURN'):
        assert s in rig.states
    assert [s for s in rig.steps if s] == [6, 1, 2, 3, 4, 5, 6]      # 처음 6 = 시작할 때 관찰 자세로
    assert ('gripper', 0) in rig.sent() and any('성공' in l for l in rig.logs)


@pytest.mark.parametrize('continuous', [False, True])
def test_one_cycle_per_start_unless_continuous(qapp, tmp_path, continuous):
    """continuous=False(기본): 큐브 하나 처리 → 대기(IDLE) + '한 사이클 완료', 두 번째 큐브는 [시작] 전엔 안 집음. True: 계속."""
    rig = Rig(qapp, tmp_path, continuous=continuous)
    try:
        assert rig.cyc.start()
        if continuous:
            assert rig.pump(lambda: rig.cyc.count == 2, 30), (rig.cyc.state, rig.logs[-5:])
            assert rig.cyc.running and 'IDLE' not in rig.states
            return
        assert rig.pump(lambda: rig.cyc.count == 1 and rig.cyc.state == 'IDLE', 20), (rig.cyc.state, rig.logs[-5:])
        assert not rig.cyc.running and rig.msgs[-1] == '한 사이클 완료 — 시작을 누르면 다시'
        n = len(rig.sent('gripper'))
        assert not rig.pump(lambda: rig.cyc.state != 'IDLE', 1.0) and len(rig.sent('gripper')) == n   # 큐브가 있어도 안 집음
        assert rig.cyc.start() and rig.pump(lambda: rig.cyc.count == 2 and rig.cyc.state == 'IDLE', 20)
    finally:
        rig.close()


def test_grasp_fail_redetects_once_then_waits_without_loop(rig):
    rig.robot.mock_arm.grip_block = None          # 빈 손으로 닫힘 → 폭 0
    assert rig.cyc.start()
    assert rig.pump(lambda: any('2회 실패' in l for l in rig.logs) and rig.cyc.state == 'IDLE', 20), rig.logs[-5:]   # 한 사이클 → 대기
    assert sum(1 for l in rig.logs if '회: 폭' in l and '실패' in l) == 2
    sent = rig.robot.mock_arm.sent       # 그리퍼 명령은 100 Hz 반복 → 닫기 명령의 첫 프레임만
    closes = [i for i, m in enumerate(sent) if m == ('gripper', 0) and sent[i - 1] != m]
    assert len(closes) == 2
    obs = tuple(rig.store.data['poses']['OBSERVE'])
    assert any(m[0] == 'joint' and m[1] == obs for m in sent[closes[0]:closes[1]])   # 두 번째 전에 OBSERVE 로 가서 재검출
    assert rig.cyc.count == 0 and 'MOVE_HOPPER' not in rig.states
    n = len(rig.sent('gripper')); assert rig.cyc.start()
    assert not rig.pump(lambda: rig.cyc.state == 'PICK', 1.5)      # 다시 시작해도 같은 자리 큐브는 다시 집지 않음(무한 반복 없음)
    assert len(rig.sent('gripper')) == n and any('꺼냈다가' in m for m in rig.msgs)
    rig.cube = False; rig.pump(lambda: False, 0.2); rig.cube = True                # 트레이를 비웠다가 다시 놓음
    assert rig.pump(lambda: rig.cyc.state == 'PICK', 5)


def test_hand_during_descend_pauses(rig):
    assert rig.cyc.start()
    assert rig.pump(lambda: rig.cyc._watch_hand and any(m[0] == 'pose' and m[2] for m in rig.sent()), 10)   # MOVE_L 하강 중
    rig.hand = True
    assert rig.pump(lambda: rig.cyc.state == 'PAUSED', 2)
    assert wait_until(rig.app, lambda: rig.cyc._pending is None and rig.robot.state == 'READY', 3)
    n = len(rig.robot.mock_arm.sent); rig.pump(lambda: False, 0.4)
    assert len(rig.robot.mock_arm.sent) == n      # 일시정지 중에는 새 명령 없음
    rig.hand = False; rig.pump(lambda: rig.cyc._clear >= 1, 1)
    assert not rig.cyc.start() and rig.cyc.state == 'PAUSED'                   # 손 없는 영상 N프레임 전에는 재개 거부
    assert rig.pump(lambda: rig.cyc._clear >= 8, 2)
    assert rig.cyc.start()
    assert rig.pump(lambda: rig.cyc.count == 1, 20), (rig.cyc.state, rig.logs[-5:])


@pytest.mark.parametrize('how', ['pause', 'stop'])
def test_pause_or_stop_during_close_holds_gripper(rig, how):
    """닫는 중 일시정지·정지(손 감지 포함) → 지금 폭 유지: 0 으로 계속 닫지도, 열어서 큐브를 떨어뜨리지도 않음.
    일시정지 뒤 재개하면 닫기를 다시 보내 끝까지 감."""
    arm = rig.robot.mock_arm
    assert rig.cyc.start()
    assert rig.pump(lambda: rig.cyc.hands.near, 10)
    arm.time_scale, rig.robot.gripper_s = 1.0, 1.5                   # 그리퍼를 실속도로 (닫는 중에 멈추려고)
    assert rig.pump(lambda: rig.cyc._op == ('cmd', 'gripper', {'width_mm': 0}) and arm.grip < 64, 10)
    k = len(arm.sent)
    rig.cyc.pause('손 감지 — 작업 영역에서 손을 치워 주세요') if how == 'pause' else rig.cyc.stop()
    w = arm.gt
    assert 40 < w < 70 and any('유지' in l for l in rig.logs)       # 측정 폭(닫는 중) 으로 유지, 0·열림 아님
    assert rig.pump(lambda: rig.cyc._pending is None and rig.robot.state == 'READY', 3); rig.pump(lambda: False, 0.3)
    g = rig.sent('gripper', k); i = g.index(('gripper', w))
    assert g[i:] == [('gripper', w)] * (len(g) - i) and abs(arm.grip - w) < 2   # 유지 뒤 닫기·열기 없음, 그 자리
    if how == 'stop': return
    arm.time_scale, rig.robot.gripper_s = 20, 1.5 / 20
    assert rig.pump(lambda: rig.cyc._clear >= 8, 3) and rig.cyc.start()
    assert rig.pump(lambda: rig.cyc.count == 1, 20), rig.logs[-5:]
    assert ('gripper', 0) in rig.sent('gripper', k + len(g))


def test_estop_during_cycle_close_holds_gripper(rig):
    """사이클 ⑤ 그리퍼 닫는 중 비상정지 → 사이클 안전 정지, 그리퍼는 그 폭에서 2 s 동안 2 mm 안 (0 까지 닫히지 않음)."""
    arm = rig.robot.mock_arm; arm.grip_block = None
    assert rig.cyc.start() and rig.pump(lambda: rig.cyc.hands.near, 10)
    arm.time_scale, rig.robot.gripper_s = 1.0, 1.5
    assert rig.pump(lambda: rig.cyc._op == ('cmd', 'gripper', {'width_mm': 0}) and rig.robot.last['gripper_mm'] < 60, 10)
    rig.robot.estop(); assert rig.pump(lambda: rig.cyc.state == 'SAFE_STOP', 2)
    w0 = rig.robot.last['gripper_mm']; ws = []
    rig.pump(lambda: ws.append(rig.robot.last['gripper_mm']) and False, 2.0)
    assert 40 < w0 < 65 and max(abs(w - w0) for w in ws) <= 2, (w0, min(ws))


@pytest.mark.parametrize('block', [False, True])
def test_hand_block_switch(qapp, tmp_path, block):
    """config hand_block: False(안전요원 상주) → 트레이에 손이 계속 보여도 집고 끝까지(손은 기록만), True → 지금처럼 일시정지."""
    rig = Rig(qapp, tmp_path, hand_block=block); rig.tracker.block = block      # CameraWorker._emit 처럼 config 를 따름
    try:
        rig.hand = True                                                         # 처음부터 트레이에 손
        assert rig.cyc.start()
        if block:
            assert not rig.pump(lambda: rig.cyc.state == 'PICK', 1.0)           # 손이 있으면 정지 판정 안 됨 → 안 집음
            rig.hand = False; assert rig.pump(lambda: rig.cyc._watch_hand and any(m[0] == 'pose' and m[2] for m in rig.sent()), 10)
            rig.hand = True; assert rig.pump(lambda: rig.cyc.state == 'PAUSED', 2)
        else:
            assert rig.pump(lambda: rig.cyc.count == 1, 20), (rig.cyc.state, rig.logs[-5:])
            assert ('gripper', 0) in rig.sent() and 'PAUSED' not in rig.states
            assert any('손 감지 정지 꺼짐' in l for l in rig.logs) and any('하강 전 손 확인' in l for l in rig.logs)
    finally:
        rig.close()


@pytest.mark.parametrize('how', ['error', 'loss'])
def test_camera_error_or_loss_during_approach_pauses(qapp, tmp_path, how):
    rig = Rig(qapp, tmp_path, time_scale=2)          # 접근·하강이 영상 끊김 판정(0.5 s)보다 길게
    try:
        assert rig.cyc.start()
        assert rig.pump(lambda: rig.cyc._watch_hand, 10)
        if how == 'error': rig.error = '카메라 오류: test'
        else: rig.feed = False
        assert rig.pump(lambda: rig.cyc.state == 'PAUSED', 2)
        assert any(l.startswith('일시정지: 카메라') for l in rig.logs[-2:])     # 그리퍼가 움직이던 중이면 뒤에 '유지' 줄
    finally:
        rig.close()


def test_pick_outside_tray_box_rejected(qapp, tmp_path):
    r = Rig(qapp, tmp_path, tray_box={'x': [0, 100], 'y': [-50, 50]})
    try:
        assert r.cyc.start()
        assert r.pump(lambda: r.cyc.state == 'IDLE' and r.cyc._gen is None, 10)
        assert '트레이 영역' in r.logs[-1] and not r.sent('pose')
    finally:
        r.close()


def test_continuous_pick_refusal_keeps_waiting(qapp, tmp_path):
    """연속 운전: 집기 거부는 사이클을 끝내지 않음. 팔은 OBSERVE 에서 대기, 같은 큐브로 반복 안 함, 다시 놓으면 이어서 집음."""
    r = Rig(qapp, tmp_path, continuous=True, tray_box={'x': [0, 100], 'y': [-50, 50]})
    try:
        assert r.cyc.start()
        assert r.pump(lambda: any('다음 큐브 대기' in l for l in r.logs), 10), r.logs[-5:]
        assert not r.pump(lambda: r.cyc.state != 'WAIT_OBJECT', 1.0)                 # 끝나지 않고 계속 대기
        assert r.cyc.running and not r.sent('pose') and not r.sent('gripper')
        assert sum('다음 큐브 대기' in l for l in r.logs) == 1 and any('꺼냈다가' in m for m in r.msgs)
        r.store.data['tray_box'] = {'x': [150, 400], 'y': [-200, 200]}             # 이제 집을 수 있는 자리
        r.cube = False; r.pump(lambda: False, 0.2); r.cube = True                   # 꺼냈다가 다시 놓음
        assert r.pump(lambda: r.cyc.count == 1, 20), (r.cyc.state, r.logs[-5:])
        assert r.cyc.running                                                        # 그 뒤에도 계속
    finally:
        r.close()


def test_fingertip_below_table_rejected(qapp, tmp_path):
    r = Rig(qapp, tmp_path, table_z_mm=100.0)
    try:
        assert r.cyc.start()
        assert r.pump(lambda: r.cyc.state == 'IDLE' and r.cyc._gen is None, 10)
        assert '작업대' in r.logs[-1] and not r.sent('pose')
    finally:
        r.close()


def test_check_pick_pure():
    c = MOCK_DEFAULTS; rpy = [-179.9, 0, 0]
    assert check_pick([270, 55, 30], [270, 55, 150.8], rpy, c) is None
    assert '트레이' in check_pick([500, 55, 30], [500, 55, 150.8], rpy, c)
    assert '작업대' in check_pick([270, 55, 0], [270, 55, 138], rpy, c)          # 끝 Z = 2.2 < 5


def test_estop_mid_move_safe_stops(rig):
    assert rig.cyc.start()
    assert rig.pump(lambda: rig.cyc.state == 'MOVE_HOPPER' and rig.robot.state == 'MOVING', 15)
    rig.robot.estop(); k = len(rig.robot.mock_arm.sent)
    assert rig.cyc.state == 'SAFE_STOP'
    rig.pump(lambda: False, 0.6)
    after = rig.robot.mock_arm.sent[k:]
    assert after and {m[0] for m in after} == {'joint', 'gripper'} and len(set(after)) == 2, after[:3]   # 유지 목표(관절 + 그리퍼 폭)만
    assert rig.robot._q.empty() and rig.cyc._pending is None and rig.cyc._gen is None
    assert not rig.cyc.start()                     # 로봇이 READY 가 아니면 재시작 거부


def test_refuse_without_poses_or_calibration(qapp, tmp_path):
    r = Rig(qapp, tmp_path)
    try:
        r.store.data['poses']['HOPPER_DROP'] = None; r.store.data['T_ee_cam'] = None
        n = len(r.robot.mock_arm.sent)
        assert not r.cyc.start() and r.cyc.state == 'IDLE'
        assert 'HOPPER_DROP' in r.logs[-1] and '캘리브레이션' in r.logs[-1]
        r.pump(lambda: False, 0.2); assert len(r.robot.mock_arm.sent) == n
    finally:
        r.close()


def test_restart_from_low_pose_retreats_up_first(rig):
    """파지 높이에서 멈췄다가 다시 시작: 관절 이동으로 바로 OBSERVE 가면 트레이를 쓸 수 있음 → 먼저 MOVE_L 80 mm 위로."""
    low = [-10.9, 101.1, -53.3, -0.1, 47.2, 8.5]                 # 플랜지 z ≈ 148 mm (큐브 파지 높이)
    rig.robot.move_joints(low)
    assert rig.pump(lambda: rig.robot.state == 'READY' and abs(rig.robot.last['joints'][1] - 101.1) < 0.1, 10)
    rig.pump(lambda: False, 0.1); z0 = rig.robot.last['pose'][2]; k = len(rig.robot.mock_arm.sent)
    assert rig.cyc.start()
    assert rig.pump(lambda: rig.cyc.state == 'WAIT_OBJECT' or rig.cyc.state == 'PICK', 15), rig.logs[-3:]
    moves = [m for m in rig.sent(k=k) if m[0] in ('pose', 'joint')]
    first_pose = next(m for m in moves if m[0] == 'pose')
    assert moves.index(first_pose) < next(i for i, m in enumerate(moves) if m[0] == 'joint' and m[1] != tuple(low))
    assert first_pose[2] is True and abs(first_pose[1][2] - (z0 + 80)) < 0.5      # 직선, 곧게 80 mm 위



def test_descent_needs_clean_frames_and_near_field_needs_two(qapp, tmp_path):
    """하강 전 접근 자세에서 손 없는 5 프레임 확인. 하강 중(근거리)에는 큰 덩어리 한 프레임은 무시, 2 프레임 연속이면 일시정지."""
    rig = Rig(qapp, tmp_path, time_scale=1)
    try:
        assert rig.cyc.start()
        assert rig.pump(lambda: rig.cyc._op and rig.cyc._op[0] == 'clear', 20), rig.logs[-5:]
        assert not any(m[0] == 'pose' and m[2] for m in rig.sent())                           # 하강(MOVE_L) 아직 안 보냄
        assert rig.pump(lambda: rig.cyc.hands.near and rig.robot.state == 'MOVING', 5)
        assert any('하강 전 손 확인' in l for l in rig.logs)
        rig.feed = False; now = time.monotonic()
        rig.cyc.on_vision(rig.track(mock_dets(hand=True), now))                       # 한 프레임 튐(깊이 구멍 등)
        rig.cyc.on_vision(rig.track(mock_dets(), now + 0.01))
        assert rig.cyc.state == 'PICK'
        rig.cyc.on_vision(rig.track(mock_dets(hand=True), now + 0.02))
        rig.cyc.on_vision(rig.track(mock_dets(hand=True), now + 0.03))
        assert rig.cyc.state == 'PAUSED' and any('손 판정 (근거리 2프레임)' in l and '120×200' in l for l in rig.logs), rig.logs[-3:]
    finally:
        rig.close()


def test_hand_at_approach_blocks_descent(qapp, tmp_path):
    rig = Rig(qapp, tmp_path, time_scale=1)
    try:
        assert rig.cyc.start()
        assert rig.pump(lambda: rig.cyc._op and rig.cyc._op[0] == 'clear', 20), rig.logs[-5:]
        rig.hand = True
        assert rig.pump(lambda: rig.cyc.state == 'PAUSED', 2)
        rig.pump(lambda: False, 0.3); assert not any(m[0] == 'pose' and m[2] for m in rig.sent())   # 하강 안 함
    finally:
        rig.close()


def test_hopper_line_real_poses():
    """config.json 실기 투입구 자세: 직선 경로 가능, 4구간, 끝은 DROP / TOP(티칭 APPROACH). mock 자세: 불가 → 사유. 끄는 설정."""
    c = dict(copy.deepcopy(MOCK_DEFAULTS), hopper_linear=True); P = dict(c['poses'], **REAL_HOPPER)
    for mx in (60.0, 90.0):                      # 기본값, config.json 값
        c['max_joint_change_deg'] = mx
        why, down, up = hopper_line(P, c)
        assert why is None and len(down) == len(up) == 4
        assert abs(up[-1][2] - 338.0) < 0.1 and abs(down[-1][2] - 210.7) < 0.1
        zs = [p[2] for p in down]; assert zs == sorted(zs, reverse=True) and [p[2] for p in up] == sorted(p[2] for p in up)
    assert '접근 높이' in hopper_line(MOCK_DEFAULTS['poses'], dict(MOCK_DEFAULTS, hopper_linear=True))[0]
    assert 'hopper_linear' in hopper_line(P, dict(c, hopper_linear=False))[0]
    c.pop('hopper_linear'); assert 'hopper_linear' in hopper_line(P, c)[0]          # 기본은 꺼짐


def test_hopper_vertical_line(line_rig):
    """투입구: APPROACH 관절 이동 → 곧게(MOVE_L 4구간) DROP → 그리퍼 열기 → 곧게 TOP → OBSERVE. DROP 관절 목표는 안 보냄."""
    r = line_rig; P = r.store.data['poses']
    why, down, up = hopper_line(P, r.store.data)
    assert why is None and up[-1][2] - down[-1][2] > 90
    assert r.cyc.start()
    assert r.pump(lambda: r.cyc.count == 1, 20), (r.cyc.state, r.logs[-5:])
    assert sum(l.startswith('투입구 직선 경로: ') for l in r.logs) == 1 and not any('직선 경로 불가' in l for l in r.logs)
    seq = after_grasp(r)[2:]                     # 파지 닫기, 곧게 들기 다음
    assert seq == ([('joint', tuple(P['HOPPER_APPROACH']))] + [('pose', tuple(p), True) for p in down] + [('gripper', 70)]
                   + [('pose', tuple(p), True) for p in up] + [('joint', tuple(P['OBSERVE']))]), seq


def test_hopper_fallback_keeps_joint_moves(rig):
    """수직 경로가 안 되는 자세(mock: DROP 이 APPROACH 보다 높고 X 가 작업공간 밖) → 시작 때 로그 한 줄, 예전 관절 이동 그대로."""
    P = rig.store.data['poses']
    assert hopper_line(P, rig.store.data)[0]
    assert rig.cyc.start()
    assert rig.pump(lambda: rig.cyc.count == 1, 20), (rig.cyc.state, rig.logs[-5:])
    assert sum('투입구 직선 경로 불가: ' in l and l.endswith('→ 예전 관절 이동으로 진행') for l in rig.logs) == 1
    seq = after_grasp(rig)[2:]
    assert seq == [('joint', tuple(P['HOPPER_APPROACH'])), ('joint', tuple(P['HOPPER_DROP'])), ('gripper', 70),
                   ('joint', tuple(P['HOPPER_APPROACH'])), ('joint', tuple(P['OBSERVE']))], seq


def test_pause_during_hopper_descent_resumes(line_rig):
    """수직 하강 중 일시정지 → 그 자리 유지, 새 명령 없음. 재개하면 지금 자리에서 같은 직선 목표(DROP)를 다시 보내 완료."""
    r = line_rig; arm = r.robot.mock_arm
    _, down, up = hopper_line(r.store.data['poses'], r.store.data); top, drop = up[-1], down[-1]
    assert r.cyc.start()
    assert r.pump(lambda: r.cyc.state == 'MOVE_HOPPER', 20), r.logs[-5:]
    arm.time_scale = 1.0                                                          # 하강을 실속도로 (도중에 멈추려고)
    assert r.pump(lambda: r.cyc._op and r.cyc._op[1] == 'move_pose' and arm.pose[2] < top[2] - 30, 10)
    r.cyc.pause()
    assert r.pump(lambda: r.cyc._pending is None and r.robot.state == 'READY', 3)
    z = arm.pose[2]; n = len(arm.sent); r.pump(lambda: False, 0.4)
    assert drop[2] + 10 < z < top[2] - 20 and len(arm.sent) == n and abs(arm.pose[2] - z) < 1   # 직선 도중에 멈춰 있음
    arm.time_scale = 20
    assert r.pump(lambda: r.cyc._clear >= 8, 2) and r.cyc.start()
    assert r.pump(lambda: r.cyc.count == 1, 20), (r.cyc.state, r.logs[-5:])
    seq = after_grasp(r)
    tail = [('gripper', 70)] + [('pose', tuple(p), True) for p in up] + [('joint', tuple(r.store.data['poses']['OBSERVE']))]
    assert seq.count(('pose', tuple(drop), True)) >= 1 and seq[-len(tail):] == tail, seq      # 재개 뒤 DROP 까지 가서 열고 곧게 올라옴
