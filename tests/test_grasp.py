"""단일 파지 시험 (grasp.GraspRunner — tools/grasp_test.py 와 운영자 카드가 같이 씀). MockRobot·합성 검출, 하드웨어 없음."""
import copy, time
import pytest

import ui.operator as O
from robot import MockRobot, fresh
from store import Store, MOCK_DEFAULTS
from vision import StabilityTracker, CameraWorker, mock_dets
from cycle import Cycle
from calib import Calib
from grasp import GraspRunner
from conftest import wait_until


class Bench:
    """러너 + MockRobot, 영상은 합성 검출을 직접 넣음 (hand / feed 로 손·영상 끊김)."""

    def __init__(self, qapp, tmp_path):
        self.app = qapp; self.store = Store(str(tmp_path / 'c.json'), copy.deepcopy(MOCK_DEFAULTS))
        self.robot = MockRobot(self.store.data, time_scale=20); self.g = GraspRunner(self.robot, self.store.data)
        self.tracker = StabilityTracker(self.store.data['tray_roi'], 8, 3.0)
        self.hand, self.feed, self._t, self.logs = False, True, 0.0, []
        self.g.log.connect(self.logs.append); self.robot.start()

    def pump(self, cond, timeout=10.0):
        def step():
            now = time.monotonic()
            if self.feed and now - self._t > 0.02:
                self._t = now; d = mock_dets(True, self.hand, now)
                self.g.on_vision(dict(self.tracker.update(d, now), dets=d, t=now))
            return cond()
        return wait_until(self.app, step, timeout)

    def run_to(self, last):
        """1..last 단계를 차례로 실행 (각 단계 OK)."""
        for n in range(self.g.n, last + 1):
            assert self.pump(lambda: self.g.why_not() is None, 5), (n, self.g.why_not())
            assert self.g.next() and self.pump(lambda: not self.g.busy, 10), n
            assert self.g.res[n]['ok'], (n, self.g.res[n])

    def close(self):
        self.robot.stop()


@pytest.fixture
def bench(qapp, tmp_path):
    b = Bench(qapp, tmp_path); yield b; b.close()


def test_runner_one_step_per_next_and_gating(bench):
    g = bench.g
    bench.run_to(3)
    assert g.n == 4 and g.plan and len(g.plan['qa']) == 6 and any('예상 관절(IK)' in l for l in g.res[3]['lines'])
    g.res[3]['ok'] = False; assert g.why_not() == '이전 단계가 OK 아님' and not g.next(); g.res[3]['ok'] = True
    bench.run_to(9)
    assert g.grip_ok and g.n == 10 and g.why_not().startswith('끝') and any(l.startswith('결과: 파지 OK') for l in bench.logs)
    assert any('하강 전 손 확인: 5프레임' in l for l in bench.logs)
    assert bench.robot.mock_arm.speed == 10                              # 속도 10% 고정 (마지막 MOVE_L)


def test_runner_hand_before_descent_trips_holds_and_needs_reset(bench):
    g, r = bench.g, bench.robot
    bench.run_to(5)
    bench.hand = True
    assert g.next() and bench.pump(lambda: g.tripped, 3)               # ⑥ 하강 전 손 → 하강 안 함
    assert g.tripped == '손 감지' and r.state == 'SAFE_STOP' and g.res[6]['ok'] is False
    assert not any(m[0] == 'pose' and m[1][2] < g.plan['approach'][2] - 1 for m in r.mock_arm.sent)
    bench.hand = False
    assert not g.next() and '처음부터' in g.why_not()
    g.reset(); assert g.n == 1 and not g.active and g.tripped is None


def test_runner_trip_during_close_holds_gripper(bench):
    """⑦ 닫는 중 손 감지 → 비상 유지 + 그리퍼 지금 폭 유지 (열지 않음 — 큐브를 떨어뜨리지 않게)."""
    g, arm = bench.g, bench.robot.mock_arm
    bench.run_to(6)
    arm.time_scale, bench.robot.gripper_s = 1.0, 1.5                    # 그리퍼를 실속도로
    assert g.next() and bench.pump(lambda: arm.grip < 64, 5)
    k = len(arm.sent); bench.hand = True
    assert bench.pump(lambda: g.tripped, 2); w = arm.gt
    assert bench.robot.state == 'SAFE_STOP' and 40 < w < 70 and any('그리퍼 지금 폭' in l for l in bench.logs)
    bench.hand = False; bench.pump(lambda: False, 0.3)
    s = [m for m in arm.sent[k:] if m[0] == 'gripper']; i = s.index(('gripper', w))
    assert s[i:] == [('gripper', w)] * (len(s) - i) and abs(arm.grip - w) < 2


def test_runner_camera_loss_during_move_trips(bench):
    g = bench.g
    bench.run_to(4)
    bench.robot.mock_arm.time_scale = 1.0                                # 이동이 영상 끊김 판정(0.5 s) 보다 길게
    assert g.next(); bench.feed = False
    assert bench.pump(lambda: g.tripped, 3) and g.tripped == '카메라 영상 끊김' and bench.robot.state == 'SAFE_STOP'


def test_grasp_card_end_to_end_mock(qapp, tmp_path, monkeypatch):
    """운영자 [단일 파지 시험] 카드: [다음 단계] 한 번 = 한 단계, 진행 중에는 사이클·마법사·조그·모달 잠김,
    ⑤ 뒤 눈 확인 강조, 끝 결과 줄 로그, [처음부터], [유지 후 중단] = 유지 + 1단계."""
    store = Store(str(tmp_path / 'c.json'), copy.deepcopy(MOCK_DEFAULTS))
    robot = MockRobot(store.data, time_scale=20); cam = CameraWorker(store.data, mock=True); cyc = Cycle(robot, store)
    op = O.OperatorWindow(robot, cam, cyc, Calib(store), store, mock=True); G = op.grasp
    asked = []; monkeypatch.setattr(O, 'ask', lambda *a: asked.append(a) or True)
    robot.start(); cam.start()
    try:
        assert wait_until(qapp, lambda: fresh(robot.last), 5)
        op._refresh(); assert op.gr_next.isEnabled() and not op.gr_abort.isEnabled()
        for n in range(1, 10):
            assert wait_until(qapp, lambda: (op._refresh(), op.gr_next.isEnabled())[1], 15), (n, op.gr_why.text())
            op.gr_next.click(); op._refresh()
            if n in (2, 3, 4, 5, 6, 7, 8): assert G.busy and not op.gr_next.isEnabled() and not op.gr_reset.isEnabled()
            assert wait_until(qapp, lambda: not G.busy, 20) and G.res[n]['ok'], (n, G.res[n])
            op._refresh()
            assert op.gr_rows[n - 1][0].property('stile') == 'done' and 'OK' in op.gr_rows[n - 1][1].text()
            if n < 9:                                                       # 시작 뒤: 다른 동작·모달 잠김
                assert not op.start_btn.isEnabled() and not op.kiosk_btn.isEnabled()
                assert not any(b.isEnabled() for b in op.manual + op.cjog_btns + list(op.wiz_btn.values()))
                assert not op._ask('x', 'y') and not asked
            assert op.gr_eye.isHidden() != (n == 5)                          # ⑤ 끝 → 눈 확인 강조
        log = op.log_view.toPlainText()
        assert '파지 시험 [9/9]' in log and '파지 시험: 결과: 파지 OK' in log and '예상 관절(IK)' in log
        assert G.n == 10 and not G.active and op.start_btn.isEnabled() and '파지 OK' in op.gr_chip.text()
        op.gr_reset.click(); op._refresh(); assert G.n == 1 and op.gr_next.isEnabled()
        cyc.start(); op._refresh(); assert not op.gr_next.isEnabled() and '사이클' in op.gr_why.text()   # 사이클 중 잠김
        cyc.stop(); assert wait_until(qapp, lambda: robot.state == 'READY', 5)
        op._cjog = (0, 1, op.cjog_btns[0]); op._refresh(); assert not op.gr_next.isEnabled(); op._cjog = None
        # [유지 후 중단]: 이동 중에 누르면 유지(안전정지) + 1단계로
        for _ in range(4):
            assert wait_until(qapp, lambda: (op._refresh(), op.gr_next.isEnabled())[1], 15); op.gr_next.click()
            assert wait_until(qapp, lambda: not G.busy, 20)
        robot.mock_arm.time_scale = 1.0
        op._refresh(); op.gr_next.click(); assert G.busy and robot.state in ('READY', 'MOVING')
        op._refresh(); assert op.gr_abort.isEnabled(); op.gr_abort.click()
        assert G.n == 1 and not G.active and robot.state == 'SAFE_STOP' and '운영자 [유지 후 중단]' in op.log_view.toPlainText()
    finally:
        cam.stop(); robot._closed = True; robot.stop(); op.close()


def test_grasp_card_estop_during_close_holds_gripper(qapp, tmp_path):
    """카드 ⑦ 그리퍼 닫는 중 [비상정지] → ⑦ NG, 그리퍼는 그 폭에서 2 s 동안 2 mm 안."""
    store = Store(str(tmp_path / 'c.json'), copy.deepcopy(MOCK_DEFAULTS))
    robot = MockRobot(store.data, time_scale=20); cam = CameraWorker(store.data, mock=True); cyc = Cycle(robot, store)
    op = O.OperatorWindow(robot, cam, cyc, Calib(store), store, mock=True); G = op.grasp
    robot.start(); cam.start()
    try:
        assert wait_until(qapp, lambda: fresh(robot.last), 5)
        for n in range(1, 7):
            assert wait_until(qapp, lambda: (op._refresh(), op.gr_next.isEnabled())[1], 15), (n, op.gr_why.text())
            op.gr_next.click(); assert wait_until(qapp, lambda: not G.busy, 20) and G.res[n]['ok'], (n, G.res[n])
        robot.mock_arm.grip_block = None; robot.mock_arm.time_scale, robot.gripper_s = 1.0, 1.5
        op._refresh(); op.gr_next.click(); assert wait_until(qapp, lambda: robot.last['gripper_mm'] < 60, 5)
        op.estop_btn.pressed.emit(); assert robot.state == 'ESTOP'
        assert wait_until(qapp, lambda: G.res[7]['ok'] is False, 3)
        w0 = robot.last['gripper_mm']; ws = []
        wait_until(qapp, lambda: ws.append(robot.last['gripper_mm']) and False, 2.0)
        assert 40 < w0 < 65 and max(abs(w - w0) for w in ws) <= 2, (w0, min(ws))
    finally:
        cam.stop(); robot._closed = True; robot.stop(); op.close()


def test_runner_hand_block_off_runs_through_with_hand(qapp, tmp_path):
    """hand_block=False: 손이 보여도 ③ 정지 큐브·⑥ 하강 전 확인·근거리 감시가 막지 않음 (기록만). 카메라 끊김 정지는 그대로."""
    for lose_camera in (False, True):
        b = Bench(qapp, tmp_path)
        try:
            b.store.data['hand_block'] = False; b.tracker.block = False; b.hand = True
            if not lose_camera:
                b.run_to(9)
                assert b.g.grip_ok and b.g.tripped is None and any('손 감지 정지 꺼짐' in l for l in b.logs)
            else:
                b.run_to(4); b.robot.mock_arm.time_scale = 1.0
                assert b.g.next(); b.feed = False
                assert b.pump(lambda: b.g.tripped, 3) and b.g.tripped == '카메라 영상 끊김'
        finally:
            b.close()
