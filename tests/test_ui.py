"""화면 안전 동작: 비상정지는 pressed, 동작 중에는 티칭·캘리브 버튼과 모달 차단 (하드웨어 없음, 워커 미시작)."""
import copy
import numpy as np
import pytest

import ui.operator as O
from robot import MockRobot
from store import Store, MOCK_DEFAULTS
from vision import CameraWorker
from cycle import Cycle
from calib import Calib, pose_to_T
from ui.kiosk import KioskWindow


@pytest.fixture
def win(qapp, tmp_path):
    store = Store(str(tmp_path / 'c.json'), copy.deepcopy(MOCK_DEFAULTS))
    robot = MockRobot(store.data); cam = CameraWorker(store.data, mock=True); cyc = Cycle(robot, store)
    op = O.OperatorWindow(robot, cam, cyc, Calib(store), store, mock=True); kiosk = KioskWindow(robot, cam, cyc)
    yield op, kiosk, robot
    op.robot._closed = True; op.close(); kiosk.close()


def test_estop_buttons_fire_on_press(win):
    op, kiosk, robot = win
    op.estop_btn.pressed.emit(); assert robot.state == 'ESTOP'
    assert robot.estop_reset() and robot.state == 'SAFE_STOP'
    kiosk.estop.pressed.emit(); assert robot.state == 'ESTOP'


def test_kiosk_start_disabled_after_safe_stop(win):
    _, kiosk, robot = win
    robot.state = 'READY'; kiosk.cycle.state = 'IDLE'; kiosk._refresh(); assert kiosk.start.isEnabled()
    kiosk.cycle.state = 'SAFE_STOP'; kiosk._refresh(); assert not kiosk.start.isEnabled()      # 담당자가 운영자 화면에서 정리
    kiosk.cycle.state = 'IDLE'; robot.state = 'ESTOP'; kiosk._refresh(); assert not kiosk.start.isEnabled()


def test_busy_disables_teach_calib_and_modals(win, monkeypatch):
    op, _, robot = win
    called = []
    monkeypatch.setattr(O, 'ask', lambda *a: called.append(a) or True)
    robot.state = 'MOVING'; op.snap = dict(robot.last, connected=True, stale=False); op._refresh()
    for b in op.pose_save + op.cal_btns + list(op.pose_move.values()) + op.manual + op.cjog_btns + \
            [op.cal_reset_btn, op.soft_btn, op.reset_btn]:
        assert not b.isEnabled(), b.text()
    assert op.estop_btn.isEnabled()
    assert not op._ask('x', 'y') and not called          # 동작 중 모달 안 띄움
    robot.state = 'READY'; op._refresh()
    assert all(b.isEnabled() for b in op.pose_save) and op._ask('x', 'y') and called


def test_charuco_card_end_to_end(qapp, tmp_path, monkeypatch):
    """운영자 카드 버튼으로 기준 자세 → 자세 생성 → 자동 수집(확인 창 예) → 계산. 수집 중에는 다른 버튼 잠김."""
    import handeye as HE
    from conftest import wait_until
    store = Store(str(tmp_path / 'c.json'), copy.deepcopy(MOCK_DEFAULTS))
    robot = MockRobot(store.data, time_scale=20); cam = CameraWorker(store.data, mock=True); cyc = Cycle(robot, store)
    op = O.OperatorWindow(robot, cam, cyc, Calib(store), store, mock=True)
    op.he.settle_s, op.he.still_s = 0.02, 0.05
    asked = []; monkeypatch.setattr(O, 'ask', lambda *a: asked.append(a[1]) or True)
    robot.start(); robot.set_can_mode()
    try:
        assert wait_until(qapp, lambda: robot.state == 'READY', 5)
        op._he_base(); op._he_gen()
        assert len(op.he.poses) == HE.N_POSES and op.he_list.count() == HE.N_POSES
        assert all('예측 OK' in op.he_list.item(i).text() for i in range(op.he_list.count()))
        op._he_run()
        assert asked and '팔이 움직입니다' in asked[-1] and op.he.running
        op._refresh()
        assert not any(b.isEnabled() for b in op.he_btns + op.pose_save + op.cal_btns + op.manual) and op.he_stop.isEnabled()
        assert not op.start_btn.isEnabled() and op.estop_btn.isEnabled()
        assert wait_until(qapp, lambda: not op.he.running, 40), op.he.msg
        op._refresh(); assert op.he_btns[3].isEnabled()
        op._he_solve()
        assert op.he.msg.startswith('저장') and '← 선택' in op.he_result.text()
        T, T0 = np.array(store.data['T_ee_cam']), np.array(MOCK_DEFAULTS['T_ee_cam'], float)
        log = open(O.LOG_PATH, encoding='utf-8').read()
        assert '[캘리브] 저장' in log and '[MOCK]' in log and 'T_ee_cam t=' in log      # 앱 로그 파일에 저장 기록
        assert np.linalg.norm(T[:3, 3] - T0[:3, 3]) < 2.0 and np.abs(T[:3, :3] - T0[:3, :3]).max() < 0.01
        op.he_card.grab().save(str(tmp_path / 'charuco_card.png'))
    finally:
        robot._closed = True; robot.stop(); op.close()


def test_wizard_end_to_end_mock(qapp, tmp_path, monkeypatch):
    """마법사: 준비 → 시작 자세 → 자동 수집(보드 + 큐브 view) → 터치 1회 → 자동 계산·저장 → 확인. 재시작해도 진행 유지."""
    import os
    import handeye as HE
    from conftest import wait_until
    store = Store(str(tmp_path / 'c.json'), copy.deepcopy(MOCK_DEFAULTS))
    robot = MockRobot(store.data, time_scale=20); cam = CameraWorker(store.data, mock=True); cyc = Cycle(robot, store)
    op = O.OperatorWindow(robot, cam, cyc, Calib(store), store, mock=True)
    op.wiz.he.settle_s, op.wiz.he.still_s = 0.02, 0.05
    asked = []; monkeypatch.setattr(O, 'ask', lambda *a: asked.append(a[1]) or True)
    B = op.wiz_btn
    robot.start(); robot.set_can_mode(); op.set_page(1)
    try:
        assert wait_until(qapp, lambda: robot.state == 'READY', 5)
        assert wait_until(qapp, lambda: B['prepare'].isEnabled(), 3), op.wiz_rows[0]['checks'].text()
        assert not any(B[k].isEnabled() for k in B if k != 'prepare')                    # 지금 단계 버튼만
        B['prepare'].click(); assert op.wiz.step() == 2
        assert wait_until(qapp, lambda: B['start'].isEnabled(), 3), op.wiz_rows[1]['checks'].text()
        B['start'].click(); assert op.wiz.step() == 3
        assert wait_until(qapp, lambda: B['collect'].isEnabled(), 3)
        B['collect'].click()
        assert asked and '팔이 움직입니다' in asked[-1] and op.wiz.he.running
        op._refresh()
        assert B['stop'].isEnabled() and not B['collect'].isEnabled() and not op.wiz_reset.isEnabled()
        assert not any(b.isEnabled() for b in op.he_btns + op.manual) and op.estop_btn.isEnabled()
        n_ask = len(asked); assert not op._ask('x', 'y') and len(asked) == n_ask             # 움직이는 중 모달 없음
        assert wait_until(qapp, lambda: op.wiz.step() == 4, 60), (op.wiz.msg, op.wiz.d.get('report'))
        assert len(op.wiz.he.samples) >= 10 and len(op.wiz.he.cube_views) >= 3
        op._refresh(); assert B['grip'].isEnabled() and B['touch'].isEnabled()
        done = []; robot.cmd_done.connect(lambda *a: done.append(a))
        B['grip'].click(); assert wait_until(qapp, lambda: done and robot.state == 'READY', 5)   # 그리퍼 닫기 끝 (워커가 받기 전 READY 로 지나가지 않게)
        cube = op.wiz.cube_source.p                                                      # mock 고정 큐브 윗면
        T0 = copy.deepcopy(store.data['T_ee_cam'])
        monkeypatch.setattr(op, '_pose_ok', lambda: list(cube + [10, 0, 135.8]) + [180, 0, 0])  # 10 mm 빗나간 터치
        op._refresh(); B['touch'].click(); op._refresh()
        assert op.wiz.step() == 5 and op.wiz.d['result']['pending'] and store.data['T_ee_cam'] == T0     # 자동 저장 안 함
        assert not B['force'].isHidden() and B['force'].isEnabled() and '보드 t' in op.wiz_rows[4]['checks'].text()
        assert B['recompute'].isEnabled()
        B['redo'].click(); assert op.wiz.step() == 4; op._refresh()
        monkeypatch.setattr(op, '_pose_ok', lambda: list(cube + [0, 0, 135.8]) + [180, 0, 0])   # 손가락 끝을 윗면에 댄 자세
        B['touch'].click()
        assert op.wiz.step() == 6 and op.wiz.d['result']['ok'], op.wiz.d['result']
        op._refresh(); assert '합격 · 예상 오차' in op.wiz_rows[4]['extra'].text()
        T, T0 = np.array(store.data['T_ee_cam']), np.array(MOCK_DEFAULTS['T_ee_cam'], float)
        assert np.linalg.norm(T[:3, 3] - T0[:3, 3]) < 2.0
        monkeypatch.undo(); monkeypatch.setattr(O, 'ask', lambda *a: True)
        assert wait_until(qapp, lambda: robot.state == 'READY', 5)           # 그리퍼 닫기 끝
        op._refresh(); B['verify'].click()                                    # 시작 자세: 수집 평균과 거의 같아 '참고'
        assert op.wiz.d['check']['verdict'] == '참고' and op.wiz.d['check']['ok'] is None, op.wiz.msg
        R_mean = op.wiz.board_ref(np.eye(4))[1]
        sens = lambda p: np.linalg.svd(pose_to_T(p)[:3, :3] - R_mean, compute_uv=False)[0]
        far = max([p['pose'] for p in op.wiz.he.poses if p['status'] == 'ok' and p.get('cube')], key=sens)
        robot.move_pose(far[:3], far[3:], tool_down=False)                    # 수집 때 갔던, 큐브도 보이는 자세
        assert wait_until(qapp, lambda: robot.state == 'READY' and np.linalg.norm(np.subtract(robot.last['pose'][:3], far[:3])) < 1, 20)
        assert wait_until(qapp, lambda: np.abs(np.subtract(op.snap['pose'], far)).max() < 0.5, 5)        # 화면 피드백도 도착
        op._refresh(); B['verify'].click()
        assert op.wiz.d['check']['verdict'] == ('일치' if sens(far) >= HE.WIZ_SENS_MIN else '참고'), op.wiz.msg
        op._refresh(); B['cube2'].click(); assert op.wiz.d['view2'] and not op.wiz.d['view2']['odd'], op.wiz.msg
        monkeypatch.setattr(op, '_pose_ok', lambda: list(cube + [0, 0, 135.8]) + [180, 0, 0])       # ⑥ 합격 기준: 두 번째 터치
        op._refresh(); B['touch2'].click(); assert op.wiz.d['check2']['ok'], op.wiz.msg
        op._refresh(); assert '합격' in op.wiz_rows[5]['checks'].text() and '두 번째 터치 합격' in op.wiz_chip.text()
        log = open(O.LOG_PATH, encoding='utf-8').read()
        assert '[마법사] 합격' in log and '[마법사] [보드 확인]' in log and '[마법사] 확인 필요' in log and '[두 번째 터치] 합격' in log
        out = os.environ.get('SCREENSHOT_DIR') or str(tmp_path)
        op.setStyleSheet(open(os.path.join(os.path.dirname(O.__file__), 'theme.qss')).read()); op.resize(1440, 900)
        qapp.processEvents(); op.wiz_card.grab().save(os.path.join(out, 'operator_2c_wizard.png'))      # 화면과 같은 테마
        again = HE.Wizard(robot, Store(str(tmp_path / 'c.json'), copy.deepcopy(MOCK_DEFAULTS)), None, op.wiz.cube_source)
        assert again.step() == 6 and len(again.he.samples) == len(op.wiz.he.samples)               # 재시작해도 유지
        op.wiz_reset.click(); assert op.wiz.step() == 1 and not store.data['wizard']
    finally:
        robot._closed = True; robot.stop(); op.close()


def test_hold_to_jog_buttons(qapp, tmp_path):
    """[연속] 조그: 누르는 동안만 이동, 뗌·페이지 이동·버튼 벗어남·두 번째 버튼이면 바로 유지."""
    import time
    from PySide6.QtCore import Qt, QEvent
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from conftest import wait_until
    store = Store(str(tmp_path / 'c.json'), copy.deepcopy(MOCK_DEFAULTS))
    robot = MockRobot(store.data, time_scale=1); cam = CameraWorker(store.data, mock=True); cyc = Cycle(robot, store)
    op = O.OperatorWindow(robot, cam, cyc, Calib(store), store, mock=True)
    robot.start(); robot.set_can_mode()
    j5 = lambda: robot.last['joints'][4]
    idle = lambda: robot.state == 'READY'
    try:
        assert wait_until(qapp, idle, 5)
        op._refresh(); op.jog_mode['cont'].click()
        assert op._jog_boxes['step'][0].isHidden() and not op._jog_boxes['cont'][0].isHidden()
        plus5, plus4 = op.cjog_btns[9], op.cjog_btns[7]                         # J5 +, J4 +
        q0 = j5(); QTest.mousePress(plus5, Qt.LeftButton)
        assert wait_until(qapp, lambda: robot.state == 'MOVING', 1)
        wait_until(qapp, lambda: False, 0.4); op._refresh()
        assert plus5.isEnabled() and plus5.isDown() and j5() - q0 > 2              # 움직이는 중에도 누른 버튼은 켜져 있음
        QTest.mouseRelease(plus5, Qt.LeftButton); t = time.monotonic()
        assert wait_until(qapp, idle, 0.5) and time.monotonic() - t < 0.3
        q1 = j5(); wait_until(qapp, lambda: False, 0.2); assert abs(j5() - q1) < 0.05
        for stop in (lambda: op.set_page(1), lambda: QApplication.sendEvent(plus5, QEvent(QEvent.Leave)),
                     lambda: QTest.mousePress(plus4, Qt.LeftButton)):
            if op.stack.currentIndex() != 0: op.set_page(0)
            op._refresh(); QTest.mousePress(plus5, Qt.LeftButton)
            assert wait_until(qapp, lambda: robot.state == 'MOVING', 1)
            q4 = robot.last['joints'][3]; stop()
            assert wait_until(qapp, idle, 0.5) and op._cjog is None
            QTest.mouseRelease(plus5, Qt.LeftButton); QTest.mouseRelease(plus4, Qt.LeftButton)
            wait_until(qapp, lambda: False, 0.1); assert abs(robot.last['joints'][3] - q4) < 0.05 and idle()   # J4 는 안 움직임
        QTest.mousePress(plus5, Qt.LeftButton); op._refresh()       # 누르는 동안: 사이클 시작·마법사 버튼(_busy)·모달 막힘
        assert not op.start_btn.isEnabled() and op._busy() and not op._ask('x', 'y')
        assert not any(b.isEnabled() for k, b in op.wiz_btn.items() if k != 'stop')
        QTest.mouseRelease(plus5, Qt.LeftButton); assert wait_until(qapp, idle, 0.5)
        op._refresh(); assert op.start_btn.isEnabled()
        op.jog_mode['step'].click(); assert not op._jog_boxes['step'][0].isHidden() and op._jog_boxes['cont'][0].isHidden()
    finally:
        robot._closed = True; robot.stop(); op.close()


def test_kiosk_start_needs_operator_confirm_once_per_session(win, monkeypatch):
    """README 운영 조건: 체험 화면 [시작] 은 세션마다 한 번 '가드 설치·운영자 비상정지 위치 확인' 체크 뒤에만.
    확인 창은 카메라 카드만 덮고(모달 아님) 비상정지·안전정지면 닫힘."""
    _, kiosk, robot = win
    started = []; monkeypatch.setattr(kiosk.cycle, 'start', lambda: started.append(1) or True)
    robot.state = 'READY'; kiosk.cycle.state = 'IDLE'; kiosk._refresh()
    kiosk.start.click(); assert not started and not kiosk.scrim.isHidden() and not kiosk.dlg_start.isEnabled()
    assert kiosk.confirm.text() == '가드 설치·운영자 비상정지 위치 확인' and kiosk.estop.isEnabled()
    kiosk.dlg_start.click(); assert not started
    robot.state = 'ESTOP'; kiosk._refresh(); assert kiosk.scrim.isHidden()          # 비상정지면 확인 창 닫힘
    robot.state = 'READY'; kiosk._refresh(); kiosk.start.click(); assert not kiosk.confirm.isChecked()
    kiosk.confirm.setChecked(True); assert kiosk.dlg_start.isEnabled()
    kiosk.dlg_start.click(); assert started == [1] and kiosk.scrim.isHidden()
    kiosk.start.click(); assert started == [1, 1] and kiosk.scrim.isHidden()         # 같은 세션은 다시 안 물음


def test_hand_block_toggle_asks_persists_and_shows(win, monkeypatch):
    """[손 감지 정지 사용] 끄기: 한 번 묻고(안전요원), 저장·시각 로그, 상태 줄 주황 칩, 체험 화면 주황 줄. 켜기는 묻지 않음."""
    import json
    op, kiosk, robot = win
    asked = []; answer = [False]
    monkeypatch.setattr(O, 'ask', lambda *a: asked.append(a[2]) or answer[0])
    op._refresh(); assert op.hand_cb.isChecked() and op.hand_chip.isHidden()
    op.hand_cb.setChecked(False)                                             # 거절 → 그대로 켜짐
    assert len(asked) == 1 and '안전요원이 비상정지 옆에 있을 때만 끄세요' in asked[0]
    assert op.hand_cb.isChecked() and op.store.data['hand_block'] is True
    answer[0] = True; op.hand_cb.setChecked(False)
    assert len(asked) == 2 and op.store.data['hand_block'] is False
    assert json.load(open(op.store.path))['hand_block'] is False and '손 감지 정지 끔' in op.log_view.toPlainText()
    op._refresh(); kiosk._refresh()
    assert not op.hand_chip.isHidden() and op.hand_chip.text() == '손 감지 꺼짐' and not kiosk.hand_off.isHidden()
    op.hand_cb.setChecked(True); assert len(asked) == 2 and op.store.data['hand_block'] is True      # 켜기는 안 물음
    op._refresh(); kiosk._refresh(); assert op.hand_chip.isHidden() and kiosk.hand_off.isHidden()


def test_continuous_toggle_persists_and_refused_while_running(win):
    import json
    op, kiosk, robot = win
    op._refresh(); assert not op.cont_cb.isChecked() and op.store.data['continuous'] is False
    op.cont_cb.setChecked(True)
    assert op.store.data['continuous'] is True and json.load(open(op.store.path))['continuous'] is True
    assert '연속 운전 켬' in op.log_view.toPlainText()
    op.cycle.state = 'PAUSED'                                          # 사이클 중(running) → 못 바꿈, 그대로
    op.cont_cb.setChecked(False); assert op.cont_cb.isChecked() and op.store.data['continuous'] is True
    op._refresh(); assert not op.cont_cb.isEnabled()
    op.cycle.state = 'IDLE'; op._refresh(); assert op.cont_cb.isEnabled()
    op.cont_cb.setChecked(False); assert op.store.data['continuous'] is False
