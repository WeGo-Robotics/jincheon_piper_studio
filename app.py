"""Jincheon Arm Studio — PiPER 큐브 픽 앤 플레이스.

  python3 app.py                 실기 (can0, RealSense)
  python3 app.py --mock          로봇·카메라 없이 (config.mock.json)
  python3 app.py --kiosk         체험 화면으로 시작 (Ctrl+Shift+O → 운영자 화면)
  python3 app.py --mock --screenshot screenshots   화면 PNG 저장 후 종료
"""
import argparse, atexit, os, signal, sys, time
from PySide6.QtCore import QTimer
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QApplication

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from store import Store, CONFIG, MOCK_CONFIG, DEFAULTS, MOCK_DEFAULTS
from robot import RobotWorker, MockRobot
from vision import CameraWorker
from cycle import Cycle
from calib import Calib
from ui.operator import OperatorWindow
from ui.kiosk import KioskWindow


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mock', action='store_true', help='로봇·카메라 없이 실행')
    ap.add_argument('--kiosk', action='store_true', help='체험 화면으로 시작')
    ap.add_argument('--screenshot', metavar='DIR', help='약 2초 뒤 화면을 PNG 로 저장하고 종료')
    a = ap.parse_args()

    app = QApplication(sys.argv[:1])
    app.setFont(QFont('Noto Sans CJK KR', 10))
    with open(os.path.join(HERE, 'ui', 'theme.qss')) as f:
        app.setStyleSheet(f.read())

    store = Store(MOCK_CONFIG, MOCK_DEFAULTS) if a.mock else Store(CONFIG, DEFAULTS)
    robot = MockRobot(store.data) if a.mock else RobotWorker(store.data)
    camera = CameraWorker(store.data, mock=a.mock)
    cycle = Cycle(robot, store); calib = Calib(store)
    camera.result.connect(cycle.on_vision); camera.result.connect(calib.on_vision)

    op = OperatorWindow(robot, camera, cycle, calib, store, mock=a.mock)
    kiosk = KioskWindow(robot, camera, cycle)
    op.open_kiosk.connect(lambda: (kiosk.show(), op.hide()))
    kiosk.back_to_operator.connect(lambda: (kiosk.hide(), op.show()))

    def shutdown():
        robot.emergency_hold('프로그램 종료'); cycle.stop(); robot.stop(); camera.stop()
    app.aboutToQuit.connect(shutdown)
    atexit.register(lambda: robot.emergency_hold('프로세스 종료'))      # stop() 뒤면 아무것도 안 함

    def on_exception(t, v, tb):        # 처리 안 된 예외: 기록하고 팔은 현재 위치 유지
        sys.__excepthook__(t, v, tb); robot.emergency_hold(f'프로그램 예외 {t.__name__}')
    sys.excepthook = on_exception
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: app.quit())
    beat = QTimer(app); beat.timeout.connect(robot.heartbeat); beat.start(100)   # 화면이 멈추면 동작 중 로봇이 유지·정지

    robot.start(); camera.start()
    if a.mock: robot.set_can_mode()      # mock 만 자동. 실기는 운영자가 [CAN 모드 전환]
    if a.screenshot:
        # 대기 상태(버튼 활성)에서 대시보드·비전·티칭 → 단일 파지 시험 ①~⑤ → 사이클 시작 → 자동 운전·체험 화면
        t0 = []
        def grasp_demo():
            G = op.grasp; t0[:] = t0 or [time.monotonic()]
            if G.n >= 6 or G.tripped or time.monotonic() - t0[0] > 40:     # ⑤ 끝: 눈 확인 강조가 보이는 화면
                shoot_grasp(app, op, a.screenshot); G.reset()
                robot.move_joints(store.data['poses']['OBSERVE']); t0[0] = time.monotonic(); return back_then_cycle()
            if not G.busy and G.why_not() is None: op._grasp_next()
            QTimer.singleShot(100, grasp_demo)
        def back_then_cycle():           # 관찰 자세로 돌아간 뒤 사이클 시작 (접근 높이에서 바로 시작하면 사이클이 위로 빠지기를 거부)
            off = max(abs(x - y) for x, y in zip(robot.last['joints'], store.data['poses']['OBSERVE']))
            if (off > 1 or robot.state != 'READY') and time.monotonic() - t0[0] < 20:
                return QTimer.singleShot(100, back_then_cycle)
            cycle.start(); QTimer.singleShot(2000, lambda: shoot(app, op, kiosk, a.screenshot))
        QTimer.singleShot(1800, lambda: (shoot_idle(app, op, a.screenshot), grasp_demo()))
        op.show()
    elif a.kiosk:
        kiosk.show()
    else:
        op.show()
    sys.exit(app.exec())


PAGES = ['dashboard', 'vision', 'teach', 'auto']


def save(w, out, name):
    path = os.path.join(out, name); w.grab().save(path); print('저장', path)


def shoot_idle(app, op, out):
    os.makedirs(out, exist_ok=True)
    if op.mock: op._he_base(); op._he_gen()       # ChArUco 카드: mock 합성 보드로 기준 자세 + 자세 목록까지
    for i in range(3):
        op.set_page(i); app.processEvents(); save(op, out, f'operator_{i+1}_{PAGES[i]}.png')
        if i == 1: save(op.he_card, out, 'operator_2b_charuco.png'); save(op.wiz_card, out, 'operator_2c_wizard.png')


def shoot_grasp(app, op, out):
    op.set_page(3); op._refresh(); app.processEvents(); save(op.grasp_card, out, 'operator_4b_grasp.png')


def shoot(app, op, kiosk, out):
    op.set_page(3); app.processEvents(); save(op, out, 'operator_4_auto.png')
    kiosk.show()
    for w, h, name in ((960, 600, 'kiosk_960x600.png'), (1600, 900, 'kiosk.png'), (1920, 1080, 'kiosk_1920x1080.png')):
        kiosk.resize(w, h); app.processEvents(); save(kiosk, out, name)
    app.quit()


if __name__ == '__main__':
    main()
