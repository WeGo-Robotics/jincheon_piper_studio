"""체험 화면: 시작이 꺼져 있으면 이유를 보여 줌."""
import os; os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from types import SimpleNamespace
from ui.kiosk import KioskWindow


def test_why_off_reasons():
    k = SimpleNamespace(robot=SimpleNamespace(state='SAFE_STOP', last={'connected': False}))
    why = lambda st: KioskWindow._why_off(k, st)
    assert '연결 없음' in why('IDLE')
    k.robot.last['connected'] = True
    assert 'CAN 모드 전환' in why('IDLE')
    k.robot.state = 'ESTOP'; assert '비상정지' in why('IDLE')
    assert '안전정지' in why('SAFE_STOP')
    assert why('WAIT_OBJECT') == ''
