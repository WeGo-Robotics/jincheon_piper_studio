import os, sys, time
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from PySide6.QtWidgets import QApplication


@pytest.fixture(scope='session')
def qapp():
    return QApplication.instance() or QApplication([])


def wait_until(app, cond, timeout=5.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        app.processEvents()
        if cond(): return True
        time.sleep(0.002)
    app.processEvents()
    return cond()


# 시험 공통 설정 (config.json 값과 무관하게)
#  - mock 자세: 실제 PiPER 기구학 기준(robot.MOCK_POSES). store.MOCK_DEFAULTS 의 자세는 예전 가짜 기구학용이라 바꿔 끼움
#  - ChArUco 보드: 30 mm 로 고정 (config.json charuco_square_mm 는 실기 인쇄 실측값)
import copy
import store, robot, handeye
store.MOCK_DEFAULTS['poses'] = copy.deepcopy(robot.MOCK_POSES)
store.MOCK_DEFAULTS['approach_mm'] = 45      # config.json 과 같은 접근 높이 (80 mm 는 J5 한계)
handeye.set_board(30.0)

# 앱 로그 파일: 시험 중에는 ~/.cache 대신 임시 파일
import tempfile
import ui.operator
ui.operator.LOG_PATH = os.path.join(tempfile.mkdtemp(prefix='jincheon_test_'), 'jincheon_studio.log')

# 손 판정 진단 영상: 시험 중에는 ~/.cache 대신 임시 폴더
import vision
vision.HAND_DIR = tempfile.mkdtemp(prefix='jincheon_hand_test_')
