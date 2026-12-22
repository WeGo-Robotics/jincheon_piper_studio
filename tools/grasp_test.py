#!/usr/bin/env python3
"""단계별 1회 파지 시험 — 실기에서 사람이 Enter 로 한 단계씩 진행합니다.

  python3 tools/grasp_test.py                       실기 (can0 + RealSense, T_ee_cam.json 필요)
  python3 tools/grasp_test.py --calib 경로.json      다른 캘리브 파일 ({"T_ee_cam_mm": 4x4})
  python3 tools/grasp_test.py --mock --yes          로봇·카메라 없이 끝까지 자동 진행 (--yes 는 mock 전용)

시작 전: 팔을 큐브가 보이는 관찰 자세에 두고, 손은 비상정지 근처에.
각 단계에서 Enter = 실행, q = 현재 위치 유지(hold) 후 종료, Ctrl+C = 같음.
속도는 10% 고정. robot.RobotWorker 의 안전 검사(관절 한계, 작업공간, 손가락 끝 ≥ 작업대+5 mm, 손목 뒤집힘,
피드백 끊김·오류 시 정지)를 그대로 쓰고, 접근~상승 동안 손 감지·카메라 오류/끊김이면 유지 후 종료합니다.
손 감지는 vision.HandWatch: 손가락 마스크 안 덩어리 제외, 하강 직전 손 없는 5 프레임 확인, 접근 높이 아래는 큰 덩어리
2 프레임 연속일 때만. 손으로 판정한 덩어리는 출력하고 영상을 ~/.cache/jincheon_hand_<시각>.png 로 저장합니다.
단계 내용·검사는 grasp.GraspRunner — 운영자 화면 [자동 운전 → 단일 파지 시험] 카드와 같은 구현입니다.
"""
import argparse, json, os, queue, sys, threading, time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

import numpy as np
from PySide6.QtCore import QCoreApplication

from store import Store, CONFIG, MOCK_CONFIG, DEFAULTS, MOCK_DEFAULTS
from robot import RobotWorker, MockRobot
from vision import CameraWorker
from grasp import GraspRunner, SPEED, CHECK_EYE

DEFAULT_CALIB = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'T_ee_cam.json')   # handeye.OUT_PATH 와 같은 파일


class Quit(Exception):
    pass


class GraspTest:
    """터미널 앞단: 단계 내용·검사는 grasp.GraspRunner (운영자 화면 [단일 파지 시험] 과 같은 구현)."""

    def __init__(self, mock, T_ec, yes):
        self.mock, self.yes = mock, yes
        base = Store(MOCK_CONFIG, MOCK_DEFAULTS) if mock else Store(CONFIG, DEFAULTS)   # 읽기만 함(저장 안 함)
        self.cfg = dict(base.data, speed=SPEED, T_ee_cam=T_ec)
        self.robot = MockRobot(self.cfg, time_scale=4) if mock else RobotWorker(self.cfg)
        self.camera = CameraWorker(self.cfg, mock=mock)
        self.runner = GraspRunner(self.robot, self.cfg)
        self.robot.log.connect(lambda m: print('   ', m))
        self.runner.log.connect(lambda m: print('   ', m))
        self.camera.result.connect(self.runner.on_vision)
        self._lines = queue.Queue()

    def pump(self, cond):
        """이벤트 처리(카메라·로봇 결과, 50 ms 감시 타이머)를 돌리며 cond() 까지 기다림. Enter 대기 중에도 손 감시는 돎."""
        app = QCoreApplication.instance()
        while not cond():
            app.processEvents(); time.sleep(0.005)
            if self.runner.tripped: raise Quit(f'안전 정지: {self.runner.tripped}')

    def gate(self, n):
        print(f'\n[{n}/9] {self.runner.title(n)}')
        if n == 6: print(f'    {CHECK_EYE}')
        if self.yes:
            print('    (자동 Enter)'); return
        if not hasattr(self, '_reader'):
            self._reader = threading.Thread(target=lambda: [self._lines.put(l) for l in sys.stdin], daemon=True)
            self._reader.start()
        print('    Enter = 실행, q = 유지 후 종료 > ', end='', flush=True)
        self.pump(lambda: not self._lines.empty())
        if self._lines.get().strip().lower() == 'q': raise Quit('사용자 종료')

    def run(self):
        R = self.runner
        for n in range(1, 10):
            self.gate(n)
            if not R.next(): raise Quit(R.why_not())
            self.pump(lambda: not R.busy)
            res = R.res[n]
            if not res['ok']: raise Quit(res['lines'][-1])
        return bool(R.grip_ok)


def load_T(path):
    if not os.path.exists(path):
        sys.exit(f'캘리브 파일 없음: {path}\n먼저 calib.py solve 로 T_ee_cam.json 을 만드세요.')
    T = np.asarray(json.load(open(path))['T_ee_cam_mm'], float)
    if T.shape != (4, 4): sys.exit(f'{path}: T_ee_cam_mm 는 4x4 여야 합니다')
    return T.tolist()


def main():
    ap = argparse.ArgumentParser(description='단계별 1회 파지 시험')
    ap.add_argument('--mock', action='store_true', help='로봇·카메라 없이')
    ap.add_argument('--yes', action='store_true', help='Enter 자동 (mock 전용)')
    ap.add_argument('--calib', help=f'T_ee_cam 파일 (기본 {DEFAULT_CALIB}, mock 은 mock 값)')
    a = ap.parse_args()
    if a.yes and not a.mock: ap.error('--yes 는 --mock 에서만 쓸 수 있습니다')
    T = load_T(a.calib or DEFAULT_CALIB) if (a.calib or not a.mock) else MOCK_DEFAULTS['T_ee_cam']
    if a.calib is None and not a.mock: print(f'캘리브: {DEFAULT_CALIB}')

    app = QCoreApplication(sys.argv[:1])
    t = GraspTest(a.mock, T, a.yes)
    t.robot.start(); t.camera.start()
    code = 1
    try:
        ok = t.run(); code = 0 if ok else 1
    except Quit as e:
        print(f'\n중단: {e}'); code = 2 if str(e) == '사용자 종료' else 1
    except KeyboardInterrupt:
        print('\n중단: Ctrl+C'); code = 2
    except Exception as e:
        print(f'\n중단: 내부 오류 {e!r}'); code = 1
    finally:
        t.robot.emergency_hold('grasp_test 종료')     # 최신 측정 관절로 유지 프레임 (피드백 끊김이면 안 보냄)
        print(f'    유지: {t.robot.msg}')
        t.robot.stop(); t.camera.stop()
    print('끝' if code == 0 else f'종료 코드 {code}')
    del app
    sys.exit(code)


if __name__ == '__main__':
    main()
