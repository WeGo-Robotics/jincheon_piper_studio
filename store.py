"""설정 저장소 (config.json). 티칭 자세, 캘리브레이션, ROI, 속도, 작업공간."""
import copy, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG = os.path.join(HERE, 'config.json')
MOCK_CONFIG = os.path.join(HERE, 'config.mock.json')   # mock 값이 실기 설정을 덮어쓰지 않도록 분리

DEFAULTS = {
    'poses': {'OBSERVE': None, 'HOPPER_APPROACH': None, 'HOPPER_DROP': None},   # 관절 각도(°)
    'T_ee_cam': None,           # 4x4, mm. 플랜지(link6) → 카메라
    'calib_rms_mm': None,
    'calib_sets': [{'views': [], 'touch': None}],
    'tray_roi': [200, 140, 448, 320],   # x, y, w, h (848x480 픽셀)
    'cube_side_mm': [20, 60],
    'speed': 20,                # %, 상한 40 (robot.SPEED_MAX)
    'workspace': {'x': [80, 450], 'y': [-350, 350], 'z': [100, 450]},   # 플랜지 목표 허용 박스, mm (현장 조정)
    'table_z_mm': 0.0,          # 작업대 높이(로봇 좌표). 손가락 끝 목표는 이 위 5 mm 이상만 (현장 측정)
    'tray_box': {'x': [150, 400], 'y': [-200, 200]},   # 집을 큐브 XY 허용 범위(로봇 좌표, mm, 현장 조정)
    'fingertip_mm': 135.8,      # 플랜지 → 닫힌 손가락 끝
    'grasp_depth_mm': 15,       # 손가락 끝이 큐브 윗면 아래로 내려가는 깊이
    'approach_mm': 45,
    'gripper_open_mm': 70,
    'grip_effort': 1000,        # 0.001 N·m
    'grip_tol_mm': 8,
    'stable_frames': 8,
    'stable_mm': 3.0,
    'move_timeout_s': 25,
    'continuous': False,        # False: [시작] 한 번에 한 사이클(끝나면 대기). True: 큐브가 올 때마다 계속
    'hand_block': True,         # 손 감지 시 정지. False 는 안전요원이 비상정지 옆에 있을 때만 (README 운영 조건)
}

# mock 전용: 가짜 기구학(robot.fake_fk)과 맞춘 자세와 캘리브레이션
MOCK_DEFAULTS = copy.deepcopy(DEFAULTS)
MOCK_DEFAULTS.update({
    'poses': {'OBSERVE': [0, 40, -60, 0, 60, 0],
              'HOPPER_APPROACH': [-60, 30, -40, 0, 60, 0],
              'HOPPER_DROP': [-60, 50, -60, 0, 50, 0]},
    'T_ee_cam': [[1, 0, 0, 0], [0, 1, 0, -60], [0, 0, 1, 40], [0, 0, 0, 1]],
    'calib_rms_mm': 0.0,
})


def _merge(base, over):
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v
    return base


class Store:
    def __init__(self, path=CONFIG, defaults=DEFAULTS):
        self.path = path
        self.data = copy.deepcopy(defaults)
        if os.path.exists(path):
            with open(path) as f:
                _merge(self.data, json.load(f))
        else:
            self.save()

    def save(self):
        tmp = self.path + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(self.data, f, indent=1, ensure_ascii=False)
        os.replace(tmp, self.path)    # 저장 중 종료돼도 기존 파일이 깨지지 않게

    def missing_for_cycle(self):
        miss = [k for k, v in self.data['poses'].items() if not v]
        if not self.data.get('T_ee_cam'):
            miss.append('캘리브레이션')
        return miss
