"""ChArUco 핸드-아이: 합성 보드 영상 검출, 자세 생성, 해 찾기, mock 자동 수집 (하드웨어 없음)."""
import copy, json, threading, time
import cv2
import numpy as np
import pytest

import handeye as HE
from calib import pose_to_T, rot_xyz
from robot import MockRobot, rot_angle, piper_fk, pose_from_T, ik_check, MOCK_POSES, LIMITS
from store import Store, MOCK_DEFAULTS
from conftest import wait_until

Q0 = MOCK_POSES['OBSERVE']; START = pose_from_T(piper_fk(Q0))      # 보드 30 mm 고정은 conftest
T_TRUE = np.array(MOCK_DEFAULTS['T_ee_cam'], float)
T_BB = HE.mock_board_T()


def T_err(A, B):
    return float(np.linalg.norm(A[:3, 3] - B[:3, 3])), rot_angle(A[:3, :3], B[:3, :3])


def test_board_pose_from_rendered_image():
    T_cb = np.linalg.inv(pose_to_T(START) @ T_TRUE) @ T_BB
    T, info = HE.board_pose(HE.render_board(T_cb, HE.MOCK_INTR), HE.MOCK_INTR)
    dt, dr = T_err(T, T_cb)
    assert info['n'] == 24 and info['err_px'] < 0.5 and dt < 1.0 and dr < 0.2
    T, info = HE.board_pose(np.zeros((480, 848, 3), np.uint8), HE.MOCK_INTR)
    assert T is None and '코너 0' in info['why']


def test_generator_keeps_board_centred_and_diverse():
    T_bf0 = pose_to_T(START); T_cb0 = np.linalg.inv(T_bf0 @ T_TRUE) @ T_BB
    d0 = np.linalg.norm(T_cb0[:3, :3] @ HE.BOARD_CENTER_MM + T_cb0[:3, 3])
    poses = HE.gen_poses(T_bf0, T_TRUE, T_cb0, Q0, MOCK_DEFAULTS)
    assert 12 <= len(poses) <= 15 and HE.axis_count(poses, START) >= 3
    assert HE.predict(poses, START, Q0, MOCK_DEFAULTS) == [None] * len(poses)      # IK 로 미리 거른 것만
    q = Q0
    for p in poses:                                  # 수집 순서대로: 이웃 자세 관절 차이 ≤ 60°, 손목 특이점(|J5| < 10°) 없음
        why, qn = ik_check(p, q); assert why is None and np.abs(np.subtract(qn, q)).max() <= 60 and abs(qn[4]) >= 10
        q = qn
    tilts = []
    for p in poses:
        T_cb = np.linalg.inv(pose_to_T(p) @ T_TRUE) @ T_BB
        pc = T_cb[:3, :3] @ HE.BOARD_CENTER_MM + T_cb[:3, 3]
        assert abs(np.linalg.norm(pc) - d0) < 50.5 and np.linalg.norm(pc[:2]) < 0.5     # 보드 중심을 계속 정면으로 (거리 ±50)
        tilts.append(rot_angle(rot_xyz(*START[3:]), rot_xyz(*p[3:])))
    assert 9.9 <= min(tilts) and max(tilts) <= 41
    obs, axis_deg, _ = HE.observability([rot_xyz(*p[3:]) for p in poses])
    assert obs >= HE.OBS_MIN_RAD and axis_deg >= HE.AXIS_SPREAD_MIN_DEG and HE.tilt_axes(poses, START, T_TRUE[:3, 2]) >= 2


# 실기 결과 (2026-12-17): T_ee_cam t=[-65.5, 33.7, 55.9], RX -15 RY 1.2 RZ -88.9. 기준 자세 플랜지 ≈ [150, -35, 305], 공구 30° 기움
T_REAL = np.eye(4); T_REAL[:3, :3] = rot_xyz(-15.0, 1.2, -88.9); T_REAL[:3, 3] = [-65.5, 33.7, 55.9]


def test_generator_real_start_pose_tilts_two_axes():
    """실기에서는 IK 로 거른 뒤 시선축 회전만 남아(회전축이 거의 평행) 시선 방향 위치가 25 mm 틀렸음."""
    q0 = [-18.52, 52.53, -45.53, 10.6, 59.73, -21.56]              # IK([150, -35, 305, 180, 30, 180]), J5 60° 로 한계 근처
    T_bf0 = piper_fk(q0); start = pose_from_T(T_bf0)
    assert np.allclose(start[:3], [150, -35, 305], atol=0.1)
    T_cb0 = np.linalg.inv(T_bf0 @ T_REAL) @ HE.mock_board_T(q0, T_REAL)
    poses = HE.gen_poses(T_bf0, T_REAL, T_cb0, q0, MOCK_DEFAULTS)
    ok = [p for p, c in zip(poses, HE.predict(poses, start, q0, MOCK_DEFAULTS)) if c is None]
    assert len(ok) >= 10 and HE.tilt_axes(ok, start, T_REAL[:3, 2]) >= 2
    obs, axis_deg, _ = HE.observability([rot_xyz(*p[3:]) for p in ok])
    assert obs >= HE.OBS_MIN_RAD and axis_deg >= HE.AXIS_SPREAD_MIN_DEG


def synth_samples(poses, T_fc, T_bb, seed=0):
    rng = np.random.default_rng(seed); out = []
    for p in poses:
        T_bf = pose_to_T(p); T_cb = np.linalg.inv(T_bf @ T_fc) @ T_bb
        N = np.eye(4); N[:3, :3] = cv2.Rodrigues(np.radians(rng.normal(0, 0.2, 3)))[0]; N[:3, 3] = rng.normal(0, 0.5, 3)
        out.append((T_bf, T_cb @ N))
    return out


def test_solve_flags_pure_roll_and_compute_does_not_autosave(qapp, tmp_path):
    """시선축 회전만 있는 자세 → 보드 흩어짐은 작아도 '회전축 부족' 으로 저장 안 함. [그래도 저장] 은 됨. 좋은 자세는 통과."""
    T_bf0 = pose_to_T(START); T_bc0 = T_bf0 @ T_TRUE
    T_cb0 = np.linalg.inv(T_bc0) @ T_BB; pc = T_cb0[:3, :3] @ HE.BOARD_CENTER_MM + T_cb0[:3, 3]
    pivot = T_bc0[:3, :3] @ pc + T_bc0[:3, 3]; v = T_bc0[:3, :3] @ (pc / np.linalg.norm(pc))

    def rig(R):
        A = np.eye(4); A[:3, :3] = R; A[:3, 3] = pivot - R @ pivot; return HE.T_to_pose(A @ T_bf0)
    e1 = np.cross(v, [0, 0, 1.0]); e1 /= np.linalg.norm(e1)
    roll = [rig(HE.rot(e1, 5 * (i % 2)) @ HE.rot(v, a)) for i, a in enumerate(np.linspace(-20, 20, 12))]   # 거의 시선축 회전만
    best, _ = HE.solve(synth_samples(roll, T_TRUE, T_BB))
    assert best['weak'] and '회전축 부족' in best['weak'] and '시선' in best['weak'], best['weak']
    assert best['t_std'] < HE.MAX_SAVE_MM                                  # 흩어짐 기준으로는 못 잡음
    good = HE.gen_poses(T_bf0, T_TRUE, T_cb0, Q0, MOCK_DEFAULTS)
    assert HE.solve(synth_samples(good, T_TRUE, T_BB))[0]['weak'] is None

    store = Store(str(tmp_path / 'c.json'), copy.deepcopy(MOCK_DEFAULTS)); store.data['T_ee_cam'] = None
    he = HE.HandEye(MockRobot(store.data), store, None, out_path=str(tmp_path / 'T.json'))
    he.samples = synth_samples(roll, T_TRUE, T_BB)
    assert he.compute().startswith('저장 안 함') and store.data['T_ee_cam'] is None and not he.saved
    assert he.compute(force=True).startswith('저장') and store.data['T_ee_cam'] is not None and he.saved


def test_predict_marks_ik_rejects():
    """J5 ±68° 를 넘거나 한 번에 관절 60° 넘게 도는 자세는 'IK 거부' 로 표시 (작업공간 검사로는 못 거름)."""
    flip = list(START); flip[3:6] = [180, 0, 180]                        # 똑바로 아래: 이 높이에선 J5 > 68°
    spin = pose_from_T(piper_fk([q + (70 if i == 5 else 0) for i, q in enumerate(Q0)]))   # J6 70° 회전
    r = HE.predict([START, flip, spin], START, Q0, MOCK_DEFAULTS)
    assert r[0] is None and r[1].startswith('IK 거부') and 'J5' in r[1]
    assert r[2].startswith('IK 거부') and 'J6' in r[2]


def test_solver_recovers_with_noise():
    """잡음 0.5 mm·0.2° 20회. J5 ±68° 안에서 도달 가능한 자세만 쓰면 기울기 방향이 한쪽으로 몰려서
    2 mm·0.5° 안에 드는 비율이 약 85% (100회 측정). 그래서 중앙값과 최악값으로 검사."""
    T_fc = np.eye(4); T_fc[:3, :3] = rot_xyz(4, -3, 92); T_fc[:3, 3] = [32, -58, 41]
    T_bb = T_BB
    T_bf0 = pose_to_T(START); T_cb0 = np.linalg.inv(T_bf0 @ T_fc) @ T_bb
    poses = HE.gen_poses(T_bf0, np.eye(4), T_cb0, Q0, MOCK_DEFAULTS)     # 추정값은 '카메라 = 플랜지'
    errs = []
    for seed in range(20):
        rng = np.random.default_rng(seed); samples = []
        for p in poses:
            T_bf = pose_to_T(p); T_cb = np.linalg.inv(T_bf @ T_fc) @ T_bb
            N = np.eye(4); N[:3, :3] = cv2.Rodrigues(np.radians(rng.normal(0, 0.2, 3)))[0]; N[:3, 3] = rng.normal(0, 0.5, 3)
            samples.append((T_bf, T_cb @ N))
        best, rows = HE.solve(samples); errs.append(T_err(best['T'], T_fc))
    e = np.array(errs)
    assert np.median(e[:, 0]) < 1.8 and np.median(e[:, 1]) < 0.4 and e[:, 0].max() < 3.0 and e[:, 1].max() < 0.7, e.round(2)
    assert ((e[:, 0] < 2.0) & (e[:, 1] < 0.5)).mean() >= 0.7
    assert {m for m, _ in HE.METHODS} <= {r['method'] for r in rows}      # 실패한 방법도 표에 남음
    with pytest.raises(ValueError):
        HE.solve(samples[:7])


# ---------------- mock 자동 수집
class Rig:
    def __init__(self, qapp, tmp_path):
        self.store = Store(str(tmp_path / 'c.json'), copy.deepcopy(MOCK_DEFAULTS))
        self.robot = MockRobot(self.store.data, time_scale=20); self.cam = HE.MockBoardCam(self.robot)
        self.out = str(tmp_path / 'T_ee_cam.json')
        self.he = HE.HandEye(self.robot, self.store, self.cam, out_path=self.out)
        self.he.settle_s, self.he.still_s = 0.02, 0.05
        self.robot.start(); self.robot.set_can_mode(); self.app = qapp
        assert wait_until(qapp, lambda: self.robot.state == 'READY', 5)
        assert '기준 자세 저장' in self.he.set_base() and '생성' in self.he.generate()

    def ok_count(self):
        return sum(p['status'] == 'ok' for p in self.he.poses)

    def close(self):
        self.he.stop(); self.robot.stop()


@pytest.fixture
def rig(qapp, tmp_path):
    r = Rig(qapp, tmp_path); yield r; r.close()


def test_collect_and_solve_end_to_end(rig):
    start_q = list(rig.robot.last['joints'])
    assert rig.he.run_async() is None
    assert wait_until(rig.app, lambda: not rig.he.running, 40), rig.he.msg
    assert rig.ok_count() >= 12, '\n'.join(f"{p['status']} {p['info']} {p['check']}" for p in rig.he.poses)
    assert '수집 끝' in rig.he.msg
    assert max(abs(a - b) for a, b in zip(rig.robot.last['joints'], start_q)) < 0.5     # 기준 자세로 복귀
    assert rig.robot.mock_arm.speed == HE.SPEED
    msg = rig.he.compute()
    assert msg.startswith('저장'), msg
    dt, dr = T_err(np.array(rig.store.data['T_ee_cam']), T_TRUE)
    assert dt < 2.0 and dr < 0.5
    assert np.allclose(json.load(open(rig.out))['T_ee_cam_mm'], rig.store.data['T_ee_cam'])


def moving_after_some(rig):
    assert rig.he.run_async() is None
    assert wait_until(rig.app, lambda: rig.ok_count() >= 2 and rig.robot.state == 'MOVING', 30), rig.he.msg


def test_collect_stops_on_estop(rig):
    moving_after_some(rig)
    rig.robot.estop(); k = len(rig.robot.mock_arm.sent)
    assert wait_until(rig.app, lambda: not rig.he.running, 3)
    assert '비상정지' in rig.he.msg and rig.robot.state == 'ESTOP'
    time.sleep(0.2)
    assert {m[0] for m in rig.robot.mock_arm.sent[k:]} <= {'joint', 'gripper'}   # 유지 프레임(관절 + 그리퍼 폭)만, 다음 자세로 안 감
    n = rig.ok_count(); time.sleep(0.2); assert rig.ok_count() == n


def test_collect_stops_on_camera_loss(rig):
    moving_after_some(rig)
    rig.cam.lost = True
    assert wait_until(rig.app, lambda: not rig.he.running, 3)
    assert '카메라' in rig.he.msg
    assert wait_until(rig.app, lambda: rig.robot.state == 'READY', 2)      # halt → 그 자리 유지
    k = len(rig.robot.mock_arm.sent); time.sleep(0.3)
    assert not [m for m in rig.robot.mock_arm.sent[k:] if m[0] != 'joint']
    assert any(p['status'] == 'todo' for p in rig.he.poses)                # 다시 누르면 남은 자세부터


def test_stop_between_check_and_submit_does_not_move(rig):
    """검토 재현(race_stop.py): [중지] 가 _check() 뒤·제출 앞에 끼면 다음 자세로 움직였음. 세대로 막혀야 함."""
    orig, calls = rig.robot.move_pose, [0]

    def racy(*a, **kw):
        calls[0] += 1
        if calls[0] == 2: rig.he.stop('운영자 중지')
        return orig(*a, **kw)
    rig.robot.move_pose = racy
    assert rig.he.run_async() is None
    assert wait_until(rig.app, lambda: not rig.he.running, 20), rig.he.msg
    assert calls[0] == 2 and '운영자 중지' in rig.he.msg
    time.sleep(0.3)
    assert len({m[1] for m in rig.robot.mock_arm.sent if m[0] == 'pose'}) == 1      # 두 번째 자세 목표는 로봇에 안 감
    p2 = next(p for p in rig.he.poses[1:] if not p['check'])['pose']
    assert np.linalg.norm(np.subtract(rig.robot.last['pose'][:3], p2[:3])) > 5


def test_run_requires_start_joints(rig):
    q = list(rig.robot.last['joints']); q[0] += 5
    rig.robot.move_joints(q)
    assert wait_until(rig.app, lambda: rig.he.start_offset() > 4, 10)
    msg = rig.he.run_async()
    assert msg and '기준 자세' in msg and not rig.he.running
    rig.he.go_start()
    assert wait_until(rig.app, lambda: rig.he.start_offset() < 0.5 and rig.robot.state == 'READY', 10)
    assert rig.he.run_async() is None; rig.he.stop()


def test_set_base_rejects_far_board(qapp, tmp_path):
    store = Store(str(tmp_path / 'c.json'), copy.deepcopy(MOCK_DEFAULTS))
    robot = MockRobot(store.data, time_scale=20)
    T_far = T_BB.copy(); T_far[:3, 3] += T_far[:3, 2] * 250                # 보드를 시선 방향으로 250 mm 더 멀리 (작업대 아래 가상)
    he = HE.HandEye(robot, store, HE.MockBoardCam(robot, T_bb=T_far), out_path=None)
    robot.start(); robot.set_can_mode()
    try:
        assert wait_until(qapp, lambda: robot.state == 'READY', 5)
        msg = he.set_base()
        assert '너무 멂' in msg and not he.start, msg
    finally:
        robot.stop()


@pytest.mark.parametrize('sq', [28.8, 31.37])
def test_renderer_any_square_size(sq):
    """config.json 의 실측 칸(예: 28.8 mm)에서도 mock 합성·검출이 동작 (예전엔 generateImage 정수 크기 assert 로 죽음)."""
    try:
        HE.set_board(sq); T_bb = HE.mock_board_T()
        T_cb = np.linalg.inv(pose_to_T(START) @ T_TRUE) @ T_bb
        T, info = HE.board_pose(HE.render_board(T_cb, HE.MOCK_INTR), HE.MOCK_INTR)
        assert info['n'] == 24 and T_err(T, T_cb)[0] < 1.0
    finally:
        HE.set_board(30.0)


def test_samples_kept_across_generate():
    """보드가 고정이면 여러 기준 자세의 샘플을 합칠 수 있게 [자세 생성]이 샘플을 지우지 않음."""
    import inspect, handeye
    src = inspect.getsource(handeye.HandEye.generate) if hasattr(handeye, 'HandEye') else ''
    assert 'self.samples' not in src.replace('len(self.samples)', '')


# ---------------- 검토 재현: 오류·티칭 모드는 건너뛰지 말고 멈춤
@pytest.mark.parametrize('fault', ['err_code', 'ctrl_mode'])
def test_collect_stops_on_robot_fault_between_poses(rig, fault):
    """검토 repro_fault.py/teach: 자세 사이에 오류 코드(잠깐)나 티칭 모드 → '거부' 로 건너뛰고 다음 자세를 보냈었음. 멈추고 남은 자세 유지."""
    orig, n, arm = rig.robot.move_pose, [0], rig.robot.mock_arm

    def faulty(*a, **kw):
        n[0] += 1
        if n[0] == 3:
            if fault == 'err_code':
                arm.err_code = 5; threading.Timer(0.005, lambda: setattr(arm, 'err_code', 0)).start()
            else: arm.ctrl_mode = 2
        return orig(*a, **kw)
    rig.robot.move_pose = faulty
    assert rig.he.run_async() is None
    assert wait_until(rig.app, lambda: not rig.he.running, 30), rig.he.msg
    assert '중지' in rig.he.msg and not any(p['status'] == 'skip' and not p['check'] for p in rig.he.poses), rig.he.msg
    time.sleep(0.3)
    assert len({m[1] for m in arm.sent if m[0] == 'pose'}) == 2                       # 세 번째 자세 목표는 안 감
    assert sum(p['status'] == 'todo' for p in rig.he.poses) >= 10                       # 다시 시작하면 남은 자세부터
    if fault == 'ctrl_mode':
        assert wait_until(rig.app, lambda: rig.robot.last.get('ctrl_mode') == 2, 3)
        assert 'CAN' in (rig.he.run_async() or '') and not rig.he.running


def wizard(qapp, tmp_path, start=True):
    store = Store(str(tmp_path / 'c.json'), copy.deepcopy(MOCK_DEFAULTS))
    robot = MockRobot(store.data, time_scale=20)
    wiz = HE.Wizard(robot, store, HE.MockBoardCam(robot), HE.MockCubeSource(robot)); wiz.he.settle_s, wiz.he.still_s = 0.02, 0.05
    if start:
        robot.start(); robot.set_can_mode(); assert wait_until(qapp, lambda: robot.state == 'READY', 5)
    return wiz, robot, store


def test_wizard_teach_mode_does_not_burn_poses_and_recollect_keeps_start(qapp, tmp_path):
    """검토 repro_teach.py: 워커 READY 인데 티칭 모드 → 15 자세를 '건너뜀' 으로 다 써 버렸고 [다시 수집] 이 시작 자세도 지웠음."""
    wiz, robot, store = wizard(qapp, tmp_path)
    try:
        wiz.d['prepared'] = True; assert '시작 자세 저장' in wiz.save_start(wiz.look())
        robot.mock_arm.ctrl_mode = 2
        assert wait_until(qapp, lambda: robot.last.get('ctrl_mode') == 2, 3) and robot.state == 'READY'
        msg = wiz.collect(); assert msg and '거부' in msg and not wiz.he.running
        assert all(p['status'] == 'todo' for p in wiz.he.poses) and wiz.d.get('report') is None and wiz.step() == 3
        wiz.d['report'] = dict(done=True, ok=False, text='x', tips=[]); wiz.he.samples = [(np.eye(4), np.eye(4))]
        start = copy.deepcopy(wiz.d['start'])
        wiz.redo_collect()
        assert wiz.d['start'] == start and wiz.he.start is not None and wiz.step() == 3
        assert not wiz.he.samples and not wiz.d['samples'] and wiz.d['report'] is None
        wiz.restart_start(); assert wiz.step() == 2 and wiz.he.start is None
    finally:
        robot.stop()


def test_ik_margin_rejects_j5_near_limit():
    q = list(Q0); q[4] = LIMITS[4][1] - 2.0; p = pose_from_T(piper_fk(q))
    assert ik_check(p, q)[0] is None
    why, _ = ik_check(p, q, margin=HE.IK_MARGIN_DEG); assert why and 'J5' in why       # 예측은 한계보다 3° 안쪽까지만


def touch_rig(tmp_path):
    """검토 touch_err.py: 실기 T_ee_cam·시작 자세, 큐브는 보드 옆. 로봇 스레드 없이 마법사에 샘플·큐브 view 를 넣음."""
    q0 = [-18.52, 52.53, -45.53, 10.6, 59.73, -21.56]; T_bf0 = piper_fk(q0); start = pose_from_T(T_bf0)
    T_bb = HE.mock_board_T(q0, T_REAL); T_cb0 = np.linalg.inv(T_bf0 @ T_REAL) @ T_bb
    poses = HE.gen_poses(T_bf0, T_REAL, T_cb0, q0, MOCK_DEFAULTS)
    poses = [p for p, c in zip(poses, HE.predict(poses, start, q0, MOCK_DEFAULTS)) if c is None]
    c = T_bb[:3, :3] @ HE.BOARD_CENTER_MM + T_bb[:3, 3]; cube = c + 80 * T_bb[:3, 1] + [0, 0, 40]
    rng = np.random.default_rng(0); views = []
    for p in poses:
        T = pose_to_T(p); pc = (np.linalg.inv(T @ T_REAL) @ np.r_[cube, 1])[:3]
        if pc[2] > 0: views.append({'T_be': T.tolist(), 'p_cam': (pc + rng.normal(0, 1.0, 3)).tolist()})
    store = Store(str(tmp_path / 'c.json'), copy.deepcopy(MOCK_DEFAULTS))
    wiz = HE.Wizard(MockRobot(store.data), store, None, None)
    wiz.he.samples = synth_samples(poses, T_REAL, T_bb); wiz.he.cube_views = views
    best, _ = HE.solve(wiz.he.samples)
    wiz.d.update(prepared=True, start=dict(joints=q0, pose=start, T_cb=T_cb0.tolist()), collected=True, charuco=best['T'].tolist())
    view_at = lambda p: np.linalg.inv(pose_to_T(p) @ T_REAL) @ T_bb                  # 그 자세에서 본 보드 (참값)
    return wiz, store, cube, poses, start, view_at


def test_touch_error_not_autosaved_and_board_check_catches_it(tmp_path):
    """터치 10 mm 실수 → T_ee_cam 위치 9 mm 틀어짐. 자동 저장 안 하고(두 값 표시) 운영자가 저장해도 30° 넘게 다른 자세의 보드 확인이 '불일치'."""
    wiz, store, cube, poses, start, view_at = touch_rig(tmp_path)
    T0 = copy.deepcopy(store.data['T_ee_cam'])
    wiz.d['touch'] = (cube + [10, 0, 0]).tolist()
    msg = wiz.compute(); r = wiz.d['result']
    assert r['pending'] and not r['ok'] and r['shift_mm'] > HE.WIZ_SHIFT_MM and '확인 필요' in msg, msg
    assert store.data['T_ee_cam'] == T0 and wiz.step() == 5                              # 저장 안 함
    assert np.linalg.norm(np.subtract(r['t_charuco'], T_REAL[:3, 3])) < 2 and np.linalg.norm(np.subtract(r['t_touch'], T_REAL[:3, 3])) > 8
    wiz.compute(force=True); assert wiz.d['result']['ok'] and wiz.d['result']['forced'] and wiz.step() == 6
    R_mean = wiz.board_ref(np.eye(4))[1]
    sens = lambda p: np.linalg.svd(pose_to_T(p)[:3, :3] - R_mean, compute_uv=False)[0]
    far = max(poses, key=sens); assert sens(far) >= HE.WIZ_SENS_MIN
    m = wiz.verify_board(far, view_at(far)); c = wiz.d['check']
    assert c['verdict'] in ('일치', '불일치') and '참고용' in m and 'δ ≈' in m, m          # 30° 넘게 다른 자세만 판정 (한 축 방향은 안 보임)
    m = wiz.verify_board(start, view_at(start)); assert wiz.d['check']['verdict'] == '참고' and wiz.d['check']['ok'] is None, m
    assert wiz.d['check']['n'] == 2 and wiz.step() == 6                                 # 보드 확인은 아무것도 막지 않음
    # ⑥ 합격 기준 = 두 번째 자리 터치: 틀린 T_ee_cam 은 여기서 걸림
    cube2 = cube + [30, -40, 0]; T_s = pose_to_T(far); p_cam = (np.linalg.inv(T_s @ T_REAL) @ np.r_[cube2, 1])[:3]
    tip_at = lambda p: list(p + [0, 0, HE.FINGERTIP_MM]) + [180, 0, 0]
    wiz.see_cube2(far, dict(p_cam=p_cam, side_mm=40, n=8, n_need=8))
    m = wiz.touch2(tip_at(cube2)); assert not wiz.d['check2']['ok'] and wiz.d['check2']['dist'] > HE.WIZ_CHECK_MM, m
    # 정확한 터치 → 자동 저장, 보드 확인 일치
    wiz.redo(); wiz.d['touch'] = cube.tolist(); wiz.compute()
    assert wiz.d['result']['ok'] and not wiz.d['result'].get('forced') and wiz.d['result']['shift_mm'] < 3
    T = np.array(store.data['T_ee_cam']); assert np.linalg.norm(T[:3, 3] - T_REAL[:3, 3]) < 2.5
    assert wiz.d['bviews'] is None and wiz.d['check'] is None                         # [다시 하기] 가 확인도 지움
    m = wiz.verify_board(far, view_at(far)); assert wiz.d['check']['verdict'] == '일치', m
    # 큐브 보기는 정지 8/8 + ROI 큐브 1개만
    assert '거부' in wiz.see_cube2(far, 'ROI 안 큐브 2개 (1개만 두세요)') and not wiz.d.get('view2')
    assert '정지 5/8' in wiz.see_cube2(far, dict(p_cam=p_cam, side_mm=40, n=5, n_need=8)) and not wiz.d.get('view2')
    m = wiz.see_cube2(far, dict(p_cam=p_cam, side_mm=40, n=8, n_need=8))
    v2 = wiz.d['view2']; assert not v2['odd'] and '40 mm' in m and f'Z {cube2[2]:.0f} mm' in m and v2['pose'] == list(far), m
    m = wiz.touch2(tip_at(cube2)); assert wiz.d['check2']['ok'] and wiz.d['check2']['dist'] < 3, m
    m = wiz.touch2(tip_at(cube2 + [8, 0, 0])); assert not wiz.d['check2']['ok'], m
    m = wiz.see_cube2(far, dict(p_cam=p_cam + [0, 0, 400], side_mm=40, n=8, n_need=8))      # 엉뚱한 검출 → 바로 보임
    assert wiz.d['view2']['odd'] and '이상' in m, m


def test_board_check_is_reference_only_under_real_noise(tmp_path):
    """실기 로그: 차이 3.8~6.4 mm(정상 잡음, 수집 흩어짐 3.7 mm)인데 감도 0.15~0.4 로 나눠 34~110 mm '불합격'. 이제 '참고'."""
    wiz, store, cube, poses, start, view_at = touch_rig(tmp_path)
    rng = np.random.default_rng(3)
    for a, b in wiz.he.samples: b[:3, 3] += rng.normal(0, 2.1, 3)                       # 보드 원점 잡음 ~3.6 mm RMS
    wiz.d['touch'] = cube.tolist(); wiz.compute(force=True)
    R_mean = wiz.board_ref(np.eye(4))[1]
    small = [p for p in poses if 8 < rot_angle(HE.proj(R_mean), pose_to_T(p)[:3, :3]) < 23]
    assert small
    for p in small[:4]:
        T_cb = view_at(p).copy(); T_cb[:3, 3] += rng.normal(0, 2.1, 3)
        m = wiz.verify_board(p, T_cb); c = wiz.d['check']
        assert c['verdict'] == '참고' and c['ok'] is None and '불합격' not in m and c['sigma'] > 2.5, m
        assert c['band'] > c['dist'], m                                                   # 불확실성이 크다는 걸 보여 줌
    assert wiz.step() == 6


def test_wizard_evaluate_shows_solve_error(tmp_path, monkeypatch):
    wiz, store, *_ = touch_rig(tmp_path)
    wiz.he.poses = []
    def boom(_): raise ValueError('샘플이 부족합니다')
    monkeypatch.setattr(HE, 'solve', boom)
    wiz._evaluate(); rep = wiz.d['report']
    assert not rep['ok'] and any('계산 실패' in t for t in rep['tips']) and wiz.step() == 3
