"""robot.py 안전 판단 함수 + MockRobot 스레드 (하드웨어 없음)."""
import copy, math, os, time
import numpy as np
import pytest

import robot as R
from store import MOCK_DEFAULTS
from conftest import wait_until

OK = dict(connected=True, stale=False, age_s=0.01, ctrl_mode=R.CAN_CTRL, arm_status=R.NORMAL, err_code=0,
          joints=[0, 40, -60, 0, 60, 0], pose=[260, 0, 300, 180, 0, 0], gripper_mm=0)
CFG = MOCK_DEFAULTS
WS = CFG['workspace']
DOWN = [-179.9, 0, 0]


def snap(**kw):
    s = copy.deepcopy(OK); s.update(kw); return s


# ---------------- 목표 검사
def test_soft_limits_are_firmware_minus_margin():
    m = R.LIMIT_MARGIN_DEG; assert m == 0.0                              # 2026-12-21: 펌웨어 한계까지
    assert R.LIMITS == [(lo + m, hi - m) for lo, hi in R.FW_LIMITS] and R.LIMITS[4] == (-70, 70)
    assert R.check_joint_target([0, 40, -60, 0, 60, 0]) is None
    assert 'J1' in R.check_joint_target([151, 40, -60, 0, 60, 0])
    assert 'J2' in R.check_joint_target([0, -1, -60, 0, 60, 0])
    assert 'J3' in R.check_joint_target([0, 40, 1, 0, 60, 0])
    assert 'J5' in R.check_joint_target([0, 40, -60, 0, 71, 0])
    assert R.check_joint_target([0, 40, float('nan'), 0, 60, 0]) is not None
    assert R.check_joint_target([0, 40, -60]) is not None


def test_inward_jog_allowed_when_reading_outside():
    cur = [0, -0.2, -60, 0, 60, 0]                                   # J2 가 펌웨어 0° 보다 살짝 아래
    assert R.check_joint_target([0, 0.8, -60, 0, 60, 0], cur) is None     # 안쪽으로 +1°
    assert R.check_joint_target([5, -0.2, -60, 0, 60, 0], cur) is None    # 다른 관절 조그, J2 그대로
    assert 'J2' in R.check_joint_target([0, -1.2, -60, 0, 60, 0], cur)    # 더 밖으로
    assert 'J2' in R.check_joint_target([0, -0.2, -60, 0, 60, 0], [0, 40, -60, 0, 60, 0])   # 안에서 밖으로


def test_speed_cap():
    assert R.check_speed(20) is None and R.check_speed(40) is None
    assert R.check_speed(41) is not None and R.check_speed(0) is not None and R.check_speed(100) is not None


def test_workspace_and_fingertip_floor():
    assert R.check_pose_target([260, 0, 300], DOWN, CFG) is None
    assert 'X' in R.check_pose_target([600, 0, 300], DOWN, CFG)
    assert 'Z' in R.check_pose_target([260, 0, 20], DOWN, CFG)
    assert R.check_pose_target([260, 0, 300], [200, 0, 0], CFG) is not None
    assert '손가락' in R.check_pose_target([260, 0, 130], DOWN, CFG)       # 끝 = 130-135.8 < 0+5
    cfg = dict(CFG, table_z_mm=-20.0)
    assert R.check_pose_target([260, 0, 130], DOWN, cfg) is None


def test_wrist_flip_rejected():
    cur = [260, 0, 300, 180, 0, 10]
    assert R.check_wrist(cur, [-179.9, 0, 80]) is None
    assert 'yaw' in R.check_wrist(cur, [-179.9, 0, 110])
    assert 'yaw' in R.check_wrist(cur, [-179.9, 0, -95])
    assert '아래' in R.check_wrist(cur, [90, 0, 0])
    assert R.check_wrist([260, 0, 300, 130, 0, 0], [-179.9, 0, 0]) is None            # 50° 기울어진 관찰 자세
    assert '자세 변화' in R.check_wrist([260, 0, 300, 80, 0, 0], [-179.9, 0, 0])        # 100° 회전


# ---------------- 중단 판단 (slow_test.check_ok / move)
START, TGT = [0, 40, -60, 0, 60, 0], [10, 40, -60, 0, 60, 0]


@pytest.mark.parametrize('kw, word', [
    (dict(err_code=3), '오류'), (dict(ctrl_mode=2), '모드'), (dict(arm_status=1), '상태'),
    (dict(stale=True, age_s=0.8), '끊김'), (dict(connected=False), '연결'),
])
def test_joint_abort_on_status(kw, word):
    act, why = R.joint_step(snap(**kw), START, TGT, 0.1, 10)
    assert act == 'abort' and word in why


def test_joint_abort_on_deviation_done_timeout():
    assert R.joint_step(snap(joints=[5, 40, -60, 0, 60, 3.5]), START, TGT, 0.1, 10)[0] == 'abort'
    assert R.joint_step(snap(joints=[12.9, 40, -60, 0, 60, 0]), START, TGT, 0.1, 10)[0] == 'go'
    assert R.joint_step(snap(joints=[13.5, 40, -60, 0, 60, 0]), START, TGT, 0.1, 10)[0] == 'abort'
    assert R.joint_step(snap(joints=[9.8, 40, -60, 0, 60, 0]), START, TGT, 0.1, 10)[0] == 'done'
    act, why = R.joint_step(snap(joints=[5, 40, -60, 0, 60, 0]), START, TGT, 10.5, 10)
    assert act == 'abort' and '시간' in why


def test_pose_step():
    start, tgt = [260, 0, 300, 180, 0, 0], [260, 0, 200, -179.9, 0, 0]
    assert R.pose_step(snap(pose=[260, 0, 250, 180, 0, 0]), start, tgt, True, 0.1, 10, CFG)[0] == 'go'
    assert R.pose_step(snap(pose=[260, 0, 201, -180, 0, 0.5]), start, tgt, True, 0.1, 10, CFG)[0] == 'done'
    assert '직선' in R.pose_step(snap(pose=[290, 0, 250, 180, 0, 0]), start, tgt, True, 0.1, 10, CFG)[1]
    assert '작업공간' in R.pose_step(snap(pose=[600, 0, 250, 180, 0, 0]), start, tgt, False, 0.1, 10, CFG)[1]
    assert R.pose_step(snap(pose=[260, 0, 250, 180, 0, 0]), start, tgt, True, 11, 10, CFG)[0] == 'abort'
    assert R.pose_step(snap(err_code=1), start, tgt, True, 0.1, 10, CFG)[0] == 'abort'


def test_pose_step_watches_joints_and_fingertip():
    """검토에서 재현된 경우: J1=140, J4=99, J6=-119, 손가락 끝 z=-61 인데 'go' 였음."""
    start, tgt = [260, 0, 300, 180, 0, 0], [260, 0, 200, -179.9, 0, 0]
    q0 = [0, 40, -60, 0, 60, 0]
    bad = snap(joints=[140, 40, -60, 99, 60, -119], pose=[260, 0, 75, 180, 0, 0])
    assert R.pose_step(bad, start, tgt, False, 0.1, 10, CFG, q0)[0] == 'abort'
    act, why = R.pose_step(snap(joints=[0, 40, -60, R.LIMITS[3][1] + 1, 60, 0]), start, tgt, True, 0.1, 10, CFG, q0)
    assert act == 'abort' and 'J4' in why and '한계' in why                   # 소프트 한계 밖 (0.5° 넘게)
    act, why = R.pose_step(snap(joints=[0, 40, -60, 0, 60, 61]), start, tgt, True, 0.1, 10, CFG, q0)
    assert act == 'abort' and 'J6' in why and '61' in why                     # 시작 대비 61° 회전
    act, why = R.pose_step(snap(pose=[260, 0, 75, 180, 0, 0]), start, tgt, False, 0.1, 10, CFG, q0)
    assert act == 'abort' and '손가락 끝' in why
    assert R.pose_step(snap(joints=[0, -0.5, -60, 0, 60, 0]), start, tgt, True, 0.1, 10, CFG, [0, -0.2, -60, 0, 60, 0])[0] == 'go'


def test_pose_step_floor_allows_lifting_from_just_below():
    """20 mm 큐브 파지: 손가락 끝이 바닥선(5 mm) 근처에서 4.9 mm 로 읽혀도 들어 올리기는 시작·진행돼야 함."""
    z = lambda tip: tip + 135.8                                   # 공구 아래 자세: 플랜지 z = 손가락 끝 + 135.8
    low, up = [260, 0, z(4.9), 180, 0, 0], [260, 0, z(50), 180, 0, 0]
    assert R.pose_step(snap(pose=low), low, up, True, 0.1, 10, CFG)[0] == 'go'                       # 위로: 통과
    assert R.pose_step(snap(pose=[260, 0, z(4.5), 180, 0, 0]), low, up, True, 0.1, 10, CFG)[0] == 'go'   # 잡음 0.4 mm
    act, why = R.pose_step(snap(pose=[260, 0, z(3.5), 180, 0, 0]), low, up, True, 0.1, 10, CFG)
    assert act == 'abort' and '손가락 끝' in why                                                       # 시작보다 1 mm 넘게 내려감
    act, why = R.pose_step(snap(pose=[260, 0, z(1.9), 180, 0, 0]), [260, 0, z(1.9), 180, 0, 0], up, True, 0.1, 10, CFG)
    assert act == 'abort'                                                                            # 바닥선 − 3 mm 아래는 무조건
    hi, down = [260, 0, z(40), 180, 0, 0], [260, 0, z(4.0), 180, 0, 0]
    act, why = R.pose_step(snap(pose=[260, 0, z(4.8), 180, 0, 0]), hi, down, True, 0.1, 10, CFG)
    assert act == 'abort' and '손가락 끝' in why                                                       # 내려가는 중 바닥선 아래


def test_ik_matches_sdk_fk_and_prefilter():
    from piper_sdk.kinematics.piper_fk import C_PiperForwardKinematics      # 순수 계산 (장치 안 씀)
    q = [10, 80, -70, 20, -30, 45]
    sdk = C_PiperForwardKinematics(1).CalFK([math.radians(v) for v in q])[-1]
    assert np.allclose(R.pose_from_T(R.piper_fk(q)), sdk, atol=1e-6)
    q2, ok = R.piper_ik(R.piper_fk(q), [0, 70, -60, 0, 0, 0])
    assert ok and np.allclose(R.piper_fk(q2), R.piper_fk(q), atol=1e-3)
    obs = R.MOCK_POSES['OBSERVE']
    why, _ = R.ik_check([260, 0, 300, 180, 0, 180], obs)                    # 30 cm 위에서 똑바로 아래: J5 > 68°
    assert why and why.startswith('IK 거부') and 'J5' in why
    assert R.ik_check(R.pose_from_T(R.piper_fk(obs)), obs)[0] is None


def test_can_lock_single_instance(tmp_path):
    fd = R.can_lock('vcan_test', str(tmp_path))
    with pytest.raises(RuntimeError):
        R.can_lock('vcan_test', str(tmp_path))
    os.close(fd)
    os.close(R.can_lock('vcan_test', str(tmp_path)))


def test_estop_not_overwritten_by_moving_race(qapp):
    r = R.MockRobot(copy.deepcopy(CFG)); r.state = 'READY'; gen = r._gen   # 검증 통과 직후라고 가정
    r.estop()                                                               # 그 사이 비상정지
    assert not r._enter_moving(gen) and r.state == 'ESTOP'
    r._leave_moving(); assert r.state == 'ESTOP'


# ---------------- MockRobot 스레드
def make_bot(qapp, **cfg):
    c = copy.deepcopy(CFG); c.update(cfg); r = R.MockRobot(c, time_scale=20)
    done = {}; r.cmd_done.connect(lambda cid, ok, msg, res: done.__setitem__(cid, (ok, msg, res)))
    r.done = done; r.start(); return r


def call(qapp, bot, cid, t=5):
    assert wait_until(qapp, lambda: cid in bot.done, t), f'cmd {cid} 응답 없음'
    return bot.done[cid]


@pytest.fixture
def bot(qapp):
    r = make_bot(qapp)
    ok, msg, _ = call(qapp, r, r.set_can_mode()); assert ok, msg
    yield r
    r.stop()


def slow_move(qapp, bot):
    cid = bot.move_joints([-100, 40, -60, 0, 60, 0], speed=1)
    assert wait_until(qapp, lambda: bot.state == 'MOVING', 3)
    return cid


def joint_frames(bot, k=0):
    return [m for m in bot.mock_arm.sent[k:] if m[0] == 'joint']


def test_mock_move_and_reject(qapp, bot):
    assert call(qapp, bot, bot.move_joints([20, 50, -70, 0, 50, 10]))[0]
    n = len(bot.mock_arm.sent)
    for cid in (bot.move_joints([0, 40, -60, 0, 80, 0]), bot.move_joints([0, 40, -60, 0, 60, 0], speed=50),
                bot.move_pose([700, 0, 300], DOWN), bot.move_pose([260, 0, 300], [90, 0, 0]),
                bot.move_pose([260, 0, 120], DOWN), bot.move_pose([260, 0, 300], [-179.9, 0, 150])):
        ok, msg, _ = call(qapp, bot, cid); assert not ok and msg.startswith('거부'), msg
    assert len(bot.mock_arm.sent) == n          # 거부된 명령은 아무것도 보내지 않음
    assert bot.state == 'READY'


def test_stale_aborts_without_streaming_old_joints(qapp, bot):
    cid = slow_move(qapp, bot)
    bot.mock_arm.freeze = True
    ok, msg, _ = call(qapp, bot, cid)
    assert not ok and '끊김' in msg and R.STALE_NOTE in msg and bot.state == 'SAFE_STOP'
    assert bot.mock_arm.sent[-1] == ('joint', (-100, 40, -60, 0, 60, 0), 1)   # 마지막 전송은 원래 목표(유지 없음)
    n = len(bot.mock_arm.sent); time.sleep(0.2); assert len(bot.mock_arm.sent) == n
    ok, msg, _ = call(qapp, bot, bot.set_can_mode()); assert not ok and len(bot.mock_arm.sent) == n   # 끊긴 채 모드 전환 안 함


def test_error_during_motion_holds_current(qapp, bot):
    cid = slow_move(qapp, bot)
    bot.mock_arm.err_code = 5
    assert not call(qapp, bot, cid)[0] and bot.state == 'SAFE_STOP'
    q_hold = joint_frames(bot, 0)[-1][1]                  # 유지 프레임 = 관절 + 그리퍼 측정 폭
    assert bot.mock_arm.sent[-1] == ('gripper', bot.last['gripper_mm']) and abs(q_hold[0] - (-100)) > 1   # 목표가 아니라 현재 위치


def test_estop_is_hold_latch_until_reset(qapp, bot):
    cid = slow_move(qapp, bot); q2 = bot.move_joints([0, 40, -60, 0, 60, 0])
    bot.estop(); k = len(bot.mock_arm.sent)          # 이 뒤로는 유지 프레임만 나가야 함
    assert bot.state == 'ESTOP'
    assert not call(qapp, bot, cid)[0] and not call(qapp, bot, q2)[0]
    assert wait_until(qapp, lambda: bot.settled, 2), bot.msg                  # 피드백으로 정지 확인
    frames = joint_frames(bot, k)
    assert len(frames) >= 10 and len({f[1] for f in frames}) == 1             # 같은 유지 목표를 계속 보냄
    g = {m for m in bot.mock_arm.sent[k:] if m[0] != 'joint'}
    assert len(g) == 1 and g.pop()[0] == 'gripper'                            # 0x01/0x02·pose 없음, 그리퍼는 한 폭 유지만
    q0 = list(bot.mock_arm.q); time.sleep(0.2); assert max(abs(a - b) for a, b in zip(q0, bot.mock_arm.q)) < 0.01
    assert not call(qapp, bot, bot.move_joints([0, 40, -60, 0, 60, 0]))[0]
    n = len(bot.mock_arm.sent)
    assert not call(qapp, bot, bot.set_can_mode())[0]
    assert ('enable',) not in bot.mock_arm.sent[n:]                           # 래치 중 EnableArm 안 보냄
    assert bot.estop_reset() and bot.state == 'SAFE_STOP'
    time.sleep(0.05); n = len(bot.mock_arm.sent); time.sleep(0.15)
    assert len(bot.mock_arm.sent) == n                                         # 해제 → 유지 전송 멈춤
    assert call(qapp, bot, bot.set_can_mode())[0] and bot.state == 'READY'


def test_soft_stop_and_power_reset_are_separate(qapp, bot):
    cid = slow_move(qapp, bot)
    assert bot.power_reset() is False and ('power_reset',) not in bot.mock_arm.sent   # 동작 중 거부
    bot.halt(); call(qapp, bot, cid)
    bot.soft_stop()
    assert bot.mock_arm.sent[-1] == ('soft_stop',) and bot.state == 'ESTOP'
    n = len(bot.mock_arm.sent); time.sleep(0.15); assert len(bot.mock_arm.sent) == n    # 감속 정지 후엔 유지 전송 없음
    assert bot.estop_reset()
    assert not call(qapp, bot, bot.set_can_mode())[0]                         # 펌웨어 비상정지 상태 → 실패
    assert bot.power_reset() and bot.mock_arm.sent[-1] == ('power_reset',)
    assert call(qapp, bot, bot.set_can_mode())[0] and bot.state == 'READY'


def test_can_mode_needs_motor_enable_feedback(qapp):
    r = make_bot(qapp); r.mock_arm.enable_ok = False
    try:
        ok, msg, _ = call(qapp, r, r.set_can_mode()); assert not ok and '모터' in msg
    finally:
        r.stop()


def test_hold_speed_clamped(qapp):
    r = make_bot(qapp, speed=100)
    try:
        call(qapp, r, r.set_can_mode())
        r.estop(); time.sleep(0.1)
        assert joint_frames(r) and all(f[2] <= R.SPEED_MAX for f in joint_frames(r))
    finally:
        r.stop()


def test_worker_stall_watchdog_holds(qapp, bot):
    slow_move(qapp, bot)
    orig = bot._poll; stalled = {'once': True}

    def stall():
        if stalled.pop('once', False): time.sleep(1.0)
        return orig()
    bot._poll = stall
    t0 = time.monotonic()
    assert wait_until(qapp, lambda: bot.state == 'SAFE_STOP', 2) and time.monotonic() - t0 < 0.9
    time.sleep(0.15)                                  # 감시 스레드의 유지 프레임 전송 대기 (워커는 아직 멈춤)
    q_hold = joint_frames(bot, 0)[-1][1]
    assert '워커' in bot.msg and abs(q_hold[0] - (-100)) > 1 and bot.mock_arm.sent[-1][0] == 'gripper'


def test_gui_heartbeat_loss_holds(qapp, bot):
    bot.heartbeat(); cid = slow_move(qapp, bot)
    ok, msg, _ = call(qapp, bot, cid)
    assert not ok and '화면' in msg and bot.state == 'SAFE_STOP'


def test_emergency_hold_on_close(qapp, bot):
    cid = slow_move(qapp, bot)
    bot.emergency_hold('창 닫힘')
    assert bot.state == 'SAFE_STOP' and not call(qapp, bot, cid)[0]
    assert bot.mock_arm.sent[-1][0] == 'joint' and abs(bot.mock_arm.sent[-1][1][0] - (-100)) > 1


def test_cartesian_move_aborts_on_joint_excursion(qapp, bot):
    """펌웨어가 다른 IK 해를 골라 J3 가 크게 도는 경우 흉내: 끝점은 정상인데 관절 피드백만 벗어남 → 중단·유지."""
    p = bot.last['pose']
    cid = bot.move_pose([p[0], p[1] + 40, p[2]], p[3:6], linear=False, speed=1, tool_down=False)
    assert wait_until(qapp, lambda: bot.state == 'MOVING', 3), bot.done.get(cid)
    orig, t0 = bot.mock_arm.read, time.monotonic()

    def read():
        r = orig(); r['joints'][2] -= 150 * (time.monotonic() - t0); return r
    bot.mock_arm.read = read
    ok, msg, _ = call(qapp, bot, cid)
    assert not ok and 'J3' in msg and bot.state == 'SAFE_STOP'


def test_cartesian_target_rejected_by_ik(qapp, bot):
    n = len(bot.mock_arm.sent)
    ok, msg, _ = call(qapp, bot, bot.move_pose([260, 0, 300], [180, 0, 180]))
    assert not ok and 'IK 거부' in msg and len(bot.mock_arm.sent) == n


def test_watchdog_sends_no_hold_on_stale_feedback(qapp, bot):
    slow_move(qapp, bot)
    orig = bot._poll; stalled = {'once': True}

    def stall():
        if stalled.pop('once', False):
            bot.mock_arm.freeze = True; time.sleep(1.0)
        return orig()
    bot._poll = stall
    assert wait_until(qapp, lambda: bot.state == 'SAFE_STOP', 2)
    time.sleep(1.2)                           # 워커도 다시 돌고 난 뒤까지
    target = (-100, 40, -60, 0, 60, 0)        # slow_move 목표: 그 외 관절 프레임(= 유지 명령)이 없어야 함
    assert all(m[1] == target for m in joint_frames(bot) if m[2] == 1), [m for m in joint_frames(bot) if m[1] != target][:2]


# ---------------- 조그: 단계 조그는 한계까지 잘라서, 연속 조그는 누르는 동안만
def cont_bot(qapp, ts):
    r = make_bot(qapp); r.mock_arm.time_scale = ts; r.logs = []; r.log.connect(r.logs.append)
    ok, msg, _ = call(qapp, r, r.set_can_mode()); assert ok, msg
    return r


def keep(qapp, bot, t, refresh=True, until=None):
    t0 = time.monotonic()
    while time.monotonic() - t0 < t and not (until and until()):
        if refresh: bot.jog_refresh()
        qapp.processEvents(); time.sleep(0.02)


def j5(bot): return bot.last['joints'][4]


def test_step_jog_clamps_to_soft_limit(qapp, bot):
    """실기: J5 가 한계 근처에서 +5 는 거부, +1 만 돼서 68° 에 못 감. 목표가 한계를 넘으면 한계까지만."""
    logs = []; bot.log.connect(logs.append)
    HI = R.LIMITS[4][1]; q = list(bot.last['joints']); q[4] = HI - 2.6
    assert call(qapp, bot, bot.move_joints(q))[0]
    ok, msg, _ = call(qapp, bot, bot.jog(4, 5)); assert ok and '한계 도달' in msg, msg
    assert abs(j5(bot) - HI) < R.TOL_DEG and max(f[1][4] for f in joint_frames(bot)) <= HI
    ok, msg, _ = call(qapp, bot, bot.jog(4, 1)); assert not ok and msg.startswith('거부') and '한계 도달' in msg, msg
    ok, msg, _ = call(qapp, bot, bot.jog(4, -1)); assert ok and abs(j5(bot) - (HI - 1)) < R.TOL_DEG, msg     # 안쪽은 됨
    qapp.processEvents(); assert sum('한계 도달' in m for m in logs) >= 2


def test_continuous_jog_stops_on_release(qapp):
    bot = cont_bot(qapp, 1.0)
    try:
        q0 = j5(bot); k = len(bot.mock_arm.sent); cid = bot.jog_start(4, 1)
        keep(qapp, bot, 0.5); assert bot.state == 'MOVING' and j5(bot) - q0 > 2
        bot.jog_stop(); t_rel, q_rel = time.monotonic(), j5(bot)
        ok, msg, _ = call(qapp, bot, cid, 1); assert ok and '조그 멈춤' in msg, msg
        keep(qapp, bot, 0.2 - (time.monotonic() - t_rel), refresh=False); q_a = j5(bot)
        assert abs(q_a - q_rel) < 0.5                                            # 0.2 s 안에 멈춤
        keep(qapp, bot, 0.3, refresh=False); assert abs(j5(bot) - q_a) < 0.05 and bot.state == 'READY'
        assert all(f[2] <= R.JOG_SPEED_MAX for f in joint_frames(bot, k)[:-20])    # 조그 목표는 속도 상한 10% (끝 20개는 유지 프레임)
    finally:
        bot.stop()


def test_continuous_jog_holds_without_refresh(qapp):
    """화면이 멈춰 갱신이 끊기면(0.3 s) 유지. 마지막 갱신 뒤로 3° 넘게 안 감."""
    bot = cont_bot(qapp, 1.0)
    try:
        cid = bot.jog_start(4, -1); keep(qapp, bot, 0.3); q_last = j5(bot)
        keep(qapp, bot, 0.3, refresh=False)
        ok, msg, _ = call(qapp, bot, cid, 1); assert '갱신 끊김' in msg and bot.state == 'READY', msg
        q_a = j5(bot); keep(qapp, bot, 0.2, refresh=False)
        assert abs(j5(bot) - q_a) < 0.05 and abs(q_a - q_last) < R.JOG_AHEAD_DEG
    finally:
        bot.stop()


def test_estop_during_continuous_jog_latches_hold(qapp):
    bot = cont_bot(qapp, 1.0)
    try:
        cid = bot.jog_start(4, 1); keep(qapp, bot, 0.3)
        bot.estop(); ok, msg, _ = call(qapp, bot, cid, 1)
        assert not ok and '비상정지' in msg and bot.state == 'ESTOP'
        assert wait_until(qapp, lambda: bot.settled, 2)
        q_a = j5(bot); keep(qapp, bot, 0.3); assert abs(j5(bot) - q_a) < 0.05      # 갱신이 와도 유지
        ok, msg, _ = call(qapp, bot, bot.jog_start(4, 1)); assert not ok and msg.startswith(R.NOT_READY), msg
        assert bot.state == 'ESTOP'
    finally:
        bot.stop()


def test_continuous_jog_stops_exactly_at_soft_limit(qapp):
    bot = cont_bot(qapp, 5.0)
    try:
        q = list(bot.last['joints']); q[4] = R.LIMITS[4][1] - 8.0; assert call(qapp, bot, bot.move_joints(q))[0]   # 예전처럼 한계 8° 앞에서
        k = len(bot.mock_arm.sent); cid = bot.jog_start(4, 1)
        keep(qapp, bot, 5, until=lambda: cid in bot.done)
        ok, msg, _ = call(qapp, bot, cid, 1); assert ok and '한계 도달' in msg, msg
        HI = R.LIMITS[4][1]; assert HI - R.TOL_DEG <= j5(bot) <= HI + 1e-6 and max(f[1][4] for f in joint_frames(bot, k)) <= HI
        others = [f[1][:4] + f[1][5:] for f in joint_frames(bot, k)]
        assert len(set(others[:-20])) == 1                                         # 다른 관절은 시작 값 그대로 (마지막은 유지 프레임)
        ok, msg, _ = call(qapp, bot, bot.jog_start(4, 1)); assert not ok and '한계 도달' in msg, msg   # 더는 못 감
        cid = bot.jog_start(4, -1); keep(qapp, bot, 0.3); bot.jog_stop()
        assert call(qapp, bot, cid, 1)[0] and j5(bot) < 67.0                      # 안쪽으로는 감
    finally:
        bot.stop()


Q_REAL = [-18.52, 52.53, -45.53, 10.6, 59.73, -21.56]          # 실기 마법사 시작 자세 (손가락 끝 187 mm)


def tipz(q): return float((R.piper_fk(q) @ [0, 0, 135.8, 1])[2])


def put(bot, q):
    bot.mock_arm.q = list(q); bot.mock_arm.jt = None; bot.mock_arm.pose = R.pose_from_T(R.piper_fk(q))


def test_lost_release_jog_stops_at_floor_not_soft_limit(qapp):
    """검토 jog_floor.py: 뗌을 잃고 화면은 계속 갱신 → J2+ 가 178° 까지 가서 손가락 끝 −104 mm. 30°/누름, 바닥에서 유지."""
    bot = cont_bot(qapp, 5.0); put(bot, Q_REAL)
    try:
        floor = CFG['table_z_mm'] + R.TIP_CLEAR_MM; msgs = []; minz = 1e9
        for _ in range(4):                                           # 뗌 없이 다시 누름을 반복해도
            cid = bot.jog_start(1, 1); t0 = time.monotonic()
            while cid not in bot.done and time.monotonic() - t0 < 12:
                bot.heartbeat(); bot.jog_refresh(); qapp.processEvents(); minz = min(minz, tipz(bot.last['joints'])); time.sleep(0.02)
            ok, msg, _ = bot.done[cid]; msgs.append(msg)
            if not ok: break
        assert '상한' in msgs[0] and abs(bot.last['joints'][1] - (Q_REAL[1] + 60)) > 1, msgs     # 첫 누름은 30° 에서 멈춤
        assert any('바닥 한계' in m for m in msgs) and not any('한계 도달 178' in m for m in msgs), msgs
        assert minz >= floor - 0.5 and bot.last['joints'][1] < 110, (minz, bot.last['joints'])
        assert sum('바닥 한계' in m for m in bot.logs) >= 1
        cid = bot.jog_start(1, -1); keep(qapp, bot, 0.3); bot.jog_stop()               # 올라가는 쪽은 됨
        assert call(qapp, bot, cid, 1)[0] and tipz(bot.last['joints']) > minz + 2
    finally:
        bot.stop()


def test_step_jog_floor_and_workspace(qapp, bot):
    q = list(Q_REAL); q[1] = 100.0; put(bot, q); time.sleep(0.05)                 # 손가락 끝 6 mm
    ok, msg, _ = call(qapp, bot, bot.jog(1, 5)); assert not ok and '바닥 한계' in msg, msg
    q[1] = 101.0; put(bot, q); time.sleep(0.05); assert tipz(q) < 5                # 이미 바닥선 아래 (파지 직후 같은)
    ok, msg, _ = call(qapp, bot, bot.jog(1, 1)); assert not ok and '바닥 한계' in msg, msg
    ok, msg, _ = call(qapp, bot, bot.jog(1, -1)); assert ok, msg                  # 올라가는 쪽은 허용
    q = list(R.MOCK_POSES['OBSERVE']); q[2] = -72.0; put(bot, q); time.sleep(0.05)
    ok, msg, _ = call(qapp, bot, bot.jog(2, -5)); assert not ok and '작업공간 한계' in msg, msg
    ok, msg, _ = call(qapp, bot, bot.jog(2, 5)); assert ok, msg


def test_continuous_jog_capped_per_press(qapp, monkeypatch):
    bot = cont_bot(qapp, 5.0)
    try:
        j1 = lambda: bot.last['joints'][0]; q0 = j1(); cid = bot.jog_start(0, 1)
        keep(qapp, bot, 5, until=lambda: cid in bot.done)
        ok, msg, _ = call(qapp, bot, cid, 1); assert ok and '상한' in msg and abs(j1() - q0 - 30) < 0.5, (msg, j1() - q0)
        monkeypatch.setattr(R, 'JOG_TIME_MAX_S', 0.4); bot.mock_arm.time_scale = 1.0
        q1, t0 = j1(), time.monotonic(); cid = bot.jog_start(0, -1)                   # 다시 누르면 이어서, 시간 상한
        keep(qapp, bot, 3, until=lambda: cid in bot.done)
        ok, msg, _ = call(qapp, bot, cid, 1); assert ok and '상한' in msg and time.monotonic() - t0 < 1.0, msg
        assert 2 < q1 - j1() < 10
    finally:
        bot.stop()


@pytest.mark.parametrize('how', ['estop', 'emergency_hold', 'abort'])
def test_stop_during_gripper_close_holds_width(qapp, how):
    """검토 estop_grip.py: 닫는 중 비상정지가 관절만 잡아 그리퍼는 54 → 0 mm 까지 닫혔음.
    비상정지·비상 유지·안전정지(_abort) 모두 그리퍼를 측정 폭에서 멈춤 (더 닫지도 열지도 않음), 2 s 동안 2 mm 안."""
    r = R.MockRobot(copy.deepcopy(MOCK_DEFAULTS), time_scale=1.0); r.mock_arm.grip_block = None     # 손가락 사이에 아무것도 없음
    r.start()
    try:
        r.set_can_mode(); assert wait_until(qapp, lambda: r.state == 'READY', 5)
        r.gripper(70); assert wait_until(qapp, lambda: r.last['gripper_mm'] > 69 and r.state == 'READY', 5)
        r.gripper(0); assert wait_until(qapp, lambda: r.last['gripper_mm'] < 55, 3)
        if how == 'estop': r.estop()
        elif how == 'emergency_hold': r.emergency_hold('시험')
        else: r._gui_beat = time.monotonic() - 10            # 화면 하트비트 끊김 → _abort → SAFE_STOP
        assert wait_until(qapp, lambda: r.state in ('ESTOP', 'SAFE_STOP'), 2)
        w0 = r.last['gripper_mm']; ws = []
        wait_until(qapp, lambda: ws.append(r.last['gripper_mm']) and False, 2.0)
        assert 40 < w0 < 60 and max(abs(w - w0) for w in ws) <= 2, (w0, min(ws), max(ws))
    finally:
        r._gui_beat = None; r.stop()
