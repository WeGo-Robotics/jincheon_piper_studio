"""운영자 화면 (WeGo Robot Arm Studio 다크 스타일)."""
import os, time
import cv2, numpy as np
from PySide6.QtCore import Qt, QTimer, Signal, QRectF, QEvent, QSize
from PySide6.QtGui import QImage, QPainter, QColor, QFont, QPainterPath
from PySide6.QtWidgets import (QMainWindow, QWidget, QFrame, QLabel, QPushButton, QToolButton, QHBoxLayout,
                               QVBoxLayout, QGridLayout, QStackedWidget, QScrollArea, QSlider, QProgressBar,
                               QPlainTextEdit, QListWidget, QMessageBox, QCheckBox, QButtonGroup, QSizePolicy)

from robot import LIMITS, LIMIT_MARGIN_DEG, SPEED_MAX, MODE_NAMES, ARM_STATUS_NAMES
from cycle import STEPS
import handeye
from calib import pose_to_T, cube_in_base
from vision import in_roi
from grasp import GraspRunner, SPEED as GRASP_SPEED, CHECK_EYE
from ui import icons

LOG_PATH = os.path.expanduser('~/.cache/jincheon_studio.log')     # 앱 로그 (캘리브 저장·검증 결과 포함), 시험은 conftest 가 바꿈

CIRCLED = '①②③④⑤⑥⑦⑧'
STATE_KO = {'IDLE': '대기', 'WAIT_OBJECT': '큐브 대기', 'PICK': '픽업', 'MOVE_HOPPER': '투입구 이동', 'DROP': '투입',
            'RETURN': '복귀', 'PAUSED': '일시정지', 'SAFE_STOP': '안전 정지'}
ROBOT_KO = {'READY': '준비', 'MOVING': '이동 중', 'SAFE_STOP': '안전정지', 'ESTOP': '비상정지'}
POSE_INFO = {'OBSERVE': ('관찰 자세', '카메라가 트레이 전체를 내려다보는 자세. 캘리브레이션 check 도 여기서'),
             'HOPPER_APPROACH': ('투입구 접근', '투입구 위 안전 높이'),
             'HOPPER_DROP': ('투입 자세', '그리퍼를 열면 큐브가 투입구로 떨어지는 자세')}


# ------------------------------------------------------------------ 공용 위젯
def to_qimage(bgr):
    """shiboken numpy 경로를 피하려고 bytes 로 만들고 copy() 로 소유권을 가짐."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB); h, w = rgb.shape[:2]; buf = rgb.tobytes()
    return QImage(buf, w, h, 3 * w, QImage.Format_RGB888).copy()


class CameraView(QWidget):
    def __init__(self, bg='#0b141c', fg='#8a9aa8', keep_aspect=True, radius=8, parent=None):
        super().__init__(parent); self._img = None; self._bg, self._fg = QColor(bg), QColor(fg)
        self.text = '카메라 대기 중'; self.setMinimumSize(320, 180); self._aspect = keep_aspect
        self._radius = radius
        pol = QSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred if keep_aspect else QSizePolicy.Expanding)
        pol.setHeightForWidth(keep_aspect); self.setSizePolicy(pol)

    def hasHeightForWidth(self):
        return self._aspect

    def heightForWidth(self, w):
        return int(w * 480 / 848)

    def set_image(self, img):
        self._img = img; self.update()

    def paintEvent(self, e):
        p = QPainter(self); p.setRenderHint(QPainter.Antialiasing); p.setRenderHint(QPainter.SmoothPixmapTransform)
        if self._img is None:
            box = QPainterPath(); box.addRoundedRect(QRectF(self.rect()), self._radius, self._radius); p.fillPath(box, self._bg)
            p.setPen(self._fg); p.drawText(self.rect(), Qt.AlignCenter, self.text); return
        iw, ih = self._img.width(), self._img.height()
        s = min(self.width() / iw, self.height() / ih)
        w, h = iw * s, ih * s
        # 남는 폭은 칠하지 않음(부모 배경이 보임) → 레터박스 띠 없음. 보이는 영상 영역만 둥글게 자름
        r = QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h)
        clip = QPainterPath(); clip.addRoundedRect(r.intersected(QRectF(self.rect())), self._radius, self._radius); p.setClipPath(clip)
        p.drawImage(r, self._img)


def label(text='', name=None, wrap=False):
    l = QLabel(text)
    if name: l.setObjectName(name)
    l.setWordWrap(wrap); return l


def kicker(text, name='kicker'):
    l = label(text, name); f = l.font(); f.setLetterSpacing(QFont.AbsoluteSpacing, 2.0); l.setFont(f); return l


def repolish(w):
    w.style().unpolish(w); w.style().polish(w)


def chip(text='', kind='off'):
    l = QLabel(text); l.setProperty('chip', kind); return l


def set_chip(l, text, kind):
    l.setText(text)
    if l.property('chip') != kind: l.setProperty('chip', kind); repolish(l)


class Button(QPushButton):
    """비활성일 때 금지 커서로 바뀌는 버튼."""
    def changeEvent(self, e):
        if e.type() == QEvent.EnabledChange:
            self.setCursor(Qt.PointingHandCursor if self.isEnabled() else Qt.ForbiddenCursor)
        super().changeEvent(e)


class HoldButton(Button):
    """누르는 동안만 동작하는 버튼(연속 조그). 포인터가 벗어나거나 포커스를 잃으면 let_go."""
    let_go = Signal()
    def leaveEvent(self, e):
        self.let_go.emit(); super().leaveEvent(e)
    def focusOutEvent(self, e):
        self.let_go.emit(); super().focusOutEvent(e)


def button(text, slot=None, accent=False, warn=False, seg=None, icon=None):
    b = Button(('  ' + text) if icon else text)
    if accent: b.setProperty('accent', True)
    if warn: b.setProperty('warn', True)
    if seg: b.setProperty('seg', seg)
    if icon:
        col = '#04141b' if accent else '#f0b44c' if warn else '#e6edf3'
        b.setIcon(icons.icon(icon, col, disabled_color='#46545f', size=16)); b.setIconSize(QSize(16, 16))
    if slot: b.clicked.connect(lambda *_: slot())   # clicked(bool) 인자를 버림
    b.setCursor(Qt.PointingHandCursor); return b


def icon_label(name, color, size=18):
    l = QLabel(); l.setObjectName('icon'); l.setPixmap(icons.pixmap(name, color, size)); l.setFixedSize(size, size); return l


def card_head(kick, title, *right):
    """카드 머리: 작은 kicker + 제목, 오른쪽에 칩/버튼."""
    return hbox(vbox(kicker(kick), label(title, 'h2'), spacing=2), None, *right)


def hline():
    f = QFrame(); f.setObjectName('hline'); return f


def card(*rows, margins=20, spacing=14):
    f = QFrame(); f.setObjectName('card'); l = QVBoxLayout(f); l.setContentsMargins(margins, margins, margins, margins)
    l.setSpacing(spacing)
    for r in rows:
        (l.addLayout if isinstance(r, (QHBoxLayout, QVBoxLayout, QGridLayout)) else l.addWidget)(r)
    return f


def hbox(*items, spacing=8, stretch_end=False):
    l = QHBoxLayout(); l.setSpacing(spacing); l.setContentsMargins(0, 0, 0, 0)
    for it in items:
        if it is None: l.addStretch(1)
        elif isinstance(it, (QHBoxLayout, QVBoxLayout)): l.addLayout(it)
        else: l.addWidget(it)
    if stretch_end: l.addStretch(1)
    return l


def vbox(*items, spacing=4):
    l = QVBoxLayout(); l.setSpacing(spacing); l.setContentsMargins(0, 0, 0, 0)
    for it in items:
        (l.addLayout if isinstance(it, (QHBoxLayout, QVBoxLayout)) else l.addWidget)(it)
    return l


def ask(parent, title, text):
    return QMessageBox.question(parent, title, text, QMessageBox.Yes | QMessageBox.No, QMessageBox.No) == QMessageBox.Yes


def fmt_xyz(v):
    return '—' if v is None else ', '.join(f'{c:.0f}' for c in np.asarray(v, float))


# ------------------------------------------------------------------ 운영자 창
class OperatorWindow(QMainWindow):
    open_kiosk = Signal()
    PAGES = [('dashboard', '대시보드'), ('scan', '비전·캘리브'), ('crosshair', '티칭'), ('play', '자동 운전')]

    def __init__(self, robot, camera, cycle, calib, store, mock=False):
        super().__init__()
        self.robot, self.camera, self.cycle, self.calib, self.store, self.mock = robot, camera, cycle, calib, store, mock
        self.snap = robot.last; self.vis = None
        # ChArUco 자동 캘리브: 실기는 카메라 원본+내부 파라미터, mock 은 로봇 끝점으로 보드 영상을 합성 (mock 결과는 실기 파일에 안 씀)
        self.he = handeye.HandEye(robot, store, handeye.MockBoardCam(robot) if mock else handeye.LiveSource(camera),
                                  out_path=None if mock else handeye.OUT_PATH, parent=self)
        # 캘리브레이션 마법사: 보드 + 같은 자세의 큐브 view + 터치 1회. mock 은 합성 보드·고정 큐브
        self.wiz = handeye.Wizard(robot, store, handeye.MockBoardCam(robot) if mock else handeye.LiveSource(camera),
                                  handeye.MockCubeSource(robot) if mock else self._cube_live,
                                  out_path=None if mock else handeye.OUT_PATH, parent=self)
        self._wiz_look, self._wiz_look_t = None, 0.0
        self.grasp = GraspRunner(robot, store.data, parent=self)     # 단일 파지 시험 (tools/grasp_test.py 와 같은 구현)
        self.setWindowTitle('Jincheon Arm Studio — 오퍼레이터 콘솔'); self.resize(1440, 900)

        root = QWidget(); root.setObjectName('root')
        v = QVBoxLayout(root); v.setContentsMargins(0, 0, 0, 0); v.setSpacing(0)
        v.addWidget(self._topbar()); v.addWidget(self._strip())
        if mock: v.addWidget(label('MOCK 모드 — 실제 로봇·카메라가 연결되어 있지 않습니다 (config.mock.json 사용)', 'mockBanner'))
        body = QHBoxLayout(); body.setContentsMargins(0, 0, 0, 0); body.setSpacing(0)
        body.addWidget(self._rail())
        self.stack = QStackedWidget()
        for build in (self._page_dashboard, self._page_vision, self._page_teach, self._page_auto):
            self.stack.addWidget(build())
        body.addWidget(self.stack, 1); body.addWidget(self._camera_panel(), 1)
        v.addLayout(body, 1); v.addWidget(self._footer())
        self.setCentralWidget(root)

        robot.snapshot.connect(self._on_snap)
        robot.cmd_done.connect(self._on_cmd_done)
        robot.log.connect(self._log)
        camera.result.connect(self._on_vision)
        cycle.log.connect(self._log)
        cycle.step_changed.connect(lambda _: self._refresh_steps())
        cycle.state_changed.connect(lambda _: self._refresh_steps())
        cycle.count_changed.connect(lambda n: self.count_lbl.setText(str(n)))
        self._timer = QTimer(self); self._timer.timeout.connect(self._refresh); self._timer.start(100)
        self.he.changed.connect(self._refresh_he); self.he.log.connect(self._log)
        self.wiz.log.connect(self._log)
        camera.result.connect(self.grasp.on_vision); self.grasp.log.connect(lambda t: self._log(f'파지 시험: {t}'))
        self.grasp.changed.connect(self._refresh_grasp)
        self._refresh(); self._refresh_steps(); self._refresh_teach(); self._refresh_calib(); self._refresh_he()

    # ---------------------------------------------------------- 상단
    def _topbar(self):
        f = QFrame(); f.setObjectName('topbar'); l = QHBoxLayout(f); l.setContentsMargins(22, 12, 22, 12); l.setSpacing(14)
        bar = QFrame(); bar.setObjectName('accentBar'); bar.setFixedSize(4, 40)
        title = vbox(kicker('오퍼레이터 콘솔'), hbox(label('Jincheon Arm Studio', 'appTitle'), label('PIPER / 6 관절', 'badge'),
                                                     stretch_end=True), spacing=2)
        self.kiosk_btn = button('체험 화면 열기', self.open_kiosk.emit, icon='monitor')
        sep = QFrame(); sep.setObjectName('vsep'); sep.setFixedSize(1, 48)
        self.estop_btn = QPushButton('비상정지'); self.estop_btn.setObjectName('estop'); self.estop_btn.setCursor(Qt.PointingHandCursor)
        self.estop_btn.pressed.connect(self.robot.estop)     # pressed: 손을 떼기 전에 바로 정지 유지
        # 복구 버튼은 어느 페이지에서든 보이게 상단바에: 유지 중 → [정지 해제], 해제 후 안전정지 → [CAN 모드 전환]
        self.top_release = button('정지 해제', self._release, accent=True)
        self.top_can = button('CAN 모드 전환 (복구)', self.robot.set_can_mode, accent=True)
        self.top_release.setVisible(False)
        l.addWidget(bar); l.addLayout(title); l.addStretch(1); l.addWidget(self.kiosk_btn); l.addWidget(sep)
        l.addWidget(self.top_release); l.addWidget(self.top_can); l.addWidget(self.estop_btn)
        return f

    def _strip(self):
        f = QFrame(); f.setObjectName('strip'); l = QHBoxLayout(f); l.setContentsMargins(22, 9, 22, 9); l.setSpacing(8)
        self.chips = {}
        for i, (key, name) in enumerate([('conn', '연결'), ('mode', '모드'), ('err', '상태'), ('cam', '카메라'),
                                         ('cal', '캘리브'), ('cyc', '사이클')]):
            if i:
                s = QFrame(); s.setObjectName('vsep'); s.setFixedSize(1, 20); l.addSpacing(6); l.addWidget(s); l.addSpacing(6)
            l.addWidget(kicker(name, 'mutedKicker')); c = chip('—'); self.chips[key] = c; l.addWidget(c)
        self.hand_chip = chip('손 감지 꺼짐', 'warn'); self.hand_chip.setVisible(False); l.addSpacing(12); l.addWidget(self.hand_chip)
        l.addStretch(1)
        self.count_chip = chip('처리 0', 'ok'); l.addWidget(self.count_chip)
        return f

    def _rail(self):
        f = QFrame(); f.setObjectName('rail'); f.setFixedWidth(84)
        l = QVBoxLayout(f); l.setContentsMargins(9, 16, 9, 16); l.setSpacing(10)
        self.rail_group = QButtonGroup(self)
        for i, (ic, name) in enumerate(self.PAGES):
            b = QToolButton(); b.setObjectName('railBtn'); b.setText(name); b.setCheckable(True)
            b.setIcon(icons.icon(ic, '#8a9aa8', on_color='#22c3e6')); b.setIconSize(QSize(22, 22))
            b.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
            b.setToolTip(name); b.setCursor(Qt.PointingHandCursor)
            self.rail_group.addButton(b, i); l.addWidget(b, 0, Qt.AlignHCenter)
        self.rail_group.button(0).setChecked(True)
        self.rail_group.idClicked.connect(self.set_page)
        l.addStretch(1)
        return f

    def set_page(self, i):
        self._cjog_stop('페이지 이동'); self.stack.setCurrentIndex(i); self.rail_group.button(i).setChecked(True)

    def _footer(self):
        f = QFrame(); f.setObjectName('footer'); l = QHBoxLayout(f); l.setContentsMargins(22, 5, 22, 5)
        self.footer_msg = label('준비', 'footerText')
        l.addWidget(self.footer_msg, 1)
        l.addWidget(label(f'속도 상한 {SPEED_MAX}% · 관절 한계 펌웨어−{LIMIT_MARGIN_DEG:g}° · 피드백 0.5 s 끊기면 정지', 'footerText'))
        return f

    def _page(self, kick, title, desc, *widgets):
        w = QWidget(); w.setObjectName('page'); l = QVBoxLayout(w); l.setContentsMargins(28, 22, 14, 22); l.setSpacing(18)
        head = vbox(kicker(kick), label(title, 'h1'), label(desc, 'desc', wrap=True), spacing=4)
        l.addLayout(head)
        for x in widgets: l.addWidget(x)
        l.addStretch(1)
        sa = QScrollArea(); sa.setWidgetResizable(True); sa.setWidget(w); sa.setFrameShape(QFrame.NoFrame); return sa

    # ---------------------------------------------------------- 대시보드
    def _page_dashboard(self):
        self.robot_chip = chip('—'); self.can_btn = button('CAN 모드 전환', self.robot.set_can_mode, accent=True)
        head = hbox(vbox(kicker('ARM · CAN 제어'), hbox(label('PiPER Arm', 'h2'), self.robot_chip, spacing=10), spacing=2),
                    None, self.can_btn)
        self.speed = QSlider(Qt.Horizontal); self.speed.setRange(1, SPEED_MAX); self.speed.setValue(int(self.store.data['speed']))
        self.speed_lbl = label(f'{self.speed.value()} %', 'monoNum'); self.speed_lbl.setFixedWidth(52)
        self.speed.valueChanged.connect(self._on_speed); self.speed.sliderReleased.connect(self.store.save)
        speed_row = QFrame(); speed_row.setObjectName('inner'); sl = QHBoxLayout(speed_row); sl.setContentsMargins(14, 10, 14, 10)
        sl.addWidget(kicker('속도', 'mutedKicker')); sl.addWidget(self.speed, 1); sl.addWidget(self.speed_lbl)
        sl.addWidget(label(f'최대 {SPEED_MAX}%', 'muted'))
        self.warn_box = QFrame(); self.warn_box.setObjectName('warnBox'); wl = QHBoxLayout(self.warn_box)
        wl.setContentsMargins(14, 9, 14, 9); wl.setSpacing(10); self.warn_lbl = label('', 'warnText', wrap=True)
        wl.addWidget(icon_label('alert', '#f0b44c'), 0, Qt.AlignTop); wl.addWidget(self.warn_lbl, 1)

        grid = QGridLayout(); grid.setHorizontalSpacing(12); grid.setVerticalSpacing(8)
        for c, h in enumerate(['관절', '각도', '', '한계']):
            grid.addWidget(kicker(h, 'mutedKicker'), 0, c)
        # 조그 방식: [단계] ±1/±5 버튼 / [연속] 누르는 동안 한계 쪽으로 (떼면 유지)
        self.jog_mode = {m: button(t, lambda m=m: self._set_jog_mode(m), seg=sg)
                         for m, t, sg in (('step', '단계', 'first'), ('cont', '연속', 'last'))}
        grid.addLayout(hbox(kicker('조그', 'mutedKicker'), None, hbox(self.jog_mode['step'], self.jog_mode['cont'], spacing=0)), 0, 4)
        self.jlbl, self.jbar, self.jog_btns, self.cjog_btns, self._jog_boxes = [], [], [], [], {'step': [], 'cont': []}
        self._cjog = None; self._cjog_timer = QTimer(self); self._cjog_timer.setInterval(40)        # 25 Hz 갱신
        self._cjog_timer.timeout.connect(self._cjog_tick)
        for i, (lo, hi) in enumerate(LIMITS):
            r = i + 1
            grid.addWidget(label(f'J{i+1}', 'jname'), r, 0)
            v = label('—', 'monoNum'); v.setFixedWidth(84); v.setAlignment(Qt.AlignRight | Qt.AlignVCenter); grid.addWidget(v, r, 1)
            bar = QProgressBar(); bar.setRange(0, 1000); bar.setTextVisible(False); bar.setMinimumWidth(90); grid.addWidget(bar, r, 2)
            grid.addWidget(label(f'{lo:.0f} ~ {hi:.0f}°', 'muted'), r, 3)
            step = QWidget(); jogs = QHBoxLayout(step); jogs.setSpacing(0); jogs.setContentsMargins(0, 0, 0, 0)
            for k, d in enumerate((-5, -1, 1, 5)):     # −5/−1/+1/+5 를 한 묶음(세그먼트)으로
                b = button(f'{d:+d}°'.replace('-', '−'), lambda i=i, d=d: self.robot.jog(i, d),
                           seg='first' if k == 0 else 'last' if k == 3 else 'mid')
                jogs.addWidget(b); self.jog_btns.append(b)
            cont = QWidget(); cl = QHBoxLayout(cont); cl.setSpacing(0); cl.setContentsMargins(0, 0, 0, 0)
            for k, d in enumerate((-1, 1)):
                b = HoldButton('−' if d < 0 else '+'); b.setProperty('seg', 'first' if k == 0 else 'last')
                b.setCursor(Qt.PointingHandCursor); b.setToolTip(f'누르는 동안 J{i+1} {"−" if d < 0 else "+"} 방향, 떼면 멈춤')
                b.pressed.connect(lambda i=i, d=d, b=b: self._cjog_start(i, d, b))
                b.released.connect(lambda: self._cjog_stop('뗌')); b.let_go.connect(lambda b=b: self._cjog_let_go(b))
                cl.addWidget(b); self.cjog_btns.append(b)
            cl.addStretch(1)
            box = QWidget(); bl = QHBoxLayout(box); bl.setContentsMargins(0, 0, 0, 0); bl.addWidget(step); bl.addWidget(cont)
            self._jog_boxes['step'].append(step); self._jog_boxes['cont'].append(cont)
            grid.addWidget(box, r, 4)
            self.jlbl.append(v); self.jbar.append(bar)
        grid.setColumnStretch(2, 1)
        self.release_btn = button('정지 해제', self._release, accent=True)
        self.soft_btn = button('강제 감속 정지', self._soft_stop, warn=True)
        self.reset_btn = button('전원 리셋', self._power_reset, warn=True)
        self.soft_btn.setToolTip('MotionCtrl_1(0x01): 팔이 천천히 내려갑니다')
        self.reset_btn.setToolTip('MotionCtrl_1(0x02): 관절 힘이 풀려 팔이 떨어집니다 — 받치고 누르세요')
        stop_row = hbox(kicker('정지', 'mutedKicker'), self.release_btn, None, self.soft_btn, self.reset_btn)
        arm = card(head, speed_row, self.warn_box, stop_row, hline(), grid)

        self.grip_lbl = label('—', 'big'); self.pose_lbl = label('—', 'monoNum')
        self.grip_open = button('그리퍼 열기', lambda: self.robot.gripper(self.store.data['gripper_open_mm']))
        self.grip_close = button('그리퍼 닫기', lambda: self.robot.gripper(0))
        tool = card(card_head('TOOL', '그리퍼 · 끝점'),
                    hbox(vbox(kicker('그리퍼 폭', 'mutedKicker'), self.grip_lbl), None, self.grip_open, self.grip_close),
                    vbox(kicker('끝점 (플랜지, mm / 도)', 'mutedKicker'), self.pose_lbl))
        self.manual = self.jog_btns + [self.grip_open, self.grip_close]
        self._set_jog_mode('step')
        return self._page('실시간 관절 텔레메트리', '대시보드', '로봇 상태를 확인하고 관절을 안전하게 조그합니다. 이동은 CAN 모드에서만 됩니다.',
                          arm, tool)

    # 연속 조그: 누르는 동안 25 Hz 로 jog_refresh. 뗌·벗어남·포커스/창 비활성·페이지 이동·두 번째 버튼 → 즉시 유지
    def _set_jog_mode(self, m):
        self._cjog_stop('조그 방식 변경'); self._jog_mode = m
        for k, b in self.jog_mode.items():
            b.setProperty('accent', k == m); repolish(b)
        for k, boxes in self._jog_boxes.items():
            for w in boxes: w.setVisible(k == m)

    def _cjog_start(self, joint, d, btn):
        if self._cjog is not None:                     # 두 번째 버튼 → 둘 다 멈춤
            return self._cjog_stop('두 번째 버튼')
        if self._jog_mode != 'cont' or not self._manual_ok(): return
        self._cjog = (joint, d, btn); self.robot.jog_start(joint, d); self._cjog_timer.start()

    def _cjog_tick(self):
        if self._cjog and self._cjog[2].isDown(): self.robot.jog_refresh()
        else: self._cjog_stop('버튼 안 눌림')

    def _cjog_let_go(self, b):
        if self._cjog and self._cjog[2] is b: self._cjog_stop('버튼 벗어남')

    def _cjog_stop(self, why):
        if self._cjog is None: return
        self._cjog = None; self._cjog_timer.stop(); self.robot.jog_stop()

    def changeEvent(self, e):
        if e.type() == QEvent.ActivationChange and not self.isActiveWindow(): self._cjog_stop('창 비활성')
        super().changeEvent(e)

    def _manual_ok(self):
        return (self.robot.state == 'READY' and not self.cycle.running and not (self.he.running or self.wiz.he.running)
                and not self.grasp.active)

    def _on_speed(self, v):
        self.store.data['speed'] = int(v); self.speed_lbl.setText(f'{v} %')

    # ---------------------------------------------------------- 비전·캘리브
    def _page_vision(self):
        steps = label('티칭 모드로 팔을 손으로 움직이며 진행합니다.\n'
                      '①  큐브가 보이는 자세 5~8개에서 각각 [뷰 추가]  (위치·기울기를 서로 다르게)\n'
                      '②  닫힌 손가락 끝을 큐브 윗면 중심에 대고 [터치]\n'
                      '③  [계산] → 점별 오차와 RMS 확인 (목표 5 mm 이하)\n'
                      '④  다른 자세에서 [확인] → 큐브 위치와 터치 값 차이', 'muted', wrap=True)
        steps.setStyleSheet('line-height: 150%;')
        self.cal_titles = ['뷰 추가', '터치', '계산', '확인']; self._cal_done = [False] * 4   # 표시용 진행 상태
        self.cal_btns = [button('', f) for f in (self._cal_view, self._cal_touch, self._cal_solve, self._cal_check)]
        stepper = QHBoxLayout(); stepper.setSpacing(6); stepper.setContentsMargins(0, 0, 0, 0)
        for i, b in enumerate(self.cal_btns):
            if i:
                ln = QFrame(); ln.setObjectName('stepLine'); stepper.addWidget(ln, 0, Qt.AlignVCenter)
            b.setProperty('step', 'todo'); stepper.addWidget(b, 1)
        reset = self.cal_reset_btn = button('데이터 초기화', self._cal_reset, warn=True)
        self.cal_tfix = button('회전은 ChArUco, 위치는 터치로 보정', self._cal_touch_t)
        self.cal_count = label('', 'muted'); self.cal_rms = label('—', 'bigMuted'); self.cal_check_lbl = label('—', 'mono', wrap=True)
        self.cal_list = QListWidget(); self.cal_list.setMinimumHeight(120)
        res = QFrame(); res.setObjectName('inner'); rl = QHBoxLayout(res); rl.setContentsMargins(16, 12, 16, 12); rl.setSpacing(28)
        rl.addLayout(vbox(kicker('RMS', 'mutedKicker'), self.cal_rms, spacing=2))
        rl.addLayout(vbox(kicker('확인 결과', 'mutedKicker'), self.cal_check_lbl, spacing=4), 1)
        c1 = card(card_head('CUBE TOUCH · 검증', '큐브 터치 캘리브레이션', self.cal_count), steps, stepper,
                  res, hbox(kicker('점별 오차', 'mutedKicker'), None, self.cal_tfix, reset), self.cal_list)
        self.det_lbl = label('—', 'mono', wrap=True)
        rows = [card_head('TRAY', '트레이 검출'), self.det_lbl,
                label(f'ROI {self.store.data["tray_roi"]} px · 큐브 한 변 {self.store.data["cube_side_mm"]} mm · '
                      f'정지 판정 {self.store.data["stable_frames"]}프레임/{self.store.data["stable_mm"]} mm (config.json)', 'muted', wrap=True)]
        if self.mock:
            cb1, cb2 = QCheckBox('MOCK: 큐브 놓기'), QCheckBox('MOCK: 손 넣기')
            cb1.setChecked(True); cb1.toggled.connect(lambda v: setattr(self.camera, 'mock_cube', v))
            cb2.toggled.connect(lambda v: setattr(self.camera, 'mock_hand', v))
            rows.append(hbox(cb1, cb2, None))
        # 고급: 예전 ChArUco 카드와 큐브 터치 카드 (그대로 동작, 기본은 접힘)
        self.adv_box = QWidget(); al = QVBoxLayout(self.adv_box); al.setContentsMargins(0, 0, 0, 0); al.setSpacing(18)
        al.addWidget(self._he_card()); al.addWidget(c1); self.adv_box.setVisible(False)
        self.adv_toggle = button('고급 ▸  ChArUco 단계별 · 큐브 터치 캘리브레이션', lambda: self._adv_show(not self.adv_box.isVisible()))
        return self._page('핸드-아이 · 트레이 비전', '비전·캘리브', '손목 카메라와 플랜지 사이 변환을 구하고 트레이의 큐브 검출을 확인합니다.',
                          self._wiz_card(), self.adv_toggle, self.adv_box, card(*rows))

    def _adv_show(self, on):
        self.adv_box.setVisible(on); self.adv_toggle.setText(('고급 ▾' if on else '고급 ▸') + '  ChArUco 단계별 · 큐브 터치 캘리브레이션')

    # 캘리브레이션 마법사
    WIZ_TEXT = ['보드를 작업대에 테이프로 고정하고, 보드 옆 책상에 큐브를 놓고 테이프로 고정하세요.',
                '티칭 모드로 팔을 옮겨 보드와 큐브가 화면에 다 보이게 하세요. 모두 초록이면 [시작 자세 저장].',
                '팔이 10% 속도로 자세 15개를 자동으로 돕니다. 자세마다 보드와 큐브를 함께 기록합니다.',
                '[그리퍼 닫기] 후 티칭 모드로 닫힌 손가락 끝을 큐브 윗면 가운데에 대고 [터치 저장].',
                '터치하면 바로 계산합니다: 회전은 보드로, 위치는 터치로 정합니다. 보드로 구한 위치와 8 mm 넘게 다르면 저장하지 않고 물어봅니다.',
                '큐브를 다른 자리(ROI 안, 1개만)에 두고 정지되면 [큐브 보기] → 손가락 끝을 윗면 가운데에 대고 [두 번째 터치]: 5 mm 안이면 합격. '
                '[보드 확인] 은 참고용(수집 때와 30° 이상 다른 자세에서만 일치/불일치).']

    def _wiz_card(self):
        self.wiz_chip = chip('—'); self.wiz_reset = button('캘리브레이션 다시 설정', self._wiz_reset, warn=True)
        W = self.wiz
        self.wiz_btn = {
            'prepare': button('준비 완료', lambda: self._msg(W.prepare(self._wiz_look or W.look())), accent=True),
            'start': button('시작 자세 저장', lambda: self._msg(W.save_start(W.look())), accent=True),
            'collect': button('자동 수집 시작', self._wiz_collect, accent=True, icon='play'),
            'home': button('기준 자세로', self._wiz_home),
            'stop': button('중지', lambda: W.he.stop('운영자 중지'), warn=True, icon='stop'),
            'recollect': button('다시 수집', lambda: self._ask('다시 수집', '모은 샘플을 지우고 같은 시작 자세에서 다시 수집합니다.') and self._msg(W.redo_collect())),
            'restart': button('시작 자세 다시', lambda: self._ask('시작 자세 다시', '모은 샘플과 시작 자세를 지우고 ② 시작 자세부터 다시 합니다.') and self._msg(W.restart_start())),
            'grip': button('그리퍼 닫기', lambda: self.robot.gripper(0)),
            'touch': button('터치 저장', self._wiz_touch, accent=True),
            'redo': button('다시 하기', lambda: self._msg(W.redo())),
            'recompute': button('다시 계산', lambda: self._msg(W.compute())),
            'force': button('보정 저장', self._wiz_force, warn=True),
            'verify': button('보드 확인', self._wiz_verify, accent=True),
            'cube2': button('큐브 보기', lambda: self._wiz_pose(lambda p: W.see_cube2(p, self._cube2_info()))),
            'touch2': button('두 번째 터치', lambda: self._wiz_pose(W.touch2))}
        per_step = [['prepare'], ['start'], ['collect', 'home', 'stop', 'recollect', 'restart'], ['grip', 'touch'],
                    ['redo', 'recompute', 'force'], ['verify', 'cube2', 'touch2']]
        self.wiz_rows = []
        rows = [card_head('CALIBRATION WIZARD', '캘리브레이션 마법사', self.wiz_chip, self.wiz_reset)]
        for i, title in enumerate(handeye.Wizard.TITLES):
            f = QFrame(); f.setObjectName('inner'); l = QVBoxLayout(f); l.setContentsMargins(14, 10, 14, 10); l.setSpacing(6)
            t = label(f'{CIRCLED[i]}  {title}', 'h2'); summ = label('', 'muted', wrap=True)
            body = QWidget(); bl = QVBoxLayout(body); bl.setContentsMargins(0, 2, 0, 0); bl.setSpacing(6)
            text = label(self.WIZ_TEXT[i], wrap=True); checks = label('', wrap=True); checks.setTextFormat(Qt.RichText)
            bl.addWidget(text); bl.addWidget(checks)
            extra = None
            if i == 2:
                extra = QProgressBar(); extra.setTextVisible(False); bl.addWidget(extra)
            if i == 4:
                extra = label('', 'big', wrap=True); bl.addWidget(extra)
            bl.addLayout(hbox(*[self.wiz_btn[k] for k in per_step[i]], None))
            l.addLayout(hbox(t, None, summ)); l.addWidget(body)
            self.wiz_rows.append(dict(frame=f, title=t, summ=summ, body=body, checks=checks, extra=extra, keys=per_step[i]))
            rows.append(f)
        self.wiz_card = card(*rows, spacing=10)
        return self.wiz_card

    def _cube_live(self, since=None):
        """실기 마법사 큐브 소스: 화면 스레드가 받은 최신 비전 결과에서 정지 판정된 큐브 윗면(카메라 mm). since 이후 정지만."""
        v = self.vis
        if not v or v.get('stable') is None: return None
        if since is not None and (v.get('since') is None or v['since'] < since): return None
        return np.asarray(v['stable']['top_cam_mm'], float)

    def _wiz_collect(self):
        n = sum(p['status'] == 'todo' and not p['check'] for p in self.wiz.he.poses) or handeye.N_POSES
        if self._ask('자동 수집 — 팔이 움직입니다',
                     f'팔이 자세 약 {n}개를 {handeye.SPEED}% 속도로 자동으로 돕니다. 끝나면 시작 자세로 돌아갑니다.\n'
                     '주변에 사람이 없는지, 보드·큐브가 고정됐는지, 비상정지에 손이 닿는지 확인하세요. 진행할까요?'):
            err = self.wiz.collect()
            if err: self._msg(err)

    def _wiz_home(self):
        if self._ask('시작 자세로 이동', f'저장한 시작 자세(관절)로 {handeye.SPEED}% 속도로 이동합니다. 주변을 확인하세요.'):
            self._msg(self.wiz.he.go_start())

    def _wiz_touch(self):
        pose = self._pose_ok()
        if pose is not None: self._msg(self.wiz.touch(pose))

    def _cube2_info(self):
        """[큐브 보기] 입력: ROI 안 큐브가 정확히 1개이고 정지 판정(stable_frames/stable_frames) 일 때만 dict, 아니면 거부 사유."""
        need = int(self.store.data.get('stable_frames', 8))
        if self.mock:                                   # mock: 고정 큐브(마법사 큐브 소스)
            p = self.wiz.cube_source(None)
            return '큐브가 화면 밖' if p is None else dict(p_cam=p, side_mm=40.0, n=need, n_need=need)
        v = self.vis
        if not v or v.get('error'): return '카메라 결과 없음'
        inside = [d for d in v.get('dets') or [] if d.get('cube') and in_roi(d, self.store.data['tray_roi'])]
        if len(inside) != 1: return f'ROI 안 큐브 {len(inside)}개 (1개만 두세요)'
        st = v.get('stable')
        if st is None: return f'정지 {v.get("n", 0)}/{need} — 큐브와 팔을 그대로 두고 잠시 뒤'
        return dict(p_cam=np.asarray(st['top_cam_mm'], float), side_mm=float(st['side_mm']), n=int(v.get('n', 0)), n_need=need)

    def _wiz_verify(self):
        self._wiz_pose(self.wiz.verify)

    def _wiz_pose(self, fn):
        pose = self._pose_ok()
        if pose is not None: self._msg(fn(pose))

    def _wiz_force(self):
        r = self.wiz.d.get('result') or {}
        if not r.get('pending'): return
        if self._ask('터치 보정 저장 — 확인',
                     f'터치로 구한 위치가 보드(ChArUco)로 구한 위치와 {r["shift_mm"]:.1f} mm 다릅니다.\n'
                     f'보드 t = {np.round(r["t_charuco"], 1).tolist()} mm\n터치 t = {np.round(r["t_touch"], 1).tolist()} mm\n'
                     '손가락 끝이 큐브 윗면 정가운데였던 게 확실할 때만 저장하세요. 아니면 [다시 하기] 로 터치부터 다시. 터치 값으로 저장할까요?'):
            self._msg(self.wiz.compute(force=True))

    def _wiz_reset(self):
        if self._ask('캘리브레이션 다시 설정', '마법사를 ① 단계부터 다시 합니다. 진행 데이터(시작 자세·샘플·터치)를 지웁니다.\n'
                     '지금 저장된 캘리브레이션(T_ee_cam)은 새 결과가 합격해 저장될 때까지 그대로 씁니다.'):
            self._msg(self.wiz.reset())

    def _refresh_wiz(self):
        W, s = self.wiz, self.snap; st = W.step(); d = W.d; busy = self._busy(); fresh_s = s.get('connected') and not s.get('stale')
        now = time.monotonic()
        if st in (1, 2) and self.stack.currentIndex() == 1 and now - self._wiz_look_t > 0.5 and not busy:
            self._wiz_look, self._wiz_look_t = W.look(), now          # 보드 검출은 0.5 s 마다만
        look = self._wiz_look or dict(corners=0, dist=None, cube=None, cam=False)
        ok_html = lambda cs: '<br>'.join(f'<span style="color:{"#3ecf8e" if c["ok"] else "#ff6b6b"}">{"✓" if c["ok"] else "✗"}</span>'
                                         f'&nbsp; {c["text"]}' for c in cs)
        rep = d.get('report') or {}; res = d.get('result') or {}; chk = d.get('check')
        poses = W.he.poses; done = sum(p['status'] in ('ok', 'skip', 'fail') for p in poses)
        summ = ['준비됨' if d.get('prepared') else '',
                f'저장됨 · J {np.round(d["start"]["joints"], 0).astype(int).tolist()}' if d.get('start') else '',
                rep.get('text', '') if d.get('collected') else '',
                f'손가락 끝 {np.round(d["touch"], 1).tolist()} mm' if d.get('touch') is not None else '',
                (f'합격 · 예상 오차 {res["err_mm"]:.1f} mm' if res.get('ok') else '불합격') if res else '',
                (f'두 번째 터치 {"합격" if d["check2"]["ok"] else "불합격"} · {d["check2"]["dist"]:.1f} mm') if d.get('check2') else
                (f'보드 확인 {chk["verdict"]} (참고)') if chk else '']
        enable = {k: False for k in self.wiz_btn}
        for i, row in enumerate(self.wiz_rows):
            cur = i + 1 == st; row['body'].setVisible(cur or (i == 5 and st == 6))
            row['title'].setText(f'{"✓" if i + 1 < st else "▶" if cur else CIRCLED[i]}  {W.TITLES[i]}')
            row['summ'].setText(summ[i]); row['frame'].setEnabled(i + 1 <= st)
        r1 = self.wiz_rows
        if st in (1, 2):
            cs = W.checks(st, look); r1[st - 1]['checks'].setText(ok_html(cs) + ('' if look['cam'] else '<br>카메라 영상 없음'))
            enable['prepare' if st == 1 else 'start'] = all(c['ok'] for c in cs) and fresh_s
        elif st == 3:
            off = W.he.start_offset()
            lines = []
            if W.he.running: lines.append(f'수집 중 {done}/{len(poses)} · {W.he.msg}')
            elif W.he.not_ready(): lines.append(f'<span style="color:#f0b44c">{W.he.not_ready()}</span>')
            if poses:
                marks = ''.join('✓' if p['status'] == 'ok' else '✗' if p['status'] in ('fail', 'skip') else '·' for p in poses)
                cubes = sum(bool(p.get('cube')) for p in poses)
                lines.append(f'자세 {marks}  (좋음 {sum(p["status"] == "ok" for p in poses)} · 큐브 {cubes})')
            if rep:
                lines.append(rep['text']); lines += [f'<span style="color:#f0b44c">→ {t}</span>' for t in rep.get('tips', [])]
            r1[2]['checks'].setText('<br>'.join(lines)); r1[2]['extra'].setRange(0, max(1, len(poses))); r1[2]['extra'].setValue(done)
            at_start = off is not None and off <= handeye.JOINT_TOL_DEG
            enable['collect'] = not W.he.not_ready() and at_start and (not rep or not rep.get('done'))
            enable['home'] = self.robot.state == 'READY' and off is not None and not at_start
            enable['stop'] = W.he.running
            enable['recollect'] = bool(rep.get('done')) and not rep.get('ok')
            enable['restart'] = not W.he.running
        elif st == 4:
            lines = []
            if fresh_s:
                tip, e = W.tip(s['pose']), W.expected_top()
                if e is not None:
                    dd = float(np.linalg.norm(tip - e)); col = '#3ecf8e' if dd <= handeye.WIZ_TOUCH_WARN_MM else '#f0b44c'
                    lines.append(f'손가락 끝 Z {tip[2]:.1f} mm · 예상 큐브 윗면 Z {e[2]:.1f} mm · '
                                 f'<span style="color:{col}">거리 {dd:.1f} mm{"" if dd <= handeye.WIZ_TOUCH_WARN_MM else " (10 mm 넘음: 윗면 가운데인지 확인)"}</span>')
            r1[3]['checks'].setText('<br>'.join(lines) or '로봇 피드백 없음')
            enable['grip'] = self.robot.state == 'READY'; enable['touch'] = bool(fresh_s)
        elif st == 5:
            r1[4]['checks'].setText('<br>'.join(f'<span style="color:#f0b44c">→ {t}</span>' for t in res.get('todo', [])))
            enable['redo'] = bool(res) and not res.get('ok')
            enable['recompute'] = True                     # 터치는 저장됐는데 결과가 없을 때(중간에 꺼짐 등) 막히지 않게
            enable['force'] = bool(res.get('pending'))
        for k in ('redo', 'recompute'): self.wiz_btn[k].setVisible(not res.get('ok'))
        self.wiz_btn['force'].setVisible(bool(res.get('pending')))
        if st >= 5 and res:
            ok = res.get('ok'); v = r1[4]['extra']
            v.setText(f'합격{" (운영자 확인)" if res.get("forced") else ""} · 예상 오차 {res["err_mm"]:.1f} mm · 터치 보정 {res["shift_mm"]:.1f} mm'
                      if ok else ('확인 필요 · ' if res.get('pending') else '불합격 · ') + ' / '.join(res.get('why', [])))
            v.setStyleSheet(f'color: {"#3ecf8e" if ok else "#f0b44c" if res.get("pending") else "#ff6b6b"};'); r1[4]['body'].setVisible(True)
            if ok: r1[4]['checks'].setText('')
            if res.get('pending'):
                r1[4]['checks'].setText(f'보드 t = {np.round(res["t_charuco"], 1).tolist()} mm<br>터치 t = {np.round(res["t_touch"], 1).tolist()} mm<br>'
                                        + '<br>'.join(f'<span style="color:#f0b44c">→ {t}</span>' for t in res.get('todo', [])))
        if st == 6:
            c2 = d.get('check2'); col = lambda ok: '#3ecf8e' if ok else '#ff6b6b'; v2 = d.get('view2') or {}
            lines = [f'<b>합격 기준: [두 번째 터치] ≤ {handeye.WIZ_CHECK_MM:.0f} mm</b> — '
                     + (f'<span style="color:{col(c2["ok"])}">{"합격" if c2["ok"] else "불합격"}</span> · 카메라 − 터치 '
                        f'{np.round(c2["diff"], 1).tolist()} ({c2["dist"]:.1f} mm)' if c2 else '아직 안 함')]
            if v2 and not c2:
                lines.append(f'큐브 보기 {v2.get("side_mm") or 0:.0f} mm · 예상 손가락 끝 X {v2["pb"][0]:.0f} Y {v2["pb"][1]:.0f} '
                             + (f'<span style="color:#ff6b6b">Z {v2["pb"][2]:.0f} mm — 이상, 캘리브·검출 확인</span>' if v2.get('odd')
                                else f'Z {v2["pb"][2]:.0f} mm → [두 번째 터치]'))
            for k, b in enumerate([x for x in d.get('bviews') or [] if isinstance(x, dict)]):
                lines.append(f'보드 확인 {k + 1} (참고) <span style="color:{"#f0b44c" if b["verdict"] == "참고" else col(b["verdict"] == "일치")}">'
                             f'{b["verdict"]}</span> · 차이 {np.round(b["diff"], 1).tolist()} ({b["dist"]:.1f} mm) · 자세 차이 {b["ang"]:.0f}° '
                             f'→ δ ≈ {b["delta"]:.0f} ± {b["band"]:.0f} mm')
            r1[5]['checks'].setText('<br>'.join(lines))
            enable['verify'] = enable['cube2'] = bool(fresh_s); enable['touch2'] = bool(fresh_s) and bool(d.get('view2'))
        for k, b in self.wiz_btn.items(): b.setEnabled(enable[k] and (k == 'stop' or not busy))
        self.wiz_reset.setEnabled(not busy)
        passed = st == 6 and bool((d.get('check2') or {}).get('ok'))        # ⑥ 합격 = 두 번째 터치 ≤ 5 mm (보드 확인은 참고)
        set_chip(self.wiz_chip, '수집 중' if W.he.running else '완료 · 두 번째 터치 합격' if passed else f'{st}/6 {W.TITLES[st - 1]}',
                 'live' if W.he.running else 'ok' if passed else 'warn')

    # ChArUco 자동 캘리브레이션
    def _he_card(self):
        H = handeye
        self.he_btns = [button('① 기준 자세 설정', self._he_base), button('② 자세 생성', self._he_gen),
                        button('③ 자동 수집', self._he_run, accent=True, icon='play'), button('④ 계산', self._he_solve)]
        self.he_stop = button('중지', lambda: self.he.stop('운영자 중지'), warn=True, icon='stop')
        self.he_home = button('기준 자세로', self._he_home)
        self.he_clear = button('샘플 지우기', lambda: self._ask('샘플 지우기', '모은 샘플을 모두 지웁니다. 보드를 옮겼을 때만 쓰세요.') and (self.he.samples.clear(), self.he._say('샘플을 지웠습니다')))
        self.he_check = button('⑤ 검증 · 큐브 터치 [확인]', self._cal_check)
        self.he_force = button('그래도 저장', self._he_force, warn=True)
        self.he_chip = chip('—'); self.he_status = label('', 'muted', wrap=True)
        self.he_list = QListWidget(); self.he_list.setMinimumHeight(170)
        self.he_result = label('—', 'mono', wrap=True)
        intro = label(f'보드 7×5 · 칸 {H.SQUARE_M * 1000:.1f} mm · 마커 {H.MARKER_M * 1000:.1f} mm (config.json charuco_square_mm = 인쇄 실측 칸, '
                      f'작업대에 고정). ① 보드가 카메라 아래 약 30 cm 가운데 보이게 두고 설정 → ② 보드 중심을 축으로 10~25° 기울이고 ±15° 돌린 '
                      f'후보 중 IK 로 도달 가능한 {H.N_POSES}개 → ③ MOVE_P {H.SPEED}% 고정, 자세마다 {H.SETTLE_S:.0f}초 정지 후 {H.N_FRAMES}프레임 평균 '
                      f'→ ④ 5가지 방법 중 보드 위치가 가장 일정한 것을 저장 → ⑤ 아래 큐브 터치 카드의 [확인] 과 같은 검증', 'muted', wrap=True)
        self.he_card = card(card_head('CHARUCO · EYE-IN-HAND', 'ChArUco 자동 캘리브레이션', self.he_chip), intro,
                            hbox(*self.he_btns[:3], None, self.he_home, self.he_stop), self.he_status, self.he_list, self.he_result,
                            hbox(self.he_btns[3], self.he_force, self.he_clear, None, self.he_check))
        return self.he_card

    def _he_base(self):
        self._adv_show(True); self._msg(self.he.set_base()); self._refresh_he()

    def _he_gen(self):
        self._msg(self.he.generate()); self._refresh_he()

    def _he_run(self):
        todo = sum(p['status'] == 'todo' and not p['check'] for p in self.he.poses)
        if not self._ask('자동 수집 — 팔이 움직입니다',
                         f'팔이 자세 {todo}개를 MOVE_P {handeye.SPEED}% 로 자동으로 돕니다. 끝나면 기준 자세로 돌아갑니다.\n'
                         '주변에 사람이 없는지, 보드가 고정됐는지, 비상정지에 손이 닿는지 확인하세요.\n'
                         '중단·비상정지·카메라 끊김이면 그 자리에 멈춥니다. 진행할까요?'):
            return
        err = self.he.run_async()
        if err: self._msg(err)

    def _he_home(self):
        if self._ask('기준 자세로 이동', f'저장한 기준 자세(관절)로 {handeye.SPEED}% 속도로 이동합니다. 주변을 확인하세요.'):
            self._msg(self.he.go_start())

    def _he_force(self):
        if self._ask('회전축 부족 — 그래도 저장', f'{self.he.best["weak"]}\n\n위치(특히 카메라 시선 방향)가 수십 mm 틀릴 수 있습니다. '
                     '저장 뒤 큐브 터치 카드의 [회전은 ChArUco, 위치는 터치로 보정] 을 권합니다. 저장할까요?'):
            self._msg(self.he.compute(force=True)); self._refresh_he(); self._refresh_calib()

    def _he_solve(self):
        self._msg(self.he.compute()); self._refresh_he(); self._refresh_calib()

    def _refresh_he(self):
        he = self.he
        n_ok = sum(p['status'] == 'ok' for p in he.poses); done = sum(p['status'] != 'todo' for p in he.poses)
        state = ('수집 중', 'live') if he.running else ('저장됨', 'ok') if he.best and he.msg.startswith('저장') else \
            (f'샘플 {n_ok}', 'warn') if he.poses else ('기준 없음', 'off') if not he.start else ('기준 설정', 'warn')
        set_chip(self.he_chip, *state)
        self.he_status.setText(f'{he.msg}' + (f'   ·   진행 {done}/{len(he.poses)} · 좋은 샘플 {n_ok} (계산에 {handeye.MIN_SAMPLES}개 이상)'
                                              if he.poses else ''))
        ko = {'todo': '대기', 'move': '▶', 'ok': '✓', 'skip': '건너뜀', 'fail': '실패'}
        self.he_list.clear()
        for i, p in enumerate(he.poses):
            x, y, z, rx, ry, rz = p['pose']
            st = f'✗ {p["check"]}' if p['status'] == 'todo' and p['check'] else \
                ('예측 OK' if p['status'] == 'todo' and not p['info'] else f'{ko[p["status"]]} {p["info"]}')
            self.he_list.addItem(f'P{i+1:02d}  X{x:6.0f} Y{y:6.0f} Z{z:6.0f}  RX{rx:7.1f} RY{ry:6.1f} RZ{rz:7.1f}   {st}')
        if not he.poses:
            self.he_list.addItem('[② 자세 생성] 후 자세 목록과 도달 예측이 여기에 표시됩니다'); self.he_list.item(0).setFlags(Qt.NoItemFlags)
        if he.rows:
            lines = [f'{"방법":12s} {"위치 흩어짐":>10s} {"자세 흩어짐":>10s}']
            for r in he.rows:
                mark = '  ← 선택' if r['method'] == he.best['method'] else ''
                lines.append(f'{r["method"]:12s} {r["t_std"]:8.2f} mm {r["r_std"]:8.3f} °{mark}' if r['T'] is not None
                             else f'{r["method"]:12s} 실패: {r["why"]}')
            T = he.best['T']; p = handeye.T_to_pose(T)
            lines.append(f'T_ee_cam  위치 {np.round(T[:3, 3], 1).tolist()} mm   회전 RX {p[3]:.1f} RY {p[4]:.1f} RZ {p[5]:.1f}°')
            self.he_result.setText('\n'.join(lines))
        else:
            self.he_result.setText('[④ 계산] 후 방법별 결과가 여기에 표시됩니다')

    def _pose_ok(self):
        s = self.snap
        if not s.get('connected') or s.get('stale'):
            self._msg('로봇 피드백이 없습니다'); return None
        return s['pose']

    def _cal_view(self):
        pose = self._pose_ok()
        if pose is None: return
        try: self._msg(self.calib.add_view(pose))
        except ValueError as e: self._msg(str(e))
        self._refresh_calib()

    def _cal_touch(self):
        pose = self._pose_ok()
        if pose is None: return
        self._msg(self.calib.touch(pose)); self._refresh_calib()

    def _cal_solve(self):
        try:
            err, rms = self.calib.solve()
        except ValueError as e:
            return self._msg(str(e))
        self.cal_list.clear()
        for i, e in enumerate(err): self.cal_list.addItem(f'view {i+1:2d}   오차 {e:5.1f} mm')
        self._cal_done[2] = True
        self._msg(f'캘리브레이션 저장(큐브 터치): RMS {rms:.1f} mm · T_ee_cam t={np.round(np.array(self.store.data["T_ee_cam"])[:3, 3], 1).tolist()}'); self._refresh_calib()

    def _cal_touch_t(self):
        """저장된 T_ee_cam 회전은 그대로, 위치만 터치 데이터(모든 세트)로 최소제곱. 기준을 넘으면 저장 안 하고 이유 표시."""
        try:
            r = self.calib.refine_translation(self.he.out_path)
        except ValueError as e:
            return self._msg(str(e))
        self.cal_list.clear()
        for i, e in enumerate(r['err']): self.cal_list.addItem(f'view {i+1:2d}   위치 잔차 {e:5.1f} mm')
        d = r['t'] - r['old_t']
        head = (f'터치 위치 보정 · view {r["n_views"]}개 · 다른 자세 {r["n_orient"]}개 · RMS {r["rms"]:.1f} mm · '
                f't {np.round(r["old_t"], 1).tolist()} → {np.round(r["t"], 1).tolist()} (변화 {np.linalg.norm(d):.1f} mm)')
        if r['why']: return self._msg(f'저장 안 함: {head} — ' + ', '.join(r['why']))
        self._cal_done[2] = True
        self._msg(f'저장: {head}' + (f' → {self.he.out_path}' if self.he.out_path else '')); self._refresh_calib()

    def _cal_check(self):
        pose = self._pose_ok()
        if pose is None: return
        try:
            pb, diff = self.calib.check(pose)
        except ValueError as e:
            return self._msg(str(e))
        t = f'큐브 윗면(로봇) {np.round(pb, 1).tolist()} mm'
        if diff is not None: t += f'\n터치와 차이 {np.round(diff, 1).tolist()} (거리 {np.linalg.norm(diff):.1f} mm)'
        self._log('[검증] ' + t.replace('\n', ' · ') + f' · 끝점 {np.round(pose, 1).tolist()}')
        self.cal_check_lbl.setText(t); self._cal_done[3] = True; self._refresh_calib()

    def _cal_reset(self):
        if self._ask('캘리브 데이터 초기화', '쌓인 view/touch 데이터를 지울까요? (저장된 T_ee_cam 은 유지)'):
            self.calib.reset(); self.cal_list.clear(); self._cal_done = [False] * 4; self._refresh_calib()

    def _refresh_calib(self):
        nv, nt = self.calib.counts(); self.cal_count.setText(f'view {nv}개 · touch {nt}개')
        rt = self._rms_text()
        self.cal_rms.setText(rt or '—')
        if self.cal_rms.objectName() != ('big' if rt else 'bigMuted'): self.cal_rms.setObjectName('big' if rt else 'bigMuted'); repolish(self.cal_rms)
        if self.cal_list.count() == 0:
            self.cal_list.addItem('[계산] 후 view 별 오차가 여기에 표시됩니다'); self.cal_list.item(0).setFlags(Qt.NoItemFlags)
        # 스테퍼 표시: ① 뷰 5개 이상 ② 터치 1개 이상 ③ 이번 세션에 계산 ④ 이번 세션에 확인
        done = [nv >= 5, nt >= 1, self._cal_done[2], self._cal_done[3]]
        cur = next((i for i, d in enumerate(done) if not d), None)
        for i, b in enumerate(self.cal_btns):
            k = 'done' if done[i] else 'current' if i == cur else 'todo'
            b.setText(f'{"✓" if done[i] else CIRCLED[i]}  {self.cal_titles[i]}')
            if b.property('step') != k: b.setProperty('step', k); repolish(b)

    def _rms_text(self):
        """실제로 계산된 RMS 만 숫자로. 캘리브 전·MOCK 고정 변환이면 None."""
        rms = self.store.data.get('calib_rms_mm')
        if not self.store.data.get('T_ee_cam') or rms is None: return None
        if self.mock and not self._cal_done[2]: return None     # config.mock.json 의 고정 변환 (RMS 0.0 은 가짜 값)
        return f'{rms:.1f} mm'

    # ---------------------------------------------------------- 티칭
    def _page_teach(self):
        self.pose_lbls, self.pose_move, self.pose_save = {}, {}, []
        cards = []
        for name, (ko, desc) in POSE_INFO.items():
            v = label('—', 'mono', wrap=True); self.pose_lbls[name] = v
            mv = button('이동', lambda n=name: self._teach_move(n), accent=True, icon='play'); self.pose_move[name] = mv
            sv = button('현재 자세 저장', lambda n=name: self._teach_save(n)); self.pose_save.append(sv)
            box = QFrame(); box.setObjectName('inner'); bl = QHBoxLayout(box); bl.setContentsMargins(14, 10, 14, 10); bl.addWidget(v)
            cards.append(card(card_head(name, ko, sv, mv), label(desc, 'muted', wrap=True), box))
        note = QFrame(); note.setObjectName('warnBox'); nl = QHBoxLayout(note); nl.setContentsMargins(14, 11, 14, 11); nl.setSpacing(12)
        nl.addWidget(icon_label('alert', '#f0b44c', 20), 0, Qt.AlignTop)
        nl.addWidget(label('<b>저장</b> &nbsp;팔 뒤 티칭 버튼으로 손으로 옮긴 뒤 [현재 자세 저장]<br>'
                           '<b>이동</b> &nbsp;CAN 모드에서 확인 후 실행<br>'
                           '<b>순서</b> &nbsp;OBSERVE → 캘리브 → 투입구 자세 → 자동 운전', 'warnText', wrap=True), 1)
        return self._page('자세 라이브러리', '티칭', '자동 사이클이 쓰는 관절 자세 3개를 저장합니다.', note, *cards)

    def _teach_save(self, name):
        pose = self._pose_ok()
        if pose is None: return
        q = [round(v, 2) for v in self.snap['joints']]
        if self.store.data['poses'].get(name) and not self._ask('자세 덮어쓰기', f'{name} 을(를) 현재 관절값으로 바꿀까요?\n{q}'):
            return
        self.store.data['poses'][name] = q; self.store.save(); self._refresh_teach(); self._msg(f'{name} 저장 {q}')

    def _teach_move(self, name):
        q = self.store.data['poses'].get(name)
        if not q: return self._msg(f'{name} 이(가) 저장되지 않았습니다')
        if self._ask('자세로 이동', f'{name} 자세로 이동합니다 (속도 {self.store.data["speed"]}%).\n주변에 사람이 없는지 확인하세요.\n{q}'):
            self.robot.move_joints(q)

    def _refresh_teach(self):
        for name, l in self.pose_lbls.items():
            q = self.store.data['poses'].get(name)
            l.setText('  '.join(f'J{i+1} {v:+.2f}°' for i, v in enumerate(q)) if q else '저장 안 됨')

    # ---------------------------------------------------------- 자동 운전
    def _page_auto(self):
        self.cyc_state = label('—', 'big'); self.count_lbl = label('0', 'big')
        self.start_btn = button('시작', self.cycle.start, accent=True, icon='play')
        self.pause_btn = button('일시정지', lambda: self.cycle.pause(), warn=True, icon='pause')
        self.stop_btn = button('정지', self.cycle.stop, icon='stop')
        for b in (self.start_btn, self.pause_btn, self.stop_btn): b.setMinimumHeight(44); b.setMinimumWidth(110)
        self.miss_lbl = label('', 'warnText', wrap=True)
        self.hand_cb = QCheckBox('손 감지 정지 사용'); self.hand_cb.setChecked(self.store.data.get('hand_block', True))
        self.hand_cb.toggled.connect(self._on_hand_block)
        self.cont_cb = QCheckBox('연속 운전'); self.cont_cb.setChecked(self.store.data.get('continuous', False))
        self.cont_cb.toggled.connect(self._on_continuous)
        ctl = card(card_head('CYCLE', '사이클 제어', self.cont_cb, self.hand_cb),
                   hbox(vbox(kicker('상태', 'mutedKicker'), self.cyc_state), vbox(kicker('처리한 큐브', 'mutedKicker'), self.count_lbl),
                        None, self.start_btn, self.pause_btn, self.stop_btn, spacing=28), self.miss_lbl)
        grid = QGridLayout(); grid.setSpacing(10); self.step_lbls = []
        for i, s in enumerate(STEPS):
            l = label(f'{i+1}  {s}'); l.setProperty('stile', 'todo'); l.setMinimumHeight(46)
            grid.addWidget(l, i // 3, i % 3); grid.setColumnStretch(i % 3, 1); self.step_lbls.append(l)
        steps = card(card_head('STEPS', '진행 단계'), grid)
        self.log_view = QPlainTextEdit(); self.log_view.setReadOnly(True); self.log_view.setMaximumBlockCount(500)
        self.log_view.setMinimumHeight(200)
        return self._page('픽 앤 플레이스 사이클', '자동 운전', '트레이의 큐브를 집어 투입구에 넣습니다. 손이 감지되면 멈추고, 이상이 생기면 안전 정지합니다.',
                          self._grasp_card(), ctl, steps, card(card_head('LOG', '로그'), self.log_view))

    def _on_hand_block(self, on):
        """손 감지 정지 켬/끔 (config hand_block, 저장·로그). 끌 때는 한 번 묻고, 동작 중이면 못 끔."""
        if on == self.store.data.get('hand_block', True): return
        if not on and not self._ask('손 감지 정지 끄기', '안전요원이 비상정지 옆에 있을 때만 끄세요.\n'
                                    '끄면 트레이에 손·물체가 보여도 사이클과 파지 시험이 멈추지 않습니다. 끌까요?'):
            self.hand_cb.blockSignals(True); self.hand_cb.setChecked(True); self.hand_cb.blockSignals(False); return
        self.store.data['hand_block'] = on; self.store.save()
        self._log('손 감지 정지 켬' if on else '손 감지 정지 끔 — 안전요원이 비상정지 옆에 있음 (운영자 확인)')

    def _on_continuous(self, on):
        """연속 운전 켬/끔 (config continuous, 저장·로그). 사이클 중에는 못 바꿈."""
        if on == self.store.data.get('continuous', False): return
        if self.cycle.running:
            self.cont_cb.blockSignals(True); self.cont_cb.setChecked(not on); self.cont_cb.blockSignals(False)
            return self._msg('사이클 중에는 연속 운전을 바꿀 수 없습니다 — 정지 후 바꾸세요')
        self.store.data['continuous'] = on; self.store.save()
        self._log('연속 운전 켬 — 큐브가 올 때마다 계속' if on else '연속 운전 끔 — 시작 한 번에 한 사이클')

    def _grasp_card(self):
        G = self.grasp
        self.gr_chip = chip('—')
        self.gr_next = button('다음 단계', self._grasp_next, accent=True, icon='play')
        self.gr_abort = button('유지 후 중단', lambda: G.abort('운영자 [유지 후 중단]'), warn=True, icon='stop')
        self.gr_reset = button('처음부터', G.reset)
        for b in (self.gr_next, self.gr_abort, self.gr_reset): b.setMinimumHeight(40)
        self.gr_eye = label(CHECK_EYE, wrap=True); self.gr_eye.setProperty('stile', 'pause'); self.gr_eye.setVisible(False)
        self.gr_why = label('', 'muted', wrap=True)
        grid = QGridLayout(); grid.setHorizontalSpacing(12); grid.setVerticalSpacing(6); self.gr_rows = []
        for i in range(9):
            t = label(''); t.setProperty('stile', 'todo'); t.setMinimumWidth(330)
            v = label('', 'muted', wrap=True); v.setTextFormat(Qt.RichText); v.setTextInteractionFlags(Qt.TextSelectableByMouse)
            grid.addWidget(t, i, 0, Qt.AlignTop); grid.addWidget(v, i, 1); self.gr_rows.append((t, v))
        grid.setColumnStretch(1, 1)
        self.grasp_card = card(card_head('GRASP TEST', '단일 파지 시험', label(f'속도 {GRASP_SPEED}% 고정', 'muted'), self.gr_chip),
                               label('tools/grasp_test.py 와 같은 9단계. [다음 단계] 는 한 단계만 실행합니다. '
                                     '접근~상승 중 손·카메라 이상이면 현재 위치·그리퍼 폭을 유지하고 멈춥니다.', 'muted', wrap=True),
                               grid, self.gr_eye, hbox(self.gr_next, self.gr_abort, self.gr_reset, None, self.gr_why), spacing=12)
        return self.grasp_card

    def _grasp_next(self):
        G = self.grasp
        if self._grasp_block() or G.why_not(): return self._msg(f'파지 시험: {self._grasp_block() or G.why_not()}')
        n = G.n; self._log(f'파지 시험 [{n}/9] {G.title(n)}'); G.next()

    def _grasp_block(self):
        """다른 동작이 돌면 파지 시험 [다음 단계] 를 막는 이유 | None."""
        if self.cycle.running: return '사이클 진행 중'
        if self.he.running or self.wiz.he.running: return '캘리브 수집 중'
        if self._cjog is not None or self.robot.state == 'MOVING' and not self.grasp.busy: return '조그·이동 중'
        return None

    def _refresh_grasp(self):
        G = self.grasp; marks = '①②③④⑤⑥⑦⑧⑨'
        for i, (t, v) in enumerate(self.gr_rows):
            n = i + 1; res = G.res.get(n)
            if res and res['ok'] is None: kind = 'now'
            elif res and res['ok'] is False: kind = 'stop'
            elif res: kind = 'pause' if res.get('warn') else 'done'
            else: kind = 'now' if n == G.n and not G.tripped else 'todo'
            t.setText(f'{"✓" if kind == "done" else "✗" if kind == "stop" else "▶" if kind == "now" else marks[i]}  {G.title(n)}')
            if t.property('stile') != kind: t.setProperty('stile', kind); repolish(t)
            if res:
                col, tag = ({None: ('#22c3e6', '진행 중'), False: ('#ff6b6b', 'NG')}.get(res['ok'])
                            or (('#f0b44c', '확인') if res.get('warn') else ('#3ecf8e', 'OK')))
                body = '<br>'.join(l.replace('&', '&amp;').replace('<', '&lt;') for l in res['lines'] if res['ok'] is not None)
                v.setText(f'<b style="color:{col}">{tag}</b>' + (f'<br>{body}' if body else ''))
            else: v.setText('')
        why = self._grasp_block() or G.why_not()
        self.gr_next.setEnabled(why is None); self.gr_why.setText(why or '')
        self.gr_abort.setEnabled(G.active); self.gr_reset.setEnabled(not G.busy and (G.n > 1 or bool(G.res)))
        self.gr_eye.setVisible(G.n == 6 and not G.busy and not G.tripped and bool(G.res.get(5, {}).get('ok')))
        done = G.n > 9
        set_chip(self.gr_chip, '안전 정지' if G.tripped else (f'끝 · {"파지 OK" if G.grip_ok else "파지 실패"}' if done
                 else f'{G.n}/9 진행 중' if G.busy else f'다음 {G.n}/9' if G.n > 1 else '대기'),
                 'err' if G.tripped else ('ok' if G.grip_ok else 'warn') if done else 'live' if G.active else 'off')

    def _refresh_steps(self):
        st, step = self.cycle.state, self.cycle.step
        self.cyc_state.setText(STATE_KO.get(st, st))
        for i, l in enumerate(self.step_lbls):
            kind = 'todo'
            if step and i + 1 == step: kind = 'stop' if st == 'SAFE_STOP' else 'pause' if st == 'PAUSED' else 'now'
            elif step and i + 1 < step: kind = 'done'
            l.setText(f'{"✓" if kind == "done" else "▶" if kind == "now" else i + 1}  {STEPS[i]}')
            if l.property('stile') != kind: l.setProperty('stile', kind); repolish(l)
        self.start_btn.setText('재개' if st == 'PAUSED' else '시작')

    # ---------------------------------------------------------- 카메라
    def _camera_panel(self):
        w = QWidget(); w.setObjectName('page'); l = QVBoxLayout(w); l.setContentsMargins(10, 22, 22, 22); l.setSpacing(16)
        self.live_chip = chip('—')
        self.cam = CameraView()
        self.vis_lbl = label('—', 'muted', wrap=True)
        c = card(card_head('손목 카메라', 'RealSense D435i · 848×480', self.live_chip), self.cam, self.vis_lbl, margins=16, spacing=12)
        grid = QGridLayout(); grid.setSpacing(10); self.det_vals = {}
        for k, (key, name, r, col, span) in enumerate([('size', '큐브 크기', 0, 0, 2), ('yaw', '회전 (yaw)', 0, 2, 2),
                                                        ('stable', '정지 판정', 0, 4, 2), ('cam', '윗면 중심 · 카메라 mm', 1, 0, 3),
                                                        ('base', '윗면 중심 · 로봇 mm', 1, 3, 3)]):
            t = QFrame(); t.setObjectName('tile'); tl = QVBoxLayout(t); tl.setContentsMargins(12, 9, 12, 10); tl.setSpacing(3)
            v = label('—', 'tileVal'); v.setProperty('empty', True)
            tl.addWidget(kicker(name, 'mutedKicker')); tl.addWidget(v); self.det_vals[key] = v
            grid.addWidget(t, r, col, 1, span)
        for col in range(6): grid.setColumnStretch(col, 1)
        d = card(card_head('DETECTION', '검출 정보'), grid, margins=16, spacing=12)
        l.addWidget(c); l.addWidget(d); l.addStretch(1)
        return w

    def _set_det(self, key, text):
        v = self.det_vals[key]; v.setText(text)
        if v.property('empty') != (text == '—'): v.setProperty('empty', text == '—'); repolish(v)

    def _on_vision(self, r):
        self.vis = r; self.cam.set_image(to_qimage(r['frame']))
        cubes = [d for d in r['dets'] if d['cube']]
        t = f'검출 {len(r["dets"])}개 (큐브 {len(cubes)})'
        if r.get('error'): t = r['error']
        elif r['hand']: t += ' · 손/장애물 감지'
        elif r['stable'] is not None:
            s = r['stable']; t += f' · 정지 큐브 {s["side_mm"]:.0f} mm, 윗면(카메라) {np.round(s["top_cam_mm"]).astype(int).tolist()} mm'
        else: t += f' · 정지 판정 {r["n"]}/{self.store.data["stable_frames"]}'
        self.vis_lbl.setText(t); self.det_lbl.setText(t)
        st = r.get('stable'); c = st or (cubes[0] if cubes else None); ok = not r.get('error')
        self._set_det('size', f'{st["side_mm"]:.0f} mm' if st else f'{c["w"]:.0f}×{c["h"]:.0f} mm' if ok and c else '—')
        self._set_det('yaw', f'{c["yaw"]:+.1f}°' if ok and c and c.get('yaw') is not None else '—')
        self._set_det('stable', '오류' if not ok else '손 감지' if r['hand'] else '정지 ✓' if st
                      else f'{r["n"]} / {self.store.data["stable_frames"]}' if cubes else '큐브 없음')
        self._set_det('cam', fmt_xyz(st['top_cam_mm']) if ok and st else '—')
        base = None; Tec = self.store.data.get('T_ee_cam'); sn = self.snap
        if ok and st and Tec and sn.get('connected') and not sn.get('stale'):
            try: base = cube_in_base(pose_to_T(sn['pose']), Tec, st['top_cam_mm'])
            except Exception: base = None    # 표시용 계산. 실패해도 화면만 '—'
        self._set_det('base', fmt_xyz(base))

    # ---------------------------------------------------------- 갱신
    def _on_snap(self, s):
        self.snap = s; self._snap_t = time.monotonic()

    def _on_cmd_done(self, cid, ok, msg, res):
        if not ok: self._msg(f'명령 실패: {msg}')

    def _msg(self, t):
        self.footer_msg.setText(t); self._log(t)

    def _log(self, t):
        self.log_view.appendPlainText(f'{time.strftime("%H:%M:%S")}  {t}')
        try:
            os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
            with open(LOG_PATH, 'a', encoding='utf-8') as f:
                f.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")}  {"[MOCK] " if self.mock else ""}{t}\n')
        except OSError:
            pass          # 로그 파일 실패로 화면이 멈추면 안 됨

    def _busy(self):
        return (self.robot.state == 'MOVING' or self.cycle.running or self.he.running or self.wiz.he.running
                or self._cjog is not None           # 연속 조그를 누르는 동안: 사이클·마법사 이동·모달 막음
                or self.grasp.active)               # 파지 시험 시작 뒤 [처음부터]·끝 전까지: 마법사·캘리브·모달 막음

    def _ask(self, title, text):
        """동작 중·사이클 중에는 모달을 띄우지 않음(모달이 비상정지 버튼을 막지 않게)."""
        if self._busy():
            self._msg('동작 중에는 할 수 없습니다'); return False
        return ask(self, title, text)

    def _release(self):
        if self._ask('정지 유지 해제', '현재 위치 유지 전송을 멈춥니다. 팔은 마지막 유지 목표에 머뭅니다.\n'
                                  '다시 움직이려면 [CAN 모드 전환]을 누르세요.'):
            self.robot.estop_reset()

    def _soft_stop(self):
        if self._ask('강제 감속 정지', 'MotionCtrl_1(0x01)을 보냅니다. 팔이 천천히 내려갑니다.\n'
                                  '이후 [전원 리셋] → [CAN 모드 전환]을 해야 다시 움직입니다. 진행할까요?'):
            self.robot.soft_stop()

    def _power_reset(self):
        if self._ask('전원 리셋 — 팔이 떨어짐', 'MotionCtrl_1(0x02)을 보냅니다. 관절 힘이 풀려 팔이 떨어집니다.\n'
                                         '팔을 손으로 받친 뒤 누르세요. 진행할까요?'):
            self.robot.power_reset()

    def closeEvent(self, e):
        self.robot.emergency_hold('운영자 창 닫힘'); super().closeEvent(e)

    def _refresh(self):
        s, r = self.snap, self.robot
        if time.monotonic() - getattr(self, '_snap_t', 0) > 0.5: set_chip(self.chips['conn'], '워커 응답 없음', 'err')
        elif not s.get('connected'): set_chip(self.chips['conn'], '끊김', 'err')
        elif s.get('stale'): set_chip(self.chips['conn'], f'지연 {s["age_s"]:.1f}s', 'err')
        else: set_chip(self.chips['conn'], '연결됨', 'ok')
        m = s.get('ctrl_mode', -1)
        set_chip(self.chips['mode'], MODE_NAMES.get(m, '—'), 'live' if m == 1 else 'warn' if m == 2 else 'off')
        if r.state == 'ESTOP': set_chip(self.chips['err'], '비상정지', 'err')
        elif s.get('err_code'): set_chip(self.chips['err'], f'오류 {s["err_code"]}', 'err')
        elif s.get('connected') and s.get('arm_status', 0) not in (0, -1):
            set_chip(self.chips['err'], ARM_STATUS_NAMES.get(s['arm_status'], str(s['arm_status'])), 'err')
        elif r.state == 'SAFE_STOP': set_chip(self.chips['err'], '안전정지', 'warn')
        else: set_chip(self.chips['err'], ROBOT_KO.get(r.state, r.state), 'ok')
        v = self.vis
        if v is None or v.get('error'): set_chip(self.chips['cam'], '없음', 'err')
        else: set_chip(self.chips['cam'], 'MOCK' if v['source'] == 'MOCK' else 'LIVE', 'warn' if v['source'] == 'MOCK' else 'live')
        set_chip(self.live_chip, '● ' + self.chips['cam'].text(), self.chips['cam'].property('chip'))
        rt = self._rms_text()
        has_T = bool(self.store.data.get('T_ee_cam'))
        set_chip(self.chips['cal'], f'RMS {rt}' if rt else ('MOCK 고정' if self.mock else '저장됨') if has_T else '미완료',
                 'ok' if rt or (has_T and not self.mock) else 'warn')
        cs = self.cycle.state
        set_chip(self.chips['cyc'], STATE_KO.get(cs, cs), 'err' if cs == 'SAFE_STOP' else 'warn' if cs == 'PAUSED' else 'live' if cs != 'IDLE' else 'off')
        set_chip(self.count_chip, f'처리 {self.cycle.count}', 'ok')
        hb = self.store.data.get('hand_block', True); self.hand_chip.setVisible(not hb)
        if self.hand_cb.isChecked() != hb: self.hand_cb.blockSignals(True); self.hand_cb.setChecked(hb); self.hand_cb.blockSignals(False)
        cont = self.store.data.get('continuous', False); self.cont_cb.setEnabled(not self.cycle.running)
        if self.cont_cb.isChecked() != cont: self.cont_cb.blockSignals(True); self.cont_cb.setChecked(cont); self.cont_cb.blockSignals(False)

        latched = r.state == 'ESTOP'
        self.estop_btn.setText('비상정지 · 유지 중' if latched else '비상정지')
        if bool(self.estop_btn.property('latched')) != latched: self.estop_btn.setProperty('latched', latched); repolish(self.estop_btn)

        for i in range(6):
            q = s['joints'][i]; lo, hi = LIMITS[i]
            self.jlbl[i].setText(f'{q:7.2f}°' if s.get('connected') else '—')
            self.jbar[i].setValue(int(np.clip((q - lo) / (hi - lo), 0, 1) * 1000))
        self.grip_lbl.setText(f'{s["gripper_mm"]:.1f} mm' if s.get('connected') else '—')
        p = s['pose']
        self.pose_lbl.setText(f'X {p[0]:7.1f}  Y {p[1]:7.1f}  Z {p[2]:7.1f}   RX {p[3]:6.1f}  RY {p[4]:6.1f}  RZ {p[5]:6.1f}'
                              if s.get('connected') else '—')
        set_chip(self.robot_chip, ROBOT_KO.get(r.state, r.state), {'READY': 'live', 'MOVING': 'live', 'SAFE_STOP': 'warn'}.get(r.state, 'err'))
        self.warn_box.setVisible(r.state != 'READY' and r.state != 'MOVING')
        self.warn_lbl.setText(r.msg or '')

        cyc_idle = not self.cycle.running
        busy = self._busy()
        cal_run = self.he.running or self.wiz.he.running
        manual_ok = self._manual_ok()
        for b in self.manual + list(self.pose_move.values()): b.setEnabled(manual_ok)
        if self._cjog and r.state not in ('READY', 'MOVING'): self._cjog_stop(r.state)     # 비상정지·안전정지
        for b in self.cjog_btns: b.setEnabled(manual_ok or self._cjog is not None)      # 누른 버튼을 끄면 Qt 가 released 를 냄
        self.can_btn.setEnabled(r.state in ('SAFE_STOP', 'READY') and cyc_idle and not cal_run and s.get('connected', False))
        conn = bool(s.get('connected'))
        for b, ok in zip(self.he_btns, (conn, bool(self.he.start), bool(self.he.poses) and r.state == 'READY',
                                        len(self.he.samples) >= handeye.MIN_SAMPLES)):
            b.setEnabled(ok and not busy)
        self.he_force.setEnabled(not busy and bool(self.he.best and self.he.best.get('weak')) and not self.he.saved)
        self.he_clear.setEnabled(not busy and bool(self.he.samples)); self.he_stop.setEnabled(self.he.running); self.he_check.setEnabled(conn and not busy)
        off = self.he.start_offset()
        self.he_home.setEnabled(not busy and r.state == 'READY' and off is not None and off > handeye.JOINT_TOL_DEG)
        self.release_btn.setVisible(latched); self.top_release.setVisible(latched)
        # 상단바 [CAN 모드 전환]: 늘 보임(유지 중에는 [정지 해제]가 대신). 켜지는 조건은 대시보드 버튼과 같고, 안전정지 복구는 예전 그대로
        self.top_can.setVisible(not latched); self.top_can.setEnabled(self.can_btn.isEnabled() or (r.state == 'SAFE_STOP' and bool(s.get('connected'))))   # 복구는 예전처럼 늘 가능
        self.top_can.setText('CAN 모드 전환 (복구)' if r.state == 'SAFE_STOP' else 'CAN 모드 전환')
        for b in (self.soft_btn, self.reset_btn): b.setEnabled(not busy and s.get('connected', False))
        self.kiosk_btn.setEnabled(not cal_run and not self.grasp.active)
        miss = self.store.missing_for_cycle()
        self.miss_lbl.setText(('시작 전 필요: ' + ', '.join(miss)) if miss else ''); self.miss_lbl.setVisible(bool(miss))
        self.pause_btn.setEnabled(cs not in ('IDLE', 'SAFE_STOP', 'PAUSED'))
        self.start_btn.setEnabled(cs in ('IDLE', 'SAFE_STOP', 'PAUSED') and not cal_run
                                  and self._cjog is None and r.state != 'MOVING'        # 조그 중에는 사이클 시작 안 됨
                                  and not self.grasp.active)                            # 파지 시험 중에도
        self._refresh_grasp()
        self._refresh_wiz()
        for b in self.pose_save + self.cal_btns: b.setEnabled(not busy and bool(s.get('connected')))
        self.cal_tfix.setEnabled(not busy and bool(self.store.data.get('T_ee_cam')))
        self.cal_reset_btn.setEnabled(not busy)
