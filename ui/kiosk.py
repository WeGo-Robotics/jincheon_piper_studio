"""체험 화면 (일반 창, F11 전체화면, 흰 바탕 + 강조색 #B6DCD6). Ctrl+Shift+O → 운영자 화면.
[시작] 은 세션마다 한 번 운영자 확인("가드 설치·운영자 비상정지 위치 확인")에 체크해야 사이클을 시작합니다(README 운영 조건)."""
from PySide6.QtCore import Qt, QTimer, Signal, QEvent
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QWidget, QFrame, QLabel, QPushButton, QHBoxLayout, QVBoxLayout, QCheckBox, QLayout

from cycle import STEPS
from ui.operator import CameraView, to_qimage, repolish, CIRCLED

CONFIRM_TEXT = '가드 설치·운영자 비상정지 위치 확인'
ACCENT, TEAL, INK, SUB, LINE, PAGE, TINT, RED = '#B6DCD6', '#0E5A52', '#0B3F3A', '#5B6B6A', '#E1E8E7', '#F4F7F7', '#E8F4F2', '#C62828'
WARN = '#B45309'          # 주황 (흰 바탕 대비 5.0)


def kiosk_qss(k=1.0):
    """k: 글자·여백 배율 (1920×1080 = 1, 1280×800 ≈ 0.67). 대비: TEAL/흰 8.1, TEAL/ACCENT 5.5, SUB/흰 5.6, 흰/RED 5.6."""
    px = lambda v: f'{max(1, round(v * k))}px'
    return f"""
QWidget#kiosk {{ background: {PAGE}; font-family: "Pretendard", "Noto Sans KR", "Noto Sans CJK KR"; }}
QWidget#kiosk QLabel {{ color: {INK}; background: transparent; border: none; }}
QFrame#kCard {{ background: #ffffff; border: 1px solid {LINE}; border-radius: {px(28)}; }}
QLabel#kSmall {{ font-size: {px(20)}; font-weight: 700; color: {SUB}; }}
QLabel#kCount {{ font-size: {px(64)}; font-weight: 900; color: {TEAL}; }}
QLabel#kUnit {{ font-size: {px(24)}; font-weight: 700; color: {TEAL}; }}
QLabel#kMsg {{ font-size: {px(38)}; font-weight: 900; color: {INK}; }}
QWidget#kiosk QLabel#kWarn {{ color: {WARN}; font-size: {px(20)}; font-weight: 700; }}
QFrame#kDot {{ background: {ACCENT}; border: none; border-radius: 7px; }}
QWidget#kiosk QLabel[kstep] {{ border-radius: {px(22)}; font-size: {px(22)}; font-weight: 700; padding: {px(8)}; }}
QWidget#kiosk QLabel[kstep="todo"] {{ background: #ffffff; color: {SUB}; border: 1px solid {LINE}; }}
QWidget#kiosk QLabel[kstep="done"] {{ background: {TINT}; color: {TEAL}; border: 1px solid {ACCENT}; }}
QWidget#kiosk QLabel[kstep="now"]  {{ background: {TEAL}; color: #ffffff; border: {px(4)} solid {ACCENT}; font-size: {px(25)}; font-weight: 900; }}
QWidget#kiosk QLabel[kstep="stop"] {{ background: {RED}; color: #ffffff; border: {px(4)} solid #f3b5b5; font-size: {px(25)}; font-weight: 900; }}
QPushButton#kStart {{ background: {TEAL}; color: #ffffff; font-size: {px(36)}; font-weight: 900; border: none; border-radius: {px(26)}; min-height: {px(104)}; }}
QPushButton#kStart:pressed {{ background: {INK}; }}
QPushButton#kStart:disabled {{ background: {TINT}; color: {SUB}; }}
QPushButton#kStop {{ background: #ffffff; color: {TEAL}; font-size: {px(28)}; font-weight: 900; border: {px(3)} solid {TEAL}; border-radius: {px(26)}; min-height: {px(80)}; }}
QPushButton#kStop:pressed {{ background: {TINT}; }}
QPushButton#kEstop {{ background: {RED}; color: #ffffff; font-size: {px(26)}; font-weight: 900; border: none; border-radius: {px(22)}; min-height: {px(72)}; }}
QPushButton#kEstop:pressed {{ background: #a81f1f; }}
QPushButton#kEstop:disabled {{ background: #8e1b1b; color: #ffe3e3; }}
QFrame#kScrim {{ background: rgba(244, 247, 247, 225); border-radius: {px(28)}; }}
QFrame#kDialog {{ background: #ffffff; border: {px(3)} solid {ACCENT}; border-radius: {px(28)}; }}
QLabel#kDlgTitle {{ font-size: {px(34)}; font-weight: 900; color: {INK}; }}
QCheckBox#kCheck {{ font-size: {px(26)}; font-weight: 700; color: {INK}; spacing: {px(14)}; }}
QCheckBox#kCheck::indicator {{ width: {px(34)}; height: {px(34)}; border: {px(3)} solid {TEAL}; border-radius: {px(9)}; background: #ffffff; }}
QCheckBox#kCheck::indicator:checked {{ background: {TEAL}; border-color: {TEAL}; }}
QPushButton#kDlgStart {{ background: {TEAL}; color: #ffffff; font-size: {px(28)}; font-weight: 900; border: none; border-radius: {px(22)}; min-height: {px(76)}; padding: 0 {px(36)}; }}
QPushButton#kDlgStart:disabled {{ background: {TINT}; color: {SUB}; }}
QPushButton#kDlgCancel {{ background: #ffffff; color: {TEAL}; font-size: {px(26)}; font-weight: 700; border: {px(2)} solid {LINE}; border-radius: {px(22)}; min-height: {px(76)}; padding: 0 {px(30)}; }}
"""


def _label(text, name, align=None):
    l = QLabel(text); l.setObjectName(name)
    if align is not None: l.setAlignment(align)
    return l


def _card():
    f = QFrame(); f.setObjectName('kCard'); return f


class KioskWindow(QWidget):
    back_to_operator = Signal()

    def __init__(self, robot, camera, cycle):
        super().__init__()
        self.robot, self.cycle, self._confirmed, self._k = robot, cycle, False, None
        self.setObjectName('kiosk'); self.setAttribute(Qt.WA_StyledBackground, True)
        self.setWindowTitle('AI디지털배움터X진천군')
        self.resize(1280, 800); self.setMinimumSize(960, 600)   # 일반 창, 크기 조절 가능 (F11 전체화면)
        root = QVBoxLayout(self); self._root = root
        root.setSizeConstraint(QLayout.SetNoConstraint)     # 창 크기가 먼저, 글자 배율(_restyle)은 그 크기를 따라감 (1280×800 도 들어가게)

        head = QHBoxLayout(); head.setSpacing(24)
        cnt = _card(); cl = QVBoxLayout(cnt); cl.setContentsMargins(36, 14, 36, 14); cl.setSpacing(0)
        num = QHBoxLayout(); num.setSpacing(6)
        self.count = _label('0', 'kCount', Qt.AlignRight | Qt.AlignVCenter)
        num.addStretch(1); num.addWidget(self.count); num.addWidget(_label('개', 'kUnit', Qt.AlignBottom)); num.addStretch(1)
        cl.addWidget(_label('처리한 큐브', 'kSmall', Qt.AlignCenter)); cl.addLayout(num)
        head.addStretch(1); head.addWidget(cnt, 0, Qt.AlignVCenter)
        root.addLayout(head)

        mid = QHBoxLayout(); mid.setSpacing(24)
        # 카메라는 비율 유지(fit), 남는 폭은 흰 카드가 그대로 보임 → 레터박스 띠 없음 (트레이 ROI 가 잘리지 않게)
        self.cam_card = _card(); cv = QVBoxLayout(self.cam_card); cv.setContentsMargins(22, 18, 22, 22); cv.setSpacing(12)
        cap = QHBoxLayout(); cap.setSpacing(10); dot = QFrame(); dot.setObjectName('kDot'); dot.setFixedSize(14, 14)
        cap.addWidget(dot); cap.addWidget(_label('로봇의 눈 — 카메라', 'kSmall')); cap.addStretch(1)
        self.cam = CameraView(bg=PAGE, fg=SUB, keep_aspect=False, radius=20)
        self.hand_off = _label('손 감지 꺼짐 — 안전요원 확인', 'kWarn'); self.hand_off.setVisible(False)
        cv.addLayout(cap); cv.addWidget(self.cam, 1); cv.addWidget(self.hand_off)
        mid.addWidget(self.cam_card, 3)
        side = QVBoxLayout(); side.setSpacing(16)
        msgf = _card(); ml = QVBoxLayout(msgf); ml.setContentsMargins(28, 24, 28, 28); ml.setSpacing(8)
        self.msg = _label('시작 버튼을 눌러 주세요', 'kMsg', Qt.AlignCenter); self.msg.setWordWrap(True)
        ml.addWidget(_label('지금 로봇은', 'kSmall', Qt.AlignCenter)); ml.addWidget(self.msg, 1)
        self.start = QPushButton('시작'); self.start.setObjectName('kStart'); self.start.clicked.connect(lambda *_: self._start())
        self.stop = QPushButton('정지'); self.stop.setObjectName('kStop'); self.stop.clicked.connect(lambda *_: self.cycle.stop())
        self.estop = QPushButton('비상정지'); self.estop.setObjectName('kEstop'); self.estop.pressed.connect(self.robot.estop)
        for b in (self.start, self.stop, self.estop): b.setCursor(Qt.PointingHandCursor)
        self.why = _label('', 'kSmall', Qt.AlignCenter); self.why.setWordWrap(True)   # 시작이 꺼진 이유
        side.addWidget(msgf, 1); side.addWidget(self.start); side.addWidget(self.why); side.addWidget(self.stop); side.addSpacing(10); side.addWidget(self.estop)
        mid.addLayout(side, 1)
        root.addLayout(mid, 1)

        strip_card = _card(); strip = QHBoxLayout(strip_card); strip.setContentsMargins(16, 16, 16, 16); strip.setSpacing(12)
        self.steps = []
        for i, name in enumerate(STEPS):
            l = QLabel(f'{CIRCLED[i]}\n{name}'); l.setAlignment(Qt.AlignCenter); l.setProperty('kstep', 'todo')
            strip.addWidget(l, 1); self.steps.append(l)
        root.addWidget(strip_card)

        # 시작 전 운영자 확인: 카메라 카드 위에만 덮음(오른쪽 정지·비상정지는 계속 눌림), 모달 아님
        self.scrim = QFrame(self.cam_card); self.scrim.setObjectName('kScrim'); sl = QVBoxLayout(self.scrim)
        self.dialog = QFrame(); self.dialog.setObjectName('kDialog'); dl = QVBoxLayout(self.dialog)
        dl.setContentsMargins(40, 32, 40, 32); dl.setSpacing(18)
        self.confirm = QCheckBox(CONFIRM_TEXT); self.confirm.setObjectName('kCheck'); self.confirm.setCursor(Qt.PointingHandCursor)
        self.dlg_start = QPushButton('시작'); self.dlg_start.setObjectName('kDlgStart'); self.dlg_start.clicked.connect(lambda *_: self._confirm_start())
        cancel = QPushButton('취소'); cancel.setObjectName('kDlgCancel'); cancel.clicked.connect(lambda *_: self.scrim.hide())
        for b in (self.dlg_start, cancel): b.setCursor(Qt.PointingHandCursor)
        self.confirm.toggled.connect(lambda _: self._refresh())
        btns = QHBoxLayout(); btns.setSpacing(14); btns.addStretch(1); btns.addWidget(cancel); btns.addWidget(self.dlg_start)
        dl.addWidget(_label('시작 전 운영자 확인', 'kDlgTitle')); dl.addWidget(_label('오늘 처음 시작할 때 한 번 체크해 주세요.', 'kSmall'))
        dl.addSpacing(6); dl.addWidget(self.confirm); dl.addSpacing(6); dl.addLayout(btns)
        sl.addStretch(1); sl.addWidget(self.dialog, 0, Qt.AlignHCenter); sl.addStretch(1)
        self.scrim.hide(); self.cam_card.installEventFilter(self)
        self._restyle()

        QShortcut(QKeySequence('Ctrl+Shift+O'), self, activated=self.back_to_operator.emit)
        QShortcut(QKeySequence('F11'), self, activated=lambda: self.showNormal() if self.isFullScreen() else self.showFullScreen())
        camera.result.connect(lambda r: self.cam.set_image(to_qimage(r['frame'])))
        cycle.count_changed.connect(lambda n: self.count.setText(str(n)))
        cycle.message.connect(self.msg.setText)
        cycle.step_changed.connect(lambda _: self._refresh())
        cycle.state_changed.connect(lambda _: self._refresh())
        self._t = QTimer(self); self._t.timeout.connect(self._refresh); self._t.start(200)

    # ------------------------------------------------ 크기: 1280×800 ~ 1920×1080 에서 같은 비율로
    def _restyle(self):
        k = round(min(max(min(self.width() / 1920, self.height() / 1080), 0.5), 1.0), 2)
        if k == self._k: return
        self._k = k; self.setStyleSheet(kiosk_qss(k))
        m = round(40 * k); self._root.setContentsMargins(m, round(30 * k), m, round(30 * k)); self._root.setSpacing(round(22 * k))
        for l in self.steps: l.setMinimumHeight(round(104 * k))

    def resizeEvent(self, e):
        self._restyle(); super().resizeEvent(e)

    def eventFilter(self, obj, e):
        if obj is self.cam_card and e.type() == QEvent.Resize: self.scrim.setGeometry(self.cam_card.rect())
        return super().eventFilter(obj, e)

    # ------------------------------------------------ 시작 (세션마다 한 번 운영자 확인)
    def _start(self):
        if self._confirmed: return self.cycle.start()
        self.confirm.setChecked(False); self.scrim.setGeometry(self.cam_card.rect()); self.scrim.show(); self.scrim.raise_(); self._refresh()

    def _confirm_start(self):
        if not (self.confirm.isChecked() and self.start.isEnabled()): return
        self._confirmed = True; self.scrim.hide(); self.cycle.start()

    def _why_off(self, st):
        if st not in ('IDLE', 'PAUSED'):
            return '안전정지됨 — 담당자가 운영자 화면에서 확인' if st == 'SAFE_STOP' else ''
        r = self.robot.state
        if r == 'ESTOP': return '비상정지 해제 필요 (담당자)'
        if not self.robot.last.get('connected'): return '로봇 연결 없음 — CAN 확인 (담당자)'
        if r == 'MOVING': return '로봇이 다른 동작 중'
        return '로봇 준비 안 됨 — 운영자 화면에서 [CAN 모드 전환]'

    def _refresh(self):
        st, step = self.cycle.state, self.cycle.step
        for i, l in enumerate(self.steps):
            k = 'todo'
            if step and i + 1 == step: k = 'stop' if st in ('SAFE_STOP', 'PAUSED') else 'now'
            elif step and i + 1 < step: k = 'done'
            l.setText(f'{"✓" if k == "done" else CIRCLED[i]}\n{STEPS[i]}')
            if l.property('kstep') != k: l.setProperty('kstep', k); repolish(l)
        # 안전정지·비상정지 뒤에는 체험 화면에서 다시 시작하지 않음 (담당자가 운영자 화면에서 확인·CAN 모드 전환 후 정지 → 시작)
        self.start.setText('재개' if st == 'PAUSED' else '시작')
        self.start.setEnabled(st in ('IDLE', 'PAUSED') and self.robot.state == 'READY')
        if not self.start.isEnabled(): self.scrim.hide()
        self.why.setText('' if self.start.isEnabled() else self._why_off(st))
        self.dlg_start.setEnabled(self.confirm.isChecked() and self.start.isEnabled())
        latched = self.robot.state == 'ESTOP'
        self.estop.setEnabled(not latched); self.estop.setText('비상정지됨 — 담당자를 불러 주세요' if latched else '비상정지')
        self.count.setText(str(self.cycle.count))
        self.hand_off.setVisible(not self.cycle.store.data.get('hand_block', True))     # 손 감지 정지 꺼짐 (운영자 화면 스위치)
