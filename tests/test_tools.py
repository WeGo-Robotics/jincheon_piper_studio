"""tools/grasp_test.py 가 mock 에서 끝까지 도는지 (하드웨어 없음)."""
import os, subprocess, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(HERE, 'tools', 'grasp_test.py')


def run(*args):
    env = dict(os.environ, QT_QPA_PLATFORM='offscreen')
    return subprocess.run([sys.executable, TOOL, *args], capture_output=True, text=True, timeout=90, env=env)


def test_grasp_test_mock_end_to_end():
    p = run('--mock', '--yes')
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    assert '[9/9]' in p.stdout and '파지 OK' in p.stdout


def test_yes_only_with_mock():
    p = run('--yes')          # argparse 가 장치 열기 전에 거부
    assert p.returncode != 0 and 'mock' in p.stderr

