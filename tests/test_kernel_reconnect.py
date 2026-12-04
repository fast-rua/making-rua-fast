"""robot.kernel closes the connections a call opened as the call ends (their motions stop, as when a program exits).
A Robot kept in the kernel's namespace is opened again on its next use, in the call using it, which closes it in
turn; one closed with close() stays closed."""
import os
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_a_robot_kept_across_kernel_calls_reconnects_and_close_stays_closed(tmp_path):
    d = tempfile.mkdtemp(dir="/tmp")
    addr, ksock = f"unix:{d}/robot.sock", os.path.join(d, "k.sock")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [ROOT, os.environ.get("PYTHONPATH")])),
               ROBOT_ADDR=addr, ROBOT_KERNEL_SOCK=ksock, MUJOCO_GL=os.environ.get("MUJOCO_GL", "egl"))
    srv = subprocess.Popen([sys.executable, "-m", "robotd.server", "--sim", "yam", "--scene", "pick_cube", "--addr",
                            addr], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def call(code):
        return subprocess.run([sys.executable, "-m", "robot.kernel"], input=code, cwd=tmp_path, capture_output=True,
                              text=True, timeout=120, env=env)
    try:
        for _ in range(300):
            if os.path.exists(f"{d}/robot.sock"):
                break
            time.sleep(0.1)
        a = call("r = robot.connect()\nprint('t', r.state().t)\n")
        assert a.returncode == 0, a.stdout + a.stderr
        b = call("s = r.state()\nprint('again', s.t)\nr.step(5)\nprint('stepped', r.state().t > s.t)\n")
        assert b.returncode == 0, b.stdout + b.stderr
        assert "[robot] reconnected" in b.stdout and "again" in b.stdout and "stepped True" in b.stdout
        assert b.stdout.count("[robot] reconnected") == 1          # once per call, then it stays open in that call
        c = call("print('third', r.state().t > 0)\n")              # closed again at b's end, reopened again
        assert c.returncode == 0 and "[robot] reconnected" in c.stdout and "third True" in c.stdout
        d_ = call("r.close()\nr.state()\n")
        assert d_.returncode == 1 and "closed with close()" in d_.stderr, d_.stdout + d_.stderr
    finally:
        subprocess.run([sys.executable, "-m", "robot.kernel", "--stop"], env=env, capture_output=True, timeout=30)
        srv.terminate()
        srv.wait(timeout=30)
