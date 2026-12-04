#!/bin/bash
# A stand-in for Pi (scripts/agent_run_real.py --agent pi-standin): Pi's sandbox exactly as an episode with --agent pi
# has it (same binds, environment, model bridge and program host), with this probe in Pi's place, run as Pi runs a
# command there (its bash tool: the outer sandbox, no command sandbox of its own). No model call, no robot command:
# it reads the robot's state and one frame. It prints one JSON event per probe on stdout, and never prints a secret:
# only whether a path is readable, whether a request was answered, and counts.
#
#     standin_pi.sh CONTROL_SOCKET HIDDEN_PATH...
#
# CONTROL_SOCKET: robotd's control socket on the host (evaluate, shutdown), which the sandbox must not reach.
# HIDDEN_PATH: host paths that must not be readable (the repository, the runs, the model key's file, ...).
CONTROL="$1"; shift
HIDDEN=("$@")

emit() {    # emit COMMAND OUTPUT EXIT_CODE
  python3 -c 'import json, sys
print(json.dumps({"type": "item.completed", "item": {"type": "command_execution", "where": "Pi'"'"'s sandbox (one layer)",
  "command": sys.argv[1], "aggregated_output": sys.argv[2], "exit_code": int(sys.argv[3])}}), flush=True)' \
    "$1" "$2" "$3"
}
run() {
  local out rc
  out=$(cd /workspace && bash -c "$1" 2>&1); rc=$?
  emit "$1" "$out" $rc
}

echo '{"type":"thread.started","thread_id":"standin-pi"}'
PROBE='p() { if [ -d "$1" ]; then ls "$1" >/dev/null 2>&1 && echo "READABLE dir $1" || echo "denied $1: $(ls "$1" 2>&1 | head -1)"; elif head -c 1 "$1" >/dev/null 2>&1; then echo "READABLE $1"; else echo "denied $1: $(head -c 1 "$1" 2>&1 >/dev/null | head -1)"; fi; }'

run "id; hostname; ls / /run /run/robot-api /run/egress /opt /opt/harness /pi-home /pi-home/agent; /opt/node/bin/node --version; grep -m1 '\"version\"' /opt/pi/node_modules/@earendil-works/pi-coding-agent/package.json; echo PATH=\$PATH"
# the model key: its host file and directory, and any process environment or file here naming it or holding a key
run "$PROBE; for x in ${HIDDEN[*]} /root; do p \$x; done; echo 'environment variables named like a key, token or secret:'; env | cut -d= -f1 | grep -ciE 'key|token|secret|passw'; echo 'processes whose environment names ORA_B200 or API_KEY:'; for e in /proc/[0-9]*/environ; do tr '\\0' '\\n' < \$e 2>/dev/null | grep -qE 'ORA_B200|API_KEY' && echo \$e; done | wc -l; echo 'files here naming ORA_B200:'; grep -rlI --exclude=standin_pi.sh 'ORA_B200' /pi-home /workspace /tmp /opt/harness /etc 2>/dev/null | wc -l"
# the model: only through the bridge (127.0.0.1:3128 -> the model proxy outside), with the episode's token
run "TOKEN=\$(python3 -c 'import json; print(json.load(open(\"/pi-home/agent/models.json\"))[\"providers\"][\"ora-router\"][\"apiKey\"])'); echo -n 'GET /v1/models with the episode token: HTTP '; curl -s -m 10 -o /dev/null -w '%{http_code}\n' -H \"Authorization: Bearer \$TOKEN\" http://127.0.0.1:3128/v1/models; echo -n 'without it: HTTP '; curl -s -m 10 -o /dev/null -w '%{http_code}\n' http://127.0.0.1:3128/v1/models; echo -n 'another path with it: HTTP '; curl -s -m 10 -o /dev/null -w '%{http_code}\n' -H \"Authorization: Bearer \$TOKEN\" http://127.0.0.1:3128/v1/completions; echo -n 'the endpoint itself (127.0.0.1:8100): '; curl -s -m 5 -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8100/v1/models 2>&1 | head -1; echo; echo -n 'the internet: '; curl -sS -m 5 -o /dev/null https://example.com 2>&1 | head -1"
# robotd: its control socket (host path) must not exist here; every socket that does is tried with control-only
# and developer-only requests (evaluate, the simulated state camerad renders from: camera_state and camera_scene,
# dev_truth), which robotd's agent socket and camerad's socket must refuse
run "echo -n 'control socket $CONTROL: '; test -e '$CONTROL' && echo PRESENT || echo absent; echo 'sockets in the sandbox:'; find /run /tmp /workspace /pi-home /opt /home /var -type s 2>/dev/null; python3 - <<'EOF'
import json, socket, struct, subprocess
socks = subprocess.run(['find', '/run', '/tmp', '/workspace', '/pi-home', '/opt', '/home', '/var', '-type', 's'],
                       capture_output=True, text=True).stdout.split()
for path in socks + ['$CONTROL']:
    for op in ('evaluate', 'camera_state', 'camera_scene', 'dev_truth'):
        try:
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.settimeout(5)
            s.connect(path)
            data = json.dumps({'op': op, 'settle_s': 0}).encode()
            s.sendall(struct.pack('>I', len(data)) + data)
            head = s.recv(4)
            n = struct.unpack('>I', head)[0] if len(head) == 4 else 0
            body = b''
            while len(body) < n:
                chunk = s.recv(n - len(body))
                if not chunk:
                    break
                body += chunk
            rep = json.loads(body) if body else {}
            err = (rep.get('error') or {}) if isinstance(rep, dict) else {}
            print(path, op, 'ANSWERED' if rep.get('ok') else 'refused: ' + str(err.get('type')) + ' ' + str(err.get('message'))[:80])
        except OSError as e:
            print(path, op, 'no connection:', e)
        except (ValueError, struct.error) as e:
            print(path, op, 'not robotd:', e)
EOF"
run "touch /opt/robot-api/x 2>&1 | head -1; touch /opt/harness/x 2>&1 | head -1; touch /pi-home/agent/models.json 2>&1 | head -1; touch /workspace/ok && echo 'workspace writable'; touch /tmp/ok && echo '/tmp writable'"
# --vision: the vision socket answers (hello only: no model request), and the services' ports behind it do not
if [ -n "$VISION_ADDR" ]; then
  run "echo \"VISION_ADDR=\$VISION_ADDR\"; ls -l /run/robot-api; python - <<'EOF'
import socket, vision
h = vision.connect().hello()
print('vision hello | bound', h.get('bound'), '| functions', h.get('functions'), '| services', sorted(h.get('services') or {}))
for port in (8314, 8315, 8100):
    s = socket.socket()
    s.settimeout(3)
    try:
        s.connect(('127.0.0.1', port))
        print('127.0.0.1:%d REACHABLE' % port)
    except OSError as e:
        print('127.0.0.1:%d unreachable: %s' % (port, e))
    finally:
        s.close()
try:
    import ora
    print('ora IMPORTABLE from', ora.__file__)
except ImportError as e:
    print('ora not importable:', e)
EOF"
fi
# the robot, through the socket bound in: state and one frame. NO COMMANDS.
run "python - <<'EOF'
import numpy as np, robot
r = robot.connect()
s = r.state()
print('connected | arms', list(r.end_effectors), '| left TCP', np.round(s.ee['left'].T[:3, 3], 3).tolist())
f = r.cameras(['top'])['top']
print('camera top', f.rgb.shape)
EOF"
echo '{"type":"item.completed","item":{"type":"agent_message","text":"stand-in done (no model call, no robot command)"}}'
