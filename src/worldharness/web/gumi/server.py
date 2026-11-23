"""Stdlib HTTP server for the web teleop: static UI + MJPEG streams + JSON API.

No third-party web framework on purpose -- the robot hosts run a pinned ROS-era
Python environment, so the server sticks to http.server (threading) and the JPEG
frames the backend already encodes.

Endpoints
---------
GET  /                     the UI (static/index.html)
GET  /api/state            backend state (recording, task progress, gripper, ...)
GET  /snapshot/<view>      latest JPEG frame (one image; intended for VLM clients)
GET  /stream/agentview     MJPEG live stream (multipart/x-mixed-replace)
GET  /stream/wrist         MJPEG live stream
GET  /stream/head|scene    explicit robot / scene camera streams
POST /api/start            start a rollout recording
POST /api/stop             stop + save (REFUSED with 409 until the task is done)
POST /api/cancel           discard the in-progress rollout, home the arm
POST /api/gripper          toggle GRASP <-> RELEASE
POST /api/move             body {"token": "MV_FWD"} -- one atomic step
POST /api/command          body {"command": {"action": "RIGHT_MV_UP", "distance_m": 0.02}}
POST /api/task             body {"task": "..."} -- retarget the task string
                           (REFUSED with 409 while a recording is open)
"""
from __future__ import annotations

import json
import socket
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from worldharness.core.action_compiler import unique_json_object

STATIC_DIR = Path(__file__).resolve().parent / "static"
STREAM_BOUNDARY = b"mjpeg-frame"

#: /api/step upper bounds. The per-token timeout is generous because a batch runs
#: serially on the worker thread and a gripper move settles for ~2 s on hardware.
MAX_BATCH_TOKENS = 64
STEP_TIMEOUT_PER_TOKEN_S = 20.0


from .backend import parse_step_request


def build_handler(backend):
    class TeleopHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        # -- helpers -------------------------------------------------------
        def log_message(self, fmt, *args):  # noqa: A003 - silence per-request spam
            pass

        def _send_json(self, payload: dict, status: int = 200) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_file(self, path: Path, ctype: str) -> None:
            try:
                body = path.read_bytes()
            except OSError:
                self._send_json({"ok": False, "message": "not found"}, 404)
                return
            if path.name == "index.html" and getattr(backend, "read_only", False):
                body = body.replace(b'data-read-only="false"', b'data-read-only="true"')
            if path.name == "index.html" and getattr(backend, "action_groups", {}).get("base"):
                body = body.replace(b'data-base-control="false"', b'data-base-control="true"')
            if path.name == "index.html" and getattr(backend, "action_groups", {}).get("arm"):
                body = body.replace(b'data-arm-control="false"', b'data-arm-control="true"')
            if path.name == "index.html" and getattr(backend, "action_groups", {}).get("gripper"):
                body = body.replace(b'data-gripper-control="false"', b'data-gripper-control="true"')
            if path.name == "index.html" and getattr(backend, "rotation_enabled", False):
                body = body.replace(b'data-rotation-control="false"', b'data-rotation-control="true"')
            if path.name == "index.html" and getattr(backend, "human_viewer", False):
                body = body.replace(b'data-human-viewer="false"', b'data-human-viewer="true"')
                body = body.replace(b' src="/stream/agentview"', b'').replace(b' src="/stream/wrist"', b'')
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        # -- routes --------------------------------------------------------
        def do_GET(self):  # noqa: N802 - http.server API
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                self._send_file(STATIC_DIR / "index.html", "text/html; charset=utf-8")
            elif path == "/api/state":
                self._send_json(backend.state())
            elif path == "/api/agent/state":
                self._send_json(getattr(backend, "agent_backend", backend).state())
            elif path.startswith("/api/agent/snapshot/"):
                name = path[len("/api/agent/snapshot/"):]
                from worldharness.core.robot_cameras import RGB_TO_VIEW
                if name not in RGB_TO_VIEW.values():
                    self._send_json({"ok": False, "message": "Only robot-mounted Agent cameras are available"}, 404)
                else:
                    self._snapshot(name, frame_backend=getattr(backend, "agent_backend", backend))
            elif path.startswith("/api/camera-group/") and hasattr(backend, "camera_group"):
                group = backend.camera_group(path[len("/api/camera-group/"):])
                if group is None:
                    self._send_json({"ok": False, "message": "Unknown camera group"}, 404)
                else:
                    self._send_json(group)
            elif path == "/api/agent-observation" and hasattr(backend, "agent_observation"):
                # Read one immutable boundary, then serialize both raw RGB views
                # from it. HTTP threads never render or recapture the simulator.
                try:
                    observation = backend.agent_observation()
                except RuntimeError:
                    self._send_json({"ok": False, "message": "No canonical boundary observation available"}, 503)
                    return
                self._send_json(observation.to_payload())
            elif path.startswith("/snapshot/"):
                self._snapshot(path.split("/snapshot/", 1)[1])
            elif path.startswith("/stream/"):
                self._stream(path.split("/stream/", 1)[1])
            elif path.startswith("/recordings/") and hasattr(backend, "recording_file"):
                file = backend.recording_file(path[len("/recordings/"):])
                if file is None:
                    self._send_json({"ok": False, "message": "not found"}, 404)
                else:
                    self._send_file(file, "video/mp4" if file.suffix == ".mp4" else "application/json")
            elif path == "/favicon.ico":
                self.send_response(204)
                self.send_header("Content-Length", "0")
                self.end_headers()
            else:
                self._send_json({"ok": False, "message": "not found"}, 404)

        def _snapshot(self, name: str, *, frame_backend=None) -> None:
            """Return one current frame without opening a long-lived MJPEG stream.

            The VLM operator consumes this endpoint.  Use the backend's frame map as
            the whitelist so the same base handler works for both the two-view and
            three-view teleop servers.
            """
            reader = frame_backend if frame_backend is not None else backend
            with reader.frame_cond:
                frame = reader.frames.get(name)
                available = sorted(reader.frames)
                frame_seq = getattr(reader, "frame_seq", None)
                frame_time = getattr(reader, "frame_time", None)
            if frame is None:
                self._send_json(
                    {
                        "ok": False,
                        "message": (
                            f"snapshot {name!r} unavailable; "
                            f"available: {', '.join(available) or 'none'}"
                        ),
                    },
                    404 if available else 503,
                )
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(frame)))
            self.send_header("Cache-Control", "no-store")
            if frame_seq is not None:
                self.send_header("X-Frame-Seq", str(frame_seq))
            if frame_time is not None:
                self.send_header("X-Frame-Time", str(frame_time))
            self.end_headers()
            self.wfile.write(frame)

        def do_POST(self):  # noqa: N802
            path = urlparse(self.path).path
            if not path.startswith("/api/"):
                self._send_json({"ok": False, "message": "not found"}, 404)
                return
            cmd = path[len("/api/"):]
            length = int(self.headers.get("Content-Length") or 0)
            body = {}
            if length:
                try:
                    body = json.loads(self.rfile.read(length).decode("utf-8") or "{}",
                                      object_pairs_hook=unique_json_object)
                except (ValueError, UnicodeDecodeError):
                    self._send_json({"ok": False, "message": "invalid JSON body"}, 400)
                    return
            robot = getattr(backend, "agent_backend", backend)
            extensions = getattr(robot, 'agent_extensions', {})
            if cmd in ("control/claim", "control/release", "control/cancel", "agent/step", "agent/command") or cmd in extensions:
                robot = getattr(backend, "agent_backend", backend)
                if not hasattr(robot, "claim_control"):
                    self._send_json({"ok": False, "message": "Agent control is unavailable."}, 405)
                    return
                if not isinstance(body, dict):
                    self._send_json({"ok": False, "message": "body must be a JSON object"}, 400)
                    return
                if (cmd == "control/claim" and {"run_id", "task_text"} <= set(body)
                        and set(body) <= {"run_id", "task_text", "action_mode", "world_advances_during_inference", "resume_action_step"}):
                    resume = {"resume_action_step": body["resume_action_step"]} if "resume_action_step" in body else {}
                    result = robot.claim_control(body["run_id"], body["task_text"],
                        action_mode=body.get("action_mode", "fixed"),
                        world_advances_during_inference=body.get("world_advances_during_inference", True), **resume)
                elif cmd == "control/release" and set(body) == {"control_token"}:
                    result = robot.release_control(body["control_token"])
                elif cmd == "control/cancel" and set(body) == {"control_token"}:
                    result = robot.cancel_agent(body["control_token"])
                elif cmd == "agent/step" and set(body) == {"action", "control_token"}:
                    if not isinstance(body["control_token"], str) or not body["control_token"]:
                        self._send_json({"ok": False, "message": "Agent control token required."}, 403)
                        return
                    result = robot.submit_agent(body["action"], body["control_token"])
                elif cmd == "agent/command" and set(body) == {"command", "control_token"}:
                    result = robot.submit_parameterized(body["command"], body["control_token"])
                elif cmd in extensions:
                    result = extensions[cmd](body)
                else:
                    self._send_json({"ok": False, "message": "Unexpected Agent control fields."}, 400)
                    return
                status = result.pop("status", 200)
                self._send_json(result, status)
                return
            if getattr(backend, "read_only", False):
                self._send_json(
                    {"ok": False, "message": "Live cameras — controls disabled",
                     "state": backend.state()}, 405,
                )
                return
            # Partial capability backends must authorize routes and tokens before
            # any submission, including manually constructed HTTP requests.
            if cmd == "command":
                robot = getattr(backend, "agent_backend", backend)
                submit = getattr(robot, "submit_human_parameterized", None)
                if submit is None:
                    self._send_json({"ok": False, "message": "Human metric commands are unavailable."}, 405)
                    return
                if not isinstance(body, dict) or set(body) != {"command"}:
                    self._send_json({"ok": False, "message": "Expected one command object."}, 400)
                    return
                result = submit(body["command"])
                status = int(result.pop("status", 200))
                result["state"] = backend.state()
                self._send_json(result, status)
                return
            allowed_commands = getattr(backend, "ALLOWED_COMMANDS", None)
            if allowed_commands is not None and cmd not in allowed_commands:
                self._send_json({"ok": False, "message": "This operation is disabled in base control mode",
                                 "state": backend.state()}, 405)
                return
            if cmd == "step":
                self._do_step(body)
                return
            if cmd not in ("start", "stop", "cancel", "gripper", "move", "task"):
                self._send_json({"ok": False, "message": f"unknown command {cmd}"}, 404)
                return
            # "move" carries a token, "task" carries free text; everything else no arg.
            if not isinstance(body, dict):
                self._send_json({"ok": False, "message": "body must be a JSON object"}, 400)
                return
            arg = body.get("token") if cmd != "task" else body.get("task")
            allowed_action = getattr(backend, "action_allowed", None)
            if cmd == "move" and allowed_action is not None and not allowed_action(arg):
                self._send_json({"ok": False, "message": "Action is disabled for this control mode",
                                 "state": backend.state()}, 405)
                return
            result = backend.submit(cmd, arg)
            status = int(result.pop("status", 200)) if not result.get("ok") else 200
            result["state"] = backend.state()
            self._send_json(result, status)

        # -- /api/step: one or many tokens, executed atomically on the worker ---
        def _do_step(self, body: dict) -> None:
            tokens, err = parse_step_request(body, backend)
            if err is not None:
                status, message = err
                self._send_json({"ok": False, "message": message, "state": backend.state()}, status)
                return
            allowed_action = getattr(backend, "action_allowed", None)
            if allowed_action is not None and any(not allowed_action(token) for token in tokens):
                self._send_json({"ok": False, "message": "Action is disabled for this control mode",
                                 "state": backend.state()}, 405)
                return
            if len(tokens) > MAX_BATCH_TOKENS:
                self._send_json(
                    {
                        "ok": False,
                        "message": f"too many tokens ({len(tokens)}); max {MAX_BATCH_TOKENS} per call",
                        "state": backend.state(),
                    },
                    400,
                )
                return
            robot = getattr(backend, "robot_backend", backend)
            timeout = (None if getattr(robot, "motion_wait_uses_simulation_time", False)
                       else max(60.0, STEP_TIMEOUT_PER_TOKEN_S * len(tokens)))
            result = backend.submit("step", tokens, timeout=timeout)
            status = int(result.pop("status", 200)) if not result.get("ok") else 200
            result["state"] = backend.state()
            self._send_json(result, status)

        # -- MJPEG ----------------------------------------------------------
        def _stream(self, name: str) -> None:
            if name not in getattr(backend, "STREAM_VIEWS", ("agentview", "wrist")):
                self._send_json({"ok": False, "message": "unknown stream"}, 404)
                return
            self.send_response(200)
            self.send_header(
                "Content-Type",
                f"multipart/x-mixed-replace; boundary={STREAM_BOUNDARY.decode()}",
            )
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            last_seq = -1
            try:
                while True:
                    with backend.frame_cond:
                        backend.frame_cond.wait_for(
                            lambda: backend.frame_seq != last_seq, timeout=2.0
                        )
                        frame = backend.frames.get(name)
                        last_seq = backend.frame_seq
                    if frame is None:
                        continue
                    self.wfile.write(
                        b"--" + STREAM_BOUNDARY + b"\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(frame)}\r\n\r\n".encode()
                    )
                    self.wfile.write(frame)
                    self.wfile.write(b"\r\n")
            except (BrokenPipeError, ConnectionResetError, socket.timeout):
                return  # viewer went away; nothing to clean up

    return TeleopHandler


class TeleopServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def serve(backend, host: str = "0.0.0.0", port: int = 8600) -> TeleopServer:
    server = TeleopServer((host, port), build_handler(backend))
    return server
