"""Browser display for infer_policy's CPU MuJoCo/ONNX loop; no GLFW or stdin."""
from queue import Empty, Queue

import viser
from mjviser import ViserMujocoScene


class BrowserViewer:
    def __init__(self, model, data, policy, port=8081):
        self.data, self.policy = data, policy
        self._keys = Queue()
        self._running = True
        self.paused = True
        self.server = viser.ViserServer(host="0.0.0.0", port=port, label="MicroDuck ONNX")
        try:
            self.server.scene.set_up_direction("+z")
            self.scene = ViserMujocoScene(self.server, model, num_envs=1)
            self.scene.geom_groups_visible = [True, False, False, False, False, False]
            self.scene.create_scene_gui(camera_distance=0.9)
            self.scene.refresh_visualization()
            with self.server.gui.add_folder("Simulation"):
                self._play = self.server.gui.add_button("Play / Pause")
                self._play.on_click(lambda _: self._keys.put("__pause"))
                self._status = self.server.gui.add_text("Status", initial_value="Paused", disabled=True)
                self._policy = self.server.gui.add_text("Policy", initial_value=policy.current_policy, disabled=True)
                self._command = self.server.gui.add_text("Velocity command", initial_value="0, 0, 0", disabled=True)
                self.server.gui.add_markdown("Starts paused. Press Play, then use the buttons below. Stop and settle before a skill. Close the process with Ctrl+C in tmux.")
            with self.server.gui.add_folder("Walk / stand"):
                for label, key in (("Forward", "up"), ("Backward", "down"),
                                   ("Left", "left"), ("Right", "right"),
                                   ("Turn left", "a"), ("Turn right", "e"),
                                   ("Stop / stand", " ")):
                    self._button(label, key)
            with self.server.gui.add_folder("Skills"):
                self._button("Sit / stand", "y", policy.sit_session is not None)
                self._button("Ground pick", "g", policy.ground_pick_session is not None)
                self._button("Kick left", "k", "kick_left" in policy.behavior_sessions)
                self._button("Kick right", "l", "kick_right" in policy.behavior_sessions)
                self._button("Forward roll", "r", "roulade" in policy.behavior_sessions)
                self._button("Push once", "p")
            self.sync()
            print(f"\nBrowser viewer: http://<server-IP>:{self.server.get_port()} (starts paused)", flush=True)
        except BaseException:
            self.server.stop()
            raise

    def _button(self, label, key, enabled=True):
        button = self.server.gui.add_button(label, disabled=not enabled)
        button.on_click(lambda _, k=key: self._keys.put(k))

    def get_keys(self):
        # Callbacks only enqueue commands: all policy/physics mutations stay on
        # the simulation thread. Do not mutate qpos from a Viser callback.
        keys = []
        while True:
            try:
                key = self._keys.get_nowait()
            except Empty:
                break
            if key == "__pause":
                self.paused = not self.paused
            else:
                keys.append(key)
        return keys

    def sync(self):
        self.scene.update_from_mjdata(self.data)
        self._status.value = "Paused" if self.paused else "Running"
        self._policy.value = self.policy.current_policy
        self._command.value = ", ".join(f"{x:+.2f}" for x in self.policy.vel_cmd)

    def is_running(self):
        return self._running

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._running = False
        self.server.stop()
