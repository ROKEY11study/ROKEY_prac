"""Control the existing Gazebo view through a ROS action client."""

import tkinter as tk
from tkinter import ttk

import numpy as np
import rclpy
from joint_interpolation import METHODS
from rclpy.action import ActionClient
from rclpy.node import Node
from std_srvs.srv import Trigger

from robot_learning_interfaces.action import ReplayTrajectory, RunObjectMotion
from robot_learning_interfaces.msg import PlaybackState, RawTrajectory, Selection

from .common import LATEST, OBJECTS, RECORD


FULL_SEQUENCE = "전체 순서"


class Window(Node):
    def __init__(self):
        super().__init__("preview_controls")
        self.root = tk.Tk()
        self.root.title("ROS 2 · AI Hub 관절 궤적")
        self.root.geometry("620x505+35+60")
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.closed = False
        self.goal, self.pending, self.motion = None, False, None
        self.status = tk.StringVar(value="Gazebo 연결 대기")
        self.request_id = ""
        self.choices = [tk.StringVar(value=x) for x in ("계란", "knn", "quintic", "42", FULL_SEQUENCE)]
        self.axis_title = tk.StringVar(value="원본 기록값 · 축별 변화량")
        self.loop = tk.BooleanVar()
        self.actions = {
            ReplayTrajectory: ActionClient(self, ReplayTrajectory, "replay_trajectory"),
            RunObjectMotion: ActionClient(self, RunObjectMotion, "run_object_motion"),
        }
        self.pause = self.create_client(Trigger, "pause")
        self.resume = self.create_client(Trigger, "resume")
        self.create_subscription(PlaybackState, "playback_status", self.update, LATEST)
        self.create_subscription(RawTrajectory, "raw_trajectory", self.cache_motion, RECORD)
        self.make_widgets()
        self.root.after(15, self.tick)

    def make_widgets(self):
        panel = ttk.Frame(self.root, padding=16)
        panel.pack(fill="both", expand=True)
        ttk.Label(panel, text="가정된 6축 표시 모델", font=("TkDefaultFont", 14, "bold")).pack(anchor="w")
        fields = ttk.Frame(panel, padding=(0, 8))
        fields.pack(fill="x")
        for i, (label, options) in enumerate(zip(
                ("객체", "자세 출처", "보간법", "시드", "행동"),
                (OBJECTS, ("knn", "observed"), METHODS, (),
                 (FULL_SEQUENCE, "이송 위치로 이동", "상품 파지", "상품 이송", "상품 하역")))):
            ttk.Label(fields, text=label).grid(row=i, column=0, sticky="w")
            box = (ttk.Combobox(fields, textvariable=self.choices[i], values=options, state="readonly", width=25)
                   if options else ttk.Entry(fields, textvariable=self.choices[i], width=28))
            box.grid(row=i, column=1, padx=10, pady=2, sticky="w")
        buttons = ttk.Frame(panel)
        buttons.pack(fill="x")
        self.saved_button = ttk.Button(buttons, text="저장된 전체 순서 재생",
                                       command=lambda: self.request(ReplayTrajectory))
        self.saved_button.pack(side="left", padx=(0, 4))
        self.choices[-1].trace_add("write", self.update_replay_button)
        self.update_replay_button()
        actions = [
            ("새로 생성·재생", lambda: self.request(RunObjectMotion)),
            ("일시정지", lambda: self.trigger(self.pause)), ("재개", lambda: self.trigger(self.resume)),
            ("정지", self.cancel),
        ]
        for text, command in actions:
            ttk.Button(buttons, text=text, command=command).pack(side="left", padx=(0, 4))
        ttk.Checkbutton(panel, text="반복 재생", variable=self.loop).pack(anchor="e")
        ttk.Label(panel, textvariable=self.status, wraplength=570).pack(anchor="w", pady=6)
        axes = ttk.LabelFrame(panel, padding=7)
        axes_title = ttk.Label(axes, textvariable=self.axis_title)
        axes.configure(labelwidget=axes_title)
        axes.pack(fill="x")
        for i, title in enumerate(("관절", "현재값", "시작 대비", "전체 변화폭", "축별 범위 내 위치")):
            ttk.Label(axes, text=title).grid(row=0, column=i, padx=5)
        self.gauges = []
        for i in range(6):
            ttk.Label(axes, text=f"j{i+1}").grid(row=i+1, column=0, sticky="w")
            labels = [tk.StringVar(value="—") for _ in range(3)]
            for j, label in enumerate(labels, 1):
                ttk.Label(axes, textvariable=label, width=14, anchor="e").grid(row=i+1, column=j)
            progress = ttk.Progressbar(axes, length=110, maximum=1.)
            progress.grid(row=i+1, column=4)
            self.gauges.append((labels, progress))

    def update_replay_button(self, *_):
        state = "!disabled" if self.choices[-1].get() == FULL_SEQUENCE else "disabled"
        self.saved_button.state([state])

    def request(self, kind):
        if self.pending or self.goal is not None:
            self.status.set("현재 재생을 먼저 정지하세요.")
            return
        product, mode, method, seed, behavior = [part.get() for part in self.choices]
        behavior = "" if behavior == FULL_SEQUENCE else behavior
        if kind is ReplayTrajectory and behavior:
            self.status.set("선택한 행동은 ‘새로 생성·재생’으로 실행하세요.")
            return
        client = self.actions[kind]
        if not client.server_is_ready():
            self.status.set("Gazebo Action 서버 연결 대기")
            return
        try:
            seed = int(seed)
            if not 0 <= seed < 2**63:
                raise ValueError
        except ValueError:
            self.status.set("시드는 0 이상 정수여야 합니다.")
            return
        goal = kind.Goal(selection=Selection(object_name=product, mode=mode, method=method, seed=seed,
                                             behavior=behavior),
                         repeat_policy=2 if self.loop.get() else 1)
        self.pending = True
        client.send_goal_async(goal).add_done_callback(self.accepted)

    def accepted(self, future):
        self.pending = False
        goal = future.result()
        if goal.accepted:
            self.goal = goal
            goal.get_result_async().add_done_callback(self.finished)
        else:
            self.status.set("요청 거절 · 다른 궤적이 실행 중이거나 Gazebo가 종료됐습니다.")

    def finished(self, future):
        self.goal = None
        self.status.set(future.result().result.report.message)

    def trigger(self, client):
        if client.service_is_ready():
            client.call_async(Trigger.Request()).add_done_callback(
                lambda future: self.status.set(future.result().message)
            )

    def cancel(self):
        if self.goal is not None:
            self.goal.cancel_goal_async()

    def cache_motion(self, message):
        selection = message.selection
        self.request_id = selection.request_id
        self.motion = np.asarray([point.positions for point in message.points])
        self.span, self.minimum = np.ptp(self.motion, axis=0), self.motion.min(axis=0)
        self.axis_title.set(f"{selection.object_name} · {selection.behavior or FULL_SEQUENCE} · "
                            f"{selection.mode} · 시드 {selection.seed} (원본 기록값)")

    def update(self, message):
        self.status.set(f"{message.state}  {message.frame+1}/{message.frame_count or '—'}  {message.message}")
        if self.motion is None or self.request_id != message.request_id or not message.frame_count:
            return
        q = self.motion[min(message.frame, len(self.motion)-1)]
        ratio = np.divide(q-self.minimum, self.span, out=np.zeros(6), where=self.span > 0.)
        for j, (labels, progress) in enumerate(self.gauges):
            for label, text in zip(labels, (f"{q[j]:.3f}", f"{q[j]-self.motion[0, j]:+.3f}", f"{self.span[j]:.3f}")):
                label.set(text)
            progress["value"] = ratio[j]

    def tick(self):
        if rclpy.ok() and not self.closed:
            rclpy.spin_once(self, timeout_sec=0.)
            self.root.after(15, self.tick)
        elif not self.closed:
            self.close()

    def close(self):
        self.closed = True
        self.root.destroy()


def main():
    rclpy.init()
    window = Window()
    try:
        window.root.mainloop()
    except KeyboardInterrupt:
        pass
    finally:
        window.destroy_node()
        rclpy.try_shutdown()
