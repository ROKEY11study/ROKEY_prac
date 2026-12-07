"""Replay the saved AI Hub-based trajectories as Gazebo visual transforms only."""

import argparse
import csv
from dataclasses import dataclass
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
from threading import Event
import time

import numpy as np

from gazebo_preview_geometry import NAMES, WORLD, PreviewArm, world_file


EDA = Path(__file__).resolve().parent
SOURCE = EDA / "object_motion_results"
MAPPING = EDA / "gazebo_preview_mapping.json"
OUTPUT = EDA / "gazebo_preview_results"


@dataclass(frozen=True)
class SavedMotion:
    times: np.ndarray
    coordinates: np.ndarray
    joint_minimum: np.ndarray
    joint_range: np.ndarray
    visuals: tuple


def load_saved(directory, arm):
    run = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    if run.get("dataset") != "AI Hub 71713":
        raise ValueError("Select an existing AI Hub 71713 object_motion output.")
    dataset = directory / "trajectory_samples.csv.gz"
    rows = {}
    with gzip.open(dataset, "rt", encoding="utf-8-sig", newline="") as stream:
        for r in csv.DictReader(stream):
            key = (r["product"], r["mode"], r["method"], int(r["seed"]))
            rows.setdefault(key, []).append([float(r["t"]), *(float(r[f"q_{name}"]) for name in arm.order)])
    if not rows:
        raise ValueError("No saved trajectories were found.")
    result = {}
    for key, group in rows.items():
        data = np.asarray(group)
        times, coordinates = data[:, 0], data[:, 1:]
        if not np.isfinite(data).all() or times[0] != 0. or np.any(np.diff(times) <= 0.):
            raise ValueError(f"Invalid sample sequence for {key}.")
        result[key] = SavedMotion(times, coordinates, coordinates.min(axis=0), np.ptp(coordinates, axis=0),
                                  arm.inspect(coordinates))
    return result, hashlib.sha256(dataset.read_bytes()).hexdigest()


def save_audit(output, sequences, source_hash, mapping_path):
    rows = []
    for (product, mode, method, seed), motion in sequences.items():
        t = motion.times
        _, _, limits, self_touch, floor = motion.visuals
        rows.append(dict(product=product, mode=mode, method=method, seed=seed, frames=len(t), duration_s=float(t[-1]),
                         limit_warning_frames=int(limits.sum()), link_overlap_warning_frames=int(self_touch.sum()),
                         floor_warning_frames=int(floor.sum())))
    with (output / "preview_checks.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if mapping_path.resolve() != (output / "mapping_used.json").resolve():
        shutil.copyfile(mapping_path, output / "mapping_used.json")
    (output / "preview_inputs.json").write_text(json.dumps(dict(
        saved_trajectory_sha256=source_hash, trajectories=len(rows), sample_rows=sum(x["frames"] for x in rows),
        controller_commands=False, collision_geometry=False, purpose="kinematic visualization"), indent=2), encoding="utf-8")


class Gazebo:
    def __init__(self, output, world, gui, verification, software_rendering):
        exe = shutil.which("gz")
        if exe is None:
            raise RuntimeError("Gazebo executable 'gz' is unavailable. Activate the Harmonic environment.")
        from gz.transport13 import Node
        from gz.msgs10.boolean_pb2 import Boolean
        from gz.msgs10.pose_v_pb2 import Pose_V

        self.boolean, self.pose_vector = Boolean, Pose_V
        self.node = Node()
        self.timeout_count = 0
        self.log = output / ("gazebo_verify.log" if verification else "gazebo_playback.log")
        args = [exe, "sim", "--force-version", "8", "-r", "-v", "3"]
        env = os.environ.copy()
        if software_rendering:
            env.update(LIBGL_ALWAYS_SOFTWARE="1", GALLIUM_DRIVER="llvmpipe", LP_NUM_THREADS="2")
            if gui:
                args.extend(["--render-engine-gui", "ogre"])
        if not gui:
            args.append("-s")
        with self.log.open("w", encoding="utf-8") as stream:
            self.process = subprocess.Popen([*args, str(world)], stdout=stream, stderr=subprocess.STDOUT,
                                            start_new_session=True, env=env)

    def publish_visuals(self, centers, rotations, timeout=200, attempts=1):
        request = self.pose_vector()
        for name, center, quat in zip(NAMES, centers, rotations):
            part = request.pose.add(name=name)
            part.position.x, part.position.y, part.position.z = map(float, center)
            part.orientation.x, part.orientation.y, part.orientation.z, part.orientation.w = map(float, quat)
        for _ in range(attempts):
            ok, response = self.node.request(f"/world/{WORLD}/set_pose_vector/blocking", request, self.pose_vector,
                                             self.boolean, timeout)
            if ok and response.data:
                return True
            self.timeout_count += 1
            if attempts > 1:
                time.sleep(.025)
        return False

    def wait_ready(self, centers, axes):
        deadline = time.monotonic()+45
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"Gazebo exited during startup. See {self.log}")
            if self.publish_visuals(centers, axes):
                return
            time.sleep(.12)
        raise RuntimeError(f"Gazebo visual pose service did not start. See {self.log}")

    def wait_positions(self, centers, rotations, timeout=3., *, return_observed=False):
        matched = Event()
        error_m = float("inf")
        rotation_error = float("inf")
        observed, quats = None, None

        def receive(message):
            nonlocal error_m, rotation_error, observed, quats
            feedback = {p.name: p for p in message.pose if p.name in NAMES}
            if not matched.is_set() and len(feedback) == len(NAMES):
                observed = np.asarray([(p.position.x,p.position.y,p.position.z) for p in (feedback[n] for n in NAMES)])
                quats = np.asarray([(p.orientation.x,p.orientation.y,p.orientation.z,p.orientation.w)
                                    for p in (feedback[n] for n in NAMES)])
                error_m = float(np.linalg.norm(observed-centers, axis=1).max())
                dot = np.abs(np.einsum("ij,ij->i", quats, rotations)).clip(0.,1.)
                rotation_error = float((2*np.arccos(dot)).max())
                if error_m < 5e-5 and rotation_error < 1e-4:
                    matched.set()

        topic = f"/world/{WORLD}/pose/info"
        if not self.node.subscribe(self.pose_vector, topic, receive):
            raise RuntimeError(f"Could not subscribe to {topic}.")
        # Receive only between synchronous requests, so Python callbacks cannot stall the requester.
        try:
            received = matched.wait(timeout)
        finally:
            self.node.unsubscribe(topic)
        if not received:
            raise RuntimeError(f"No matching six-link pose feedback (last error {error_m:.4g} m). See {self.log}.")
        if return_observed:
            return error_m, rotation_error, observed, quats
        return error_m, rotation_error

    def close(self):
        if self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGINT)
            try:
                self.process.wait(6.)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGTERM)
                self.process.wait(6.)


def verify(gazebo, sequences, gui, output):
    tested = []
    for key, motion in sequences.items():
        if key[2:] != ("quintic", 42):
            continue
        times = motion.times
        centers, rotations, _, _, _ = motion.visuals
        frame_checks = []
        for i in (0, len(times)//2, len(times)-1):
            if not gazebo.publish_visuals(centers[i], rotations[i], timeout=1000, attempts=4):
                raise RuntimeError(f"Gazebo did not acknowledge frame {i} of {key}.")
            frame_checks.append(gazebo.wait_positions(centers[i], rotations[i]))
        tested.append(dict(object=key[0], mode=key[1], frames_checked=len(frame_checks),
                           max_link_error_m=max(a for a, _ in frame_checks),
                           max_link_rotation_error_rad=max(b for _, b in frame_checks),
                           tip_model_travel_m=float(np.linalg.norm(centers[-1, -1]-centers[0, -1]))))
        print(f"Verified {key[0]} / {key[1]} position readback", flush=True)
    # Send one complete saved sequence at recorded playback timestamps.
    motion = sequences["계란", "knn", "quintic", 42]
    times = motion.times
    centers, rotations, _, _, _ = motion.visuals
    started = time.monotonic()
    for i, timestamp in enumerate(times):
        delay = started+timestamp-time.monotonic()
        if delay > 0:
            time.sleep(delay)
        if not gazebo.publish_visuals(centers[i], rotations[i], timeout=1000, attempts=4):
            raise RuntimeError(f"Gazebo did not acknowledge saved frame {i}.")
    error, angular_error = gazebo.wait_positions(centers[-1], rotations[-1])
    result = dict(gui_requested=gui, case_count=len(tested), cases=tested,
                  playback="계란 / knn / quintic / 42", full_trajectory_frames=len(times),
                  full_trajectory_s=float(times[-1]), final_link_error_m=error,
                  final_link_rotation_error_rad=angular_error,
                  unacknowledged_attempts=gazebo.timeout_count)
    (output / "gazebo_verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


def controls(gazebo, sequences, start_key, joint_names, autoplay):
    import tkinter as tk
    from tkinter import ttk

    root = tk.Tk()
    root.title("AI Hub · 기구학 시각화 제어")
    root.geometry("510x515+35+60")
    root.resizable(False, False)
    ttk.Label(root, text="관절 궤적 재생", font=("TkDefaultFont", 14, "bold")).pack(anchor="w", padx=18, pady=(15,3))
    ttk.Label(root, text="가정된 6축 모델 · 물리 제어 없음").pack(anchor="w", padx=18)
    form = ttk.Frame(root, padding=(18,12,18,5))
    form.pack(fill="x")
    keys = [tk.StringVar(value=str(part)) for part in start_key]
    options = []
    for i, (title, var) in enumerate(zip(("객체", "자세 출처", "보간법", "시드"),keys)):
        ttk.Label(form, text=title).grid(row=i, column=0, sticky="w", pady=2)
        field = ttk.Combobox(form, values=sorted({str(k[i]) for k in sequences}), textvariable=var,
                             width=27, state="readonly")
        field.grid(row=i, column=1, sticky="ew", padx=(12,0), pady=2)
        options.append(field)
    form.columnconfigure(1, weight=1)
    state, clock, cursor = False, 0., 0.
    repeat = tk.BooleanVar(value=True)
    status = tk.StringVar()
    bar = ttk.Frame(root)
    bar.pack(fill="x", padx=18, pady=7)

    def gauge(parent):
        style = ttk.Style(root)
        style.configure("Motion.Horizontal.TProgressbar", thickness=6)
        for i, title in enumerate(("관절", "현재 기록값", "시작 대비", "전체 변화폭", "축별 범위 내 위치")):
            ttk.Label(parent, text=title).grid(row=0, column=i, padx=(0, 12 if i < 4 else 0), sticky="w")
        displays = []
        for row, joint in enumerate(joint_names, 1):
            ttk.Label(parent, text=joint).grid(row=row, column=0, sticky="w", pady=2)
            values = [tk.StringVar() for _ in range(3)]
            for column, value in enumerate(values, 1):
                ttk.Label(parent, textvariable=value, width=12, anchor="e").grid(row=row, column=column, sticky="e")
            progress = ttk.Progressbar(parent, maximum=1., style="Motion.Horizontal.TProgressbar", length=96)
            progress.grid(row=row, column=4, sticky="w")
            displays.append((values, progress))
        return displays

    def show(t):
        key = (*[v.get() for v in keys[:3]], int(keys[-1].get()))
        motion = sequences[key]
        times = motion.times
        centers, rotations, bounds, overlap, floor = motion.visuals
        i = max(0, min(len(times)-1, np.searchsorted(times, t, side="right")-1))
        ok = gazebo.publish_visuals(centers[i], rotations[i], timeout=120)
        warnings = [word for word, active in zip(("가정 관절한계", "링크 겹침", "바닥 침범"),
                                              (bounds[i], overlap[i], floor[i])) if active]
        notice = " / ".join(warnings) if warnings else "표본 간섭 경고 없음"
        status.set(f"{times[i]:.2f} / {times[-1]:.2f}초   {notice}" if ok else "Gazebo 자세 응답 지연")
        if ok:
            q = motion.coordinates[i]
            delta = q - motion.coordinates[0]
            for j, (fields, progress) in enumerate(displays):
                fields[0].set(f"{q[j]:.2f}")
                fields[1].set(f"{delta[j]:+.2f}")
                fields[2].set(f"{motion.joint_range[j]:.2f}")
                progress["value"] = (
                    (q[j]-motion.joint_minimum[j])/motion.joint_range[j] if motion.joint_range[j] > 0. else 0.
                )
        return times[-1]

    def play():
        nonlocal state, clock
        clock = time.monotonic()-cursor
        state = True

    def pause():
        nonlocal state
        state = False

    def stop(_=None):
        nonlocal state, cursor
        state, cursor = False, 0.
        show(cursor)

    def tick():
        nonlocal cursor, state, clock
        if gazebo.process.poll() is not None:
            root.destroy()
            return
        if state:
            cursor = time.monotonic()-clock
            duration = show(cursor)
            if cursor >= duration:
                if repeat.get():
                    clock, cursor = time.monotonic(), 0.
                else:
                    state, cursor = False, 0.
        root.after(33, tick)

    for label, command in (("재생",play), ("일시정지",pause), ("정지",stop)):
        ttk.Button(bar, text=label, command=command, width=9).pack(side="left", padx=(0,5))
    ttk.Checkbutton(bar, text="반복", variable=repeat).pack(side="right")
    ttk.Label(root, textvariable=status, foreground="#284455").pack(anchor="w", padx=18)
    detail = ttk.LabelFrame(root, text="저장된 6축 좌표", padding=9)
    detail.pack(fill="x", padx=18, pady=(12, 4))
    displays = gauge(detail)
    ttk.Label(root, text="막대는 축마다 자체 범위로 정규화한 표시입니다.").pack(anchor="w", padx=18, pady=(1, 8))
    for option in options:
        option.bind("<<ComboboxSelected>>", stop)
    show(0.)
    if autoplay:
        play()
    root.after(33, tick)
    root.mainloop()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=SOURCE)
    p.add_argument("--mapping", type=Path, default=MAPPING)
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--object", default="계란")
    p.add_argument("--mode", choices=("knn","observed"), default="knn")
    p.add_argument("--method", default="quintic")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--audit-only", action="store_true")
    p.add_argument("--verify", action="store_true", help="Verify Gazebo link poses with the GUI open and then close it.")
    p.add_argument("--headless", action="store_true", help="Skip the Gazebo window during --verify.")
    p.add_argument("--software-rendering", action="store_true", help="Use Mesa software rendering for the Gazebo window.")
    p.add_argument("--autoplay", action="store_true")
    args = p.parse_args()
    if args.headless and not args.verify:
        p.error("--headless requires --verify")
    arm = PreviewArm(json.loads(args.mapping.read_text(encoding="utf-8")))
    sequences, source_hash = load_saved(args.input, arm)
    args.output.mkdir(exist_ok=True, parents=True)
    save_audit(args.output, sequences, source_hash, args.mapping)
    path = args.output.resolve() / "preview_world.sdf"
    world_file(arm, path, "ogre" if args.software_rendering else "ogre2")
    if args.audit_only:
        return
    key = (args.object, args.mode, args.method, args.seed)
    if key not in sequences:
        p.error(f"No saved trajectory for {key}.")
    centers, rotations, _, _, _ = sequences[key].visuals
    os.environ["GZ_PARTITION"] = f"rokey-preview-{os.getpid()}"
    gazebo = Gazebo(args.output, path, not args.headless, args.verify, args.software_rendering)
    try:
        gazebo.wait_ready(centers[0], rotations[0])
        if args.verify:
            verify(gazebo, sequences, not args.headless, args.output)
        else:
            controls(gazebo, sequences, key, arm.order, args.autoplay)
    finally:
        gazebo.close()


if __name__ == "__main__":
    main()
