"""
Post-Surgery Physical Rehab Assistant
======================================
Real-time pose-estimation rehab coach using **OpenCV**, **MediaPipe 0.10+**,
and **pyttsx3**.  Tracks 5 upper-body exercises common in post-operative
physiotherapy, provides auditory & visual feedback, and generates a
progress report on exit.

Controls
--------
    f - Shoulder Flexion        t - Torso Twist
    b - Bicep Curl              c - Cross-Body Reach
    p - Shoulder Press          q - Quit & generate report
"""

# ──────────────────────────────────────────────────────────────────────────────
#  Imports
# ──────────────────────────────────────────────────────────────────────────────
import os
import cv2
import math
import subprocess
import threading
import queue
from abc import ABC, abstractmethod

import numpy as np
import mediapipe as mp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── MediaPipe 0.10 task-based API aliases ──
BaseOptions       = mp.tasks.BaseOptions
PoseLandmarker    = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOpt = mp.tasks.vision.PoseLandmarkerOptions
RunningMode       = mp.tasks.vision.RunningMode
PoseLandmark      = mp.tasks.vision.PoseLandmark

# Landmark index constants
LM_NOSE             = PoseLandmark.NOSE
LM_RIGHT_EAR        = PoseLandmark.RIGHT_EAR
LM_RIGHT_SHOULDER   = PoseLandmark.RIGHT_SHOULDER
LM_RIGHT_ELBOW      = PoseLandmark.RIGHT_ELBOW
LM_RIGHT_WRIST      = PoseLandmark.RIGHT_WRIST
LM_RIGHT_HIP        = PoseLandmark.RIGHT_HIP
LM_LEFT_SHOULDER    = PoseLandmark.LEFT_SHOULDER
LM_LEFT_ELBOW       = PoseLandmark.LEFT_ELBOW
LM_LEFT_WRIST       = PoseLandmark.LEFT_WRIST
LM_LEFT_HIP         = PoseLandmark.LEFT_HIP

# Skeleton connections for drawing (upper-body subset)
POSE_CONNECTIONS = [
    (LM_RIGHT_EAR,      LM_RIGHT_SHOULDER),
    (LM_RIGHT_SHOULDER, LM_RIGHT_ELBOW),
    (LM_RIGHT_ELBOW,    LM_RIGHT_WRIST),
    (LM_RIGHT_SHOULDER, LM_RIGHT_HIP),
    (LM_LEFT_SHOULDER,  LM_LEFT_ELBOW),
    (LM_LEFT_ELBOW,     LM_LEFT_WRIST),
    (LM_LEFT_SHOULDER,  LM_LEFT_HIP),
    (LM_RIGHT_SHOULDER, LM_LEFT_SHOULDER),
    (LM_RIGHT_HIP,      LM_LEFT_HIP),
]


# ──────────────────────────────────────────────────────────────────────────────
#  Utility – Angle Calculation (Law of Cosines)
# ──────────────────────────────────────────────────────────────────────────────
def calculate_angle(a, b, c):
    """
    Angle at point **b** formed by segments a->b and b->c.

        theta = arccos( (ab^2 + bc^2 - ac^2) / (2*ab*bc) )

    Parameters
    ----------
    a, b, c : tuple[float, float]
        (x, y) in pixel coordinates.

    Returns
    -------
    float   Angle in degrees (0-180).
    """
    ab = math.dist(a, b)
    bc = math.dist(b, c)
    ac = math.dist(a, c)
    if ab * bc == 0:
        return 0.0
    cos_val = (ab ** 2 + bc ** 2 - ac ** 2) / (2 * ab * bc)
    cos_val = max(-1.0, min(1.0, cos_val))
    return math.degrees(math.acos(cos_val))


# ──────────────────────────────────────────────────────────────────────────────
#  Voice Feedback Engine (non-blocking, uses Windows SAPI via PowerShell)
# ──────────────────────────────────────────────────────────────────────────────
class VoiceFeedback:
    """
    Non-blocking TTS using Windows SAPI through PowerShell subprocess.

    Each message spawns a small PowerShell process — no COM threading
    issues, guaranteed audio output on Windows.
    """

    def __init__(self):
        self._queue = queue.Queue()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self):
        while True:
            text = self._queue.get()
            if text is None:
                break
            try:
                # Sanitize text for PowerShell string
                safe = text.replace('"', '').replace("'", "")
                ps_cmd = (
                    'Add-Type -AssemblyName System.Speech; '
                    '$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; '
                    f'$s.Speak("{safe}")'
                )
                subprocess.run(
                    ['powershell', '-Command', ps_cmd],
                    capture_output=True, timeout=10,
                    creationflags=subprocess.CREATE_NO_WINDOW
                )
            except Exception:
                pass

    def say(self, text):
        """Enqueue text (non-blocking). Drops if queue already has 2+ items."""
        if self._queue.qsize() < 2:
            self._queue.put(text)

    def say_now(self, text):
        """Clear the queue and enqueue text so it's spoken immediately."""
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._queue.put(text)

    def shutdown(self):
        self._queue.put(None)


# ──────────────────────────────────────────────────────────────────────────────
#  Landmark helper
# ──────────────────────────────────────────────────────────────────────────────
def _lm(lms, idx, w, h):
    """Return (x_px, y_px) from a NormalizedLandmark list."""
    pt = lms[idx]
    return (int(pt.x * w), int(pt.y * h))


# ──────────────────────────────────────────────────────────────────────────────
#  Exercise Base Class  (simple threshold-based rep counting)
# ──────────────────────────────────────────────────────────────────────────────
class Exercise(ABC):
    """
    Abstract base for every exercise.

    Rep counting is simple threshold logic:
      1. Angle crosses the *target* threshold  ->  _hit_target = True
      2. Angle returns past the *start* threshold -> count 1 rep, reset
    No state machine — just two thresholds and a boolean flag.
    """

    BUFFER = 10   # +/-10 degree buffer for noisy input

    def __init__(self):
        self.rep_count = 0
        self.angle_log = []       # peak angle per rep
        self._hit_target = False
        self._peak_angle = 0.0
        self.form_ok = True
        self.form_message = ""

    @property
    @abstractmethod
    def exercise_name(self): ...

    @property
    @abstractmethod
    def _target_angle(self): ...

    @property
    @abstractmethod
    def _start_angle(self): ...

    @abstractmethod
    def _get_landmarks(self, lms, w, h): ...

    @abstractmethod
    def check_form(self, lms, w, h): ...

    @property
    def _decreasing(self):
        """True if angle DECREASES toward target (e.g. Bicep Curl 160->40)."""
        return self._target_angle < self._start_angle

    def _past_target(self, angle):
        """Has the angle reached (or passed) the target?"""
        if self._decreasing:
            return angle <= self._target_angle + self.BUFFER
        return angle >= self._target_angle - self.BUFFER

    def _back_at_start(self, angle):
        """Has the angle returned to the start position?"""
        if self._decreasing:
            return angle >= self._start_angle - self.BUFFER
        return angle <= self._start_angle + self.BUFFER

    def process_frame(self, lms, w, h, voice):
        """
        Run one frame of exercise logic.

        Simple threshold rep-counting:
          - When angle crosses target threshold -> mark hit
          - When angle returns to start threshold -> count rep
        """
        pts = self._get_landmarks(lms, w, h)
        if pts is None:
            return 0.0
        a, b, c = pts
        angle = calculate_angle(a, b, c)

        self.form_ok, self.form_message = self.check_form(lms, w, h)

        # Track peak angle during the rep
        if self._decreasing:
            if self._peak_angle == 0.0:
                self._peak_angle = angle
            else:
                self._peak_angle = min(self._peak_angle, angle)
        else:
            self._peak_angle = max(self._peak_angle, angle)

        # Step 1: Did we reach the target?
        if not self._hit_target and self._past_target(angle):
            self._hit_target = True
            if self.form_ok:
                voice.say("Good, now return")
            else:
                voice.say(self.form_message)

        # Step 2: Did we come back to start after hitting target?
        if self._hit_target and self._back_at_start(angle):
            if self.form_ok:
                self.rep_count += 1
                self.angle_log.append(self._peak_angle)
                # Appreciation every 5 reps, otherwise announce count
                if self.rep_count % 5 == 0:
                    praise = [
                        "Excellent work!",
                        "Amazing progress!",
                        "You're doing great!",
                        "Keep it up, champion!",
                        "Fantastic effort!",
                    ]
                    msg = praise[(self.rep_count // 5 - 1) % len(praise)]
                    voice.say_now(f"Rep {self.rep_count}. {msg}")
                else:
                    voice.say_now(f"Rep {self.rep_count}")
            self._hit_target = False
            self._peak_angle = 0.0

        return angle

    def progress(self, angle):
        """0.0-1.0 progress toward the target."""
        span = abs(self._target_angle - self._start_angle)
        if span == 0:
            return 0.0
        return max(0.0, min(1.0, abs(angle - self._start_angle) / span))


# ──────────────────────────────────────────────────────────────────────────────
#  Exercise Sub-classes
# ──────────────────────────────────────────────────────────────────────────────

class ShoulderFlexionExercise(Exercise):
    """
    **Shoulder Flexion** - Forward arm raise.

    Post shoulder / rotator-cuff surgery.
    Angle: Hip -> Shoulder -> Wrist (right side).  Target = 150 deg.
    Form error: shrugging (ear-shoulder distance too small).
    """
    exercise_name  = "SHOULDER FLEXION"
    _target_angle  = 150.0
    _start_angle   = 20.0

    def _get_landmarks(self, lms, w, h):
        return (_lm(lms, LM_RIGHT_HIP, w, h),
                _lm(lms, LM_RIGHT_SHOULDER, w, h),
                _lm(lms, LM_RIGHT_WRIST, w, h))

    def check_form(self, lms, w, h):
        ear  = _lm(lms, LM_RIGHT_EAR, w, h)
        shld = _lm(lms, LM_RIGHT_SHOULDER, w, h)
        if math.dist(ear, shld) < h * 0.07:
            return False, "Don't shrug"
        return True, ""


class TorsoTwistExercise(Exercise):
    """
    **Torso Twist** - Stand straight, rotate upper body left/right.

    Post spinal / abdominal surgery rehab (improves trunk mobility).
    Angle: LeftShoulder -> RightShoulder -> RightHip.
    When facing front the angle is ~90 deg; twisting reduces it.
    Target = 50 deg (good rotation).  Tracks both directions.
    Form error: hips rotate along with torso (should stay fixed).
    """
    exercise_name  = "TORSO TWIST"
    _target_angle  = 50.0
    _start_angle   = 90.0

    def _get_landmarks(self, lms, w, h):
        # Check both twist directions, use the one further from start
        r_pts = (_lm(lms, LM_LEFT_SHOULDER, w, h),
                 _lm(lms, LM_RIGHT_SHOULDER, w, h),
                 _lm(lms, LM_RIGHT_HIP, w, h))
        l_pts = (_lm(lms, LM_RIGHT_SHOULDER, w, h),
                 _lm(lms, LM_LEFT_SHOULDER, w, h),
                 _lm(lms, LM_LEFT_HIP, w, h))
        r_angle = calculate_angle(*r_pts)
        l_angle = calculate_angle(*l_pts)
        if r_angle <= l_angle:
            return r_pts
        return l_pts

    def check_form(self, lms, w, h):
        l_hip = _lm(lms, LM_LEFT_HIP, w, h)
        r_hip = _lm(lms, LM_RIGHT_HIP, w, h)
        # Hips should stay level and forward (not rotate with torso)
        if abs(l_hip[1] - r_hip[1]) > h * 0.08:
            return False, "Keep hips still"
        return True, ""


class BicepCurlExercise(Exercise):
    """
    **Bicep Curl** - Elbow flexion.

    Post elbow / arm surgery.
    Angle: Shoulder -> Elbow -> Wrist (right).  Target = 40 deg.
    Form error: elbow drifts forward.
    """
    exercise_name  = "BICEP CURL"
    _target_angle  = 40.0
    _start_angle   = 160.0

    def _get_landmarks(self, lms, w, h):
        return (_lm(lms, LM_RIGHT_SHOULDER, w, h),
                _lm(lms, LM_RIGHT_ELBOW, w, h),
                _lm(lms, LM_RIGHT_WRIST, w, h))

    def check_form(self, lms, w, h):
        shld = _lm(lms, LM_RIGHT_SHOULDER, w, h)
        elb  = _lm(lms, LM_RIGHT_ELBOW, w, h)
        hip  = _lm(lms, LM_RIGHT_HIP, w, h)
        if calculate_angle(shld, elb, hip) < 50:
            return False, "Pin your elbow"
        return True, ""


class CrossBodyReachExercise(Exercise):
    """
    **Cross-Body Reach** - Bring either arm across chest toward opposite shoulder.

    Post shoulder surgery rehab (improves horizontal adduction).
    Tracks BOTH arms — whichever is reaching further across is used.
    Angle: OppositeShoulder -> Shoulder -> Wrist.
    Starts at ~90 deg (arm at side), target = 30 deg (arm across body).
    Form error: torso twists (hips become uneven).
    """
    exercise_name  = "CROSS-BODY REACH"
    _target_angle  = 30.0
    _start_angle   = 90.0

    def _get_landmarks(self, lms, w, h):
        # Calculate angle for both arms, pick the one closer to target
        r_pts = (_lm(lms, LM_LEFT_SHOULDER, w, h),
                 _lm(lms, LM_RIGHT_SHOULDER, w, h),
                 _lm(lms, LM_RIGHT_WRIST, w, h))
        l_pts = (_lm(lms, LM_RIGHT_SHOULDER, w, h),
                 _lm(lms, LM_LEFT_SHOULDER, w, h),
                 _lm(lms, LM_LEFT_WRIST, w, h))
        r_angle = calculate_angle(*r_pts)
        l_angle = calculate_angle(*l_pts)
        # Use whichever arm is closer to the target (lower angle = more across)
        if r_angle <= l_angle:
            return r_pts
        return l_pts

    def check_form(self, lms, w, h):
        l_hip = _lm(lms, LM_LEFT_HIP, w, h)
        r_hip = _lm(lms, LM_RIGHT_HIP, w, h)
        if abs(l_hip[1] - r_hip[1]) > h * 0.08:
            return False, "Keep hips level"
        return True, ""


class ShoulderPressExercise(Exercise):
    """
    **Shoulder Press** - Push arms overhead.

    Post shoulder / rotator-cuff surgery.
    Angle: Elbow -> Shoulder -> Hip (right).  Target = 170 deg.
    Form error: arching back (nose drifts far forward of shoulder).
    """
    exercise_name  = "SHOULDER PRESS"
    _target_angle  = 170.0
    _start_angle   = 40.0

    def _get_landmarks(self, lms, w, h):
        return (_lm(lms, LM_RIGHT_ELBOW, w, h),
                _lm(lms, LM_RIGHT_SHOULDER, w, h),
                _lm(lms, LM_RIGHT_HIP, w, h))

    def check_form(self, lms, w, h):
        nose = _lm(lms, LM_NOSE, w, h)
        shld = _lm(lms, LM_RIGHT_SHOULDER, w, h)
        if nose[0] - shld[0] > w * 0.10:
            return False, "Straighten your back"
        return True, ""


# ──────────────────────────────────────────────────────────────────────────────
#  Progress Bar Renderer
# ──────────────────────────────────────────────────────────────────────────────
class ProgressBar:
    """
    Vertical progress bar on the right edge of the frame.
    Fills bottom -> top.  Green >= 80%, yellow 40-80%, red < 40%.
    """
    BAR_W, MARGIN, TOP, BOT = 30, 20, 80, 40

    @classmethod
    def draw(cls, frame, progress):
        h, w = frame.shape[:2]
        x1 = w - cls.MARGIN - cls.BAR_W
        x2 = w - cls.MARGIN
        y1, y2 = cls.TOP, h - cls.BOT
        bar_h = y2 - y1

        cv2.rectangle(frame, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), (50, 50, 50), -1)
        cv2.rectangle(frame, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), (200, 200, 200), 1)

        fill_h = int(bar_h * progress)
        fill_y = y2 - fill_h
        if progress >= 0.80:
            color = (0, 220, 100)
        elif progress >= 0.40:
            color = (0, 200, 255)
        else:
            color = (0, 80, 220)
        cv2.rectangle(frame, (x1, fill_y), (x2, y2), color, -1)

        cv2.putText(frame, f"{int(progress * 100)}%", (x1 - 5, y2 + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)


# ──────────────────────────────────────────────────────────────────────────────
#  Report Generator
# ──────────────────────────────────────────────────────────────────────────────
class ReportGenerator:
    """Generate a Matplotlib chart: Angle Depth vs. Rep Number."""

    @staticmethod
    def generate(exercises, save_path="rehab_report.png"):
        fig, ax = plt.subplots(figsize=(10, 5))
        has_data = False
        for _key, ex in exercises.items():
            if ex.angle_log:
                ax.plot(range(1, len(ex.angle_log) + 1), ex.angle_log,
                        marker="o",
                        label=f"{ex.exercise_name} ({ex.rep_count} reps)")
                has_data = True

        if not has_data:
            ax.text(0.5, 0.5, "No reps recorded this session",
                    ha="center", va="center", fontsize=14,
                    transform=ax.transAxes)

        ax.set_xlabel("Rep Number", fontsize=12)
        ax.set_ylabel("Peak Angle (deg)", fontsize=12)
        ax.set_title("Post-Surgery Rehab - Angle Depth vs. Rep Number",
                      fontsize=14, fontweight="bold")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
        abs_path = os.path.abspath(save_path)
        print(f"[INFO] Report saved -> {abs_path}")
        # Open with default image viewer (works on Windows)
        os.startfile(abs_path)


# ──────────────────────────────────────────────────────────────────────────────
#  Main Application - RehabAssistant
# ──────────────────────────────────────────────────────────────────────────────
class RehabAssistant:
    """
    Top-level controller.
    Camera -> PoseLandmarker (LIVE_STREAM) -> exercise logic ->
    UI overlay -> keyboard dispatch.
    """

    EXERCISE_MAP = {
        ord("f"): ShoulderFlexionExercise,
        ord("t"): TorsoTwistExercise,
        ord("b"): BicepCurlExercise,
        ord("c"): CrossBodyReachExercise,
        ord("p"): ShoulderPressExercise,
    }

    MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "pose_landmarker_lite.task")

    def __init__(self):
        self.voice = VoiceFeedback()
        self.exercises = {}
        self.current_key = None
        self._latest_result = None
        self._result_lock = threading.Lock()

    # ── PoseLandmarker Callback ──

    def _on_result(self, result, output_image, timestamp_ms):
        with self._result_lock:
            self._latest_result = result

    # ── Helpers ──

    @property
    def current_exercise(self):
        if self.current_key is None:
            return None
        return self.exercises.get(chr(self.current_key))

    def _switch_exercise(self, key):
        ch = chr(key)
        if ch not in self.exercises:
            self.exercises[ch] = self.EXERCISE_MAP[key]()
        self.current_key = key
        self.voice.say(f"{self.exercises[ch].exercise_name} mode")

    # ── Drawing ──

    @staticmethod
    def _draw_skeleton(frame, lms, w, h, color_ok):
        """Draw upper-body skeleton. Green = correct, Red = error."""
        c_dot  = (0, 220, 100) if color_ok else (0, 0, 255)
        c_line = (0, 180, 80)  if color_ok else (0, 0, 200)

        pts = {}
        for idx in (LM_NOSE, LM_RIGHT_EAR,
                    LM_RIGHT_SHOULDER, LM_RIGHT_ELBOW, LM_RIGHT_WRIST,
                    LM_RIGHT_HIP,
                    LM_LEFT_SHOULDER, LM_LEFT_ELBOW, LM_LEFT_WRIST,
                    LM_LEFT_HIP):
            pt = lms[idx]
            px = (int(pt.x * w), int(pt.y * h))
            pts[idx] = px
            cv2.circle(frame, px, 5, c_dot, -1)

        for a, b in POSE_CONNECTIONS:
            if a in pts and b in pts:
                cv2.line(frame, pts[a], pts[b], c_line, 2)

    @staticmethod
    def _draw_hud(frame, angle, exercise):
        """Draw the heads-up display (exercise name, reps, angle, status)."""
        h, w = frame.shape[:2]
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 70), (30, 30, 30), -1)
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

        cv2.putText(frame, exercise.exercise_name,
                    (15, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.85, (0, 255, 200), 2, cv2.LINE_AA)
        cv2.putText(frame, f"Reps: {exercise.rep_count}",
                    (15, 58), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, f"Angle: {int(angle)} deg",
                    (w // 2 - 60, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (200, 200, 200), 1, cv2.LINE_AA)

        # Status: shows if target has been hit during current rep
        if exercise._hit_target:
            status_text = "TARGET HIT - return!"
            status_clr = (0, 255, 255)
        else:
            status_text = "TRACKING"
            status_clr = (180, 180, 180)
        cv2.putText(frame, status_text,
                    (w // 2 - 50, 58), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, status_clr, 1, cv2.LINE_AA)

        # Form warning
        if not exercise.form_ok:
            cv2.putText(frame, f"!! {exercise.form_message} !!",
                        (15, h - 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.75, (0, 0, 255), 2, cv2.LINE_AA)

    @staticmethod
    def _draw_idle(frame):
        """Show instructions when no exercise is selected."""
        h, w = frame.shape[:2]
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 70), (30, 30, 30), -1)
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

        cv2.putText(frame, "POST-SURGERY REHAB ASSISTANT",
                    (15, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.75, (0, 255, 200), 2, cv2.LINE_AA)
        cv2.putText(frame, "Press: F  T  B  C  P  |  Q = quit",
                    (15, 58), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (200, 200, 200), 1, cv2.LINE_AA)

        labels = [("F", "Shoulder Flexion"), ("T", "Torso Twist"),
                  ("B", "Bicep Curl"), ("C", "Cross-Body Reach"),
                  ("P", "Shoulder Press")]
        y = 110
        for k, name in labels:
            cv2.putText(frame, f"[{k}] {name}", (30, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (220, 220, 220), 1, cv2.LINE_AA)
            y += 30

    # ── Main Loop ──

    def run(self):
        """Open webcam and enter the real-time processing loop."""
        if not os.path.isfile(self.MODEL_PATH):
            print(f"[ERROR] Model file not found: {self.MODEL_PATH}")
            print("Download it with:")
            print('  python -c "import urllib.request; '
                  "urllib.request.urlretrieve("
                  "'https://storage.googleapis.com/mediapipe-models/"
                  "pose_landmarker/pose_landmarker_lite/float16/latest/"
                  "pose_landmarker_lite.task', "
                  "'pose_landmarker_lite.task')\"")
            return

        options = PoseLandmarkerOpt(
            base_options=BaseOptions(model_asset_path=self.MODEL_PATH),
            running_mode=RunningMode.LIVE_STREAM,
            num_poses=1,
            min_pose_detection_confidence=0.6,
            min_tracking_confidence=0.6,
            result_callback=self._on_result,
        )

        landmarker = PoseLandmarker.create_from_options(options)

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("[ERROR] Cannot open webcam.")
            landmarker.close()
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        print("=" * 55)
        print("  Post-Surgery Rehab Assistant  -  Running")
        print("  Keys: F / L / B / R / P to switch  |  Q to quit")
        print("=" * 55)

        timestamp = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Send frame to PoseLandmarker (async)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp += 33   # ~30 fps increment
            landmarker.detect_async(mp_image, timestamp)

            # Read latest result
            with self._result_lock:
                result = self._latest_result

            exercise = self.current_exercise
            angle = 0.0

            if result and result.pose_landmarks:
                lms = result.pose_landmarks[0]   # first person
                if exercise is not None:
                    angle = exercise.process_frame(lms, w, h, self.voice)
                    self._draw_skeleton(frame, lms, w, h, exercise.form_ok)
                    self._draw_hud(frame, angle, exercise)
                    ProgressBar.draw(frame, exercise.progress(angle))
                else:
                    self._draw_skeleton(frame, lms, w, h, True)
                    self._draw_idle(frame)
            else:
                self._draw_idle(frame)

            cv2.imshow("Rehab Assistant", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key in self.EXERCISE_MAP:
                self._switch_exercise(key)

        # ── Cleanup ──
        cap.release()
        cv2.destroyAllWindows()
        landmarker.close()

        if self.exercises:
            ReportGenerator.generate(self.exercises)

        self.voice.shutdown()
        print("[INFO] Session ended.")


# ──────────────────────────────────────────────────────────────────────────────
#  Entry Point
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = RehabAssistant()
    app.run()
