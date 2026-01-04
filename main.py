import math
import random
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import mediapipe as mp
import pygame


# Simple, throwaway prototype:
# - Webcam + MediaPipe pose
# - Detect punches by wrist velocity and extension
# - Spawn incoming targets to hit

WIDTH, HEIGHT = 960, 540
SPLIT_X = WIDTH // 2
FPS = 60

APPROACH_SPEED = 0.6  # progress per second
SPAWN_INTERVAL = 1.0  # seconds
TARGET_RADIUS = 28
MAX_SCALE = 2.2
MIN_SCALE = 0.4

# Punch detection thresholds (tweak quickly in prototype)
PUNCH_EXTENSION_THRESHOLD = 0.05  # shoulder->wrist z gap (very forgiving)
PUNCH_COOLDOWN = 0.25  # seconds


@dataclass
class PunchState:
    last_pos: Optional[Tuple[float, float, float]] = None
    last_time: Optional[float] = None
    last_punch_time: float = 0.0


@dataclass
class Target:
    start_x: float
    start_y: float
    side: str
    progress: float
    active: bool = True


@dataclass
class Spark:
    x: float
    y: float
    vx: float
    vy: float
    life: float

class PunchDetector:
    def __init__(self):
        self.left = PunchState()
        self.right = PunchState()

    def _velocity(self, state: PunchState, pos: Tuple[float, float, float], now: float) -> Tuple[float, float]:
        if state.last_pos is None or state.last_time is None:
            state.last_pos = pos
            state.last_time = now
            return 0.0, 0.0
        dt = max(now - state.last_time, 1e-4)
        vx = (pos[0] - state.last_pos[0]) / dt
        vy = (pos[1] - state.last_pos[1]) / dt
        vz = (pos[2] - state.last_pos[2]) / dt
        state.last_pos = pos
        state.last_time = now
        return math.sqrt(vx * vx + vy * vy + vz * vz), vz

    def _is_punch(self, state: PunchState, z_extension: float, now: float) -> bool:
        if now - state.last_punch_time < PUNCH_COOLDOWN:
            return False
        if z_extension < PUNCH_EXTENSION_THRESHOLD:
            return False
        state.last_punch_time = now
        return True

    def detect(self, landmarks) -> List[Tuple[str, Tuple[float, float]]]:
        # Landmarks: normalized 0..1
        # Using pose z-axis for forward punches (toward camera)
        now = time.time()

        def lm(idx):
            return landmarks[idx].x, landmarks[idx].y, landmarks[idx].z

        # Left side
        l_shoulder = lm(11)
        l_wrist = lm(15)
        l_elbow = lm(13)

        # Right side
        r_shoulder = lm(12)
        r_wrist = lm(16)
        r_elbow = lm(14)

        punches = []

        for side, state, shoulder, elbow, wrist in [
            ("L", self.left, l_shoulder, l_elbow, l_wrist),
            ("R", self.right, r_shoulder, r_elbow, r_wrist),
        ]:
            self._velocity(state, wrist, now)
            z_extension = shoulder[2] - wrist[2]

            if self._is_punch(state, z_extension, now):
                punches.append((side, wrist))

        return punches


def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Punch Prototype")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("Arial", 20)

    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(
        model_complexity=1,
        smooth_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)

    detector = PunchDetector()

    targets: List[Target] = []
    sparks: List[Spark] = []
    last_spawn = 0.0
    score = 0

    running = True
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        ret, frame = cap.read()
        if not ret:
            continue

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(frame_rgb)

        punches = []
        if results.pose_landmarks:
            punches = detector.detect(results.pose_landmarks.landmark)

        dt = clock.get_time() / 1000.0

        # Spawn targets
        now = time.time()
        if now - last_spawn > SPAWN_INTERVAL:
            last_spawn = now
            # Spawn around the right pane; targets then converge toward the center
            side = "L" if random.random() < 0.5 else "R"
            if side == "L":
                spawn_x = SPLIT_X + int(SPLIT_X * 0.15) + int(SPLIT_X * 0.35 * random.random())
            else:
                spawn_x = SPLIT_X + int(SPLIT_X * 0.5) + int(SPLIT_X * 0.35 * random.random())
            spawn_y = int(HEIGHT * random.random())
            targets.append(Target(start_x=spawn_x, start_y=spawn_y, side=side, progress=0.0))

        # Move targets toward the player
        for t in targets:
            t.progress = min(1.2, t.progress + APPROACH_SPEED * dt)
            if t.progress >= 1.1:
                t.active = False

        # Update sparks
        for s in sparks:
            s.x += s.vx * dt
            s.y += s.vy * dt
            s.life -= dt
        sparks = [s for s in sparks if s.life > 0]

        # Hit detection (map normalized wrist pos to right half)
        for side, wrist in punches:
            px = SPLIT_X + int(wrist[0] * SPLIT_X)
            py = int(wrist[1] * HEIGHT)
            for t in targets:
                if not t.active:
                    continue
                cx = SPLIT_X + (WIDTH - SPLIT_X) // 2
                cy = HEIGHT // 2
                tx = t.start_x * (1 - t.progress) + cx * t.progress
                ty = t.start_y * (1 - t.progress) + cy * t.progress
                scale = MIN_SCALE + (MAX_SCALE - MIN_SCALE) * t.progress
                tr = int(TARGET_RADIUS * scale)
                if (px - tx) ** 2 + (py - ty) ** 2 <= (tr + 12) ** 2 and side == t.side:
                    t.active = False
                    score += 1
                    # Spawn impact sparks
                    for _ in range(10):
                        angle = random.random() * math.tau
                        speed = 120 + 180 * random.random()
                        sparks.append(Spark(x=tx, y=ty, vx=math.cos(angle) * speed, vy=math.sin(angle) * speed, life=0.4))

        targets = [t for t in targets if t.active]

        # Draw base
        screen.fill((18, 22, 26))

        # Left: camera feed + pose overlay
        cam = frame.copy()
        if results.pose_landmarks:
            mp_drawing.draw_landmarks(
                cam,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style(),
            )
        cam = cv2.cvtColor(cam, cv2.COLOR_BGR2RGB)
        cam = cv2.resize(cam, (SPLIT_X, HEIGHT))
        cam_surface = pygame.surfarray.make_surface(cam.swapaxes(0, 1))
        screen.blit(cam_surface, (0, 0))

        # Left HUD meters
        meter_bg = (24, 28, 34)
        meter_fg = (98, 196, 255)
        pygame.draw.rect(screen, meter_bg, pygame.Rect(12, 12, 180, 64), border_radius=6)
        # Simple meter values (punch based on count; kick/idle placeholders)
        punch_val = min(len(punches) * 0.5, 1.0)
        kick_val = 0.0
        idle_val = 1.0 - punch_val
        for idx, (label, val) in enumerate([("PUNCH", punch_val), ("KICK", kick_val), ("IDLE", idle_val)]):
            y = 18 + idx * 18
            pygame.draw.rect(screen, (40, 45, 52), pygame.Rect(20, y, 120, 12))
            pygame.draw.rect(screen, meter_fg, pygame.Rect(20, y, int(120 * val), 12))
            text = font.render(f"{label}: {val * 100:4.1f}%", True, (230, 230, 230))
            screen.blit(text, (148, y - 2))

        # Right: game arena
        arena_rect = pygame.Rect(SPLIT_X, 0, SPLIT_X, HEIGHT)
        pygame.draw.rect(screen, (10, 12, 16), arena_rect)

        # Arena grid
        grid_color = (38, 44, 54)
        for x in range(SPLIT_X, WIDTH, 30):
            pygame.draw.line(screen, grid_color, (x, 0), (x, HEIGHT))
        for y in range(0, HEIGHT, 30):
            pygame.draw.line(screen, grid_color, (SPLIT_X, y), (WIDTH, y))

        # Draw targets (right side)
        # Draw targets (approaching the camera point)
        cx = SPLIT_X + (WIDTH - SPLIT_X) // 2
        cy = HEIGHT // 2
        for t in targets:
            tx = t.start_x * (1 - t.progress) + cx * t.progress
            ty = t.start_y * (1 - t.progress) + cy * t.progress
            scale = MIN_SCALE + (MAX_SCALE - MIN_SCALE) * t.progress
            tr = int(TARGET_RADIUS * scale)
            color = (110, 200, 255) if t.side == "L" else (110, 255, 160)
            pygame.draw.circle(screen, color, (int(tx), int(ty)), tr)

        # Draw sparks
        for s in sparks:
            pygame.draw.circle(screen, (255, 220, 160), (int(s.x), int(s.y)), 3)

        # Draw punches (right side marker only)
        for side, wrist in punches:
            px = SPLIT_X + int(wrist[0] * SPLIT_X)
            py = int(wrist[1] * HEIGHT)
            color = (110, 200, 255) if side == "L" else (110, 255, 160)
            pygame.draw.circle(screen, color, (px, py), 12)

        # HUD
        text = font.render(f"Hits: {score}", True, (230, 230, 230))
        screen.blit(text, (SPLIT_X + 12, 10))

        pygame.display.flip()
        clock.tick(FPS)

    cap.release()
    pose.close()
    pygame.quit()


if __name__ == "__main__":
    main()
