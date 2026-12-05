import cv2
import numpy as np

def draw_hud(frame, scene_index, scenes, mode, status, locked, speed,
             progress, effect, frame_index, total_frames, fps, calibrated,
             command_detected, control_detected, message=''):
    # OpenCV uses BGR. Draw on a separate display canvas.
    canvas = frame.copy() if frame.shape[:2] == (540, 960) else cv2.resize(frame, (960, 540), interpolation=cv2.INTER_CUBIC)
    cyan = (235, 220, 70)
    white = (235, 245, 250)
    muted = (160, 175, 185)
    accent = (80, 90, 255) if locked else cyan
    overlay = canvas.copy()
    for a, b in [((0, 0), (959, 79)), ((0, 438), (959, 539)),
                 ((16, 96), (245, 180)), ((716, 96), (944, 180))]:
        cv2.rectangle(overlay, a, b, (12, 20, 28), -1)
    canvas = cv2.addWeighted(overlay, .78, canvas, .22, 0)
    def text(value, x, y, scale=.48, color=white, thickness=1):
        cv2.putText(canvas, str(value), (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, color, thickness, cv2.LINE_AA)
    text('CHRONOVISION', 24, 34, .85, cyan, 2)
    text('TEMPORAL CONTROL SYSTEM  /  V1.0', 25, 59, .43, muted)
    text('TRACKING FPS  %04.1f' % fps, 720, 30, .48, white)
    text('TIME LOCKED' if locked else 'TIME UNLOCKED', 720, 57, .55, accent, 2)
    cv2.line(canvas, (24, 78), (936, 78), cyan, 1, cv2.LINE_AA)
    text('ACTIVE SCENE  %02d/%02d' % (scene_index+1, len(scenes)), 28, 117, .43, muted)
    text(scenes[scene_index][0].upper(), 28, 145, .76, white, 2)
    text('FX / ' + effect, 28, 169, .43, cyan)
    text('TEMPORAL STATE', 728, 117, .43, muted)
    text(status, 728, 144, .49, accent, 1)
    text(mode + ('  %+.2fx' % speed if mode == 'VELOCITY' else ''), 728, 169, .48, white)
    for x, y, dx, dy in [(18, 196, 1, 1), (942, 196, -1, 1), (18, 420, 1, -1), (942, 420, -1, -1)]:
        cv2.line(canvas, (x,y), (x+dx*22,y), cyan, 2, cv2.LINE_AA)
        cv2.line(canvas, (x,y), (x,y+dy*22), cyan, 2, cv2.LINE_AA)
    if message:
        text(message, 28, 210, .52, cyan)
    text('LEFT / COMMAND: ' + ('ONLINE' if command_detected else 'OFFLINE'), 24, 459, .43, cyan if command_detected else muted)
    text('RIGHT / TIME: ' + ('ONLINE' if control_detected else 'OFFLINE'), 370, 459, .43, cyan if control_detected else muted)
    text('CALIBRATED' if calibrated else 'CALIBRATION REQUIRED', 728, 459, .43, white)
    p = float(np.clip(progress, 0, 100))
    x0, x1, y = 24, 936, 485
    pos = int(x0+(x1-x0)*p/100)
    cv2.line(canvas, (x0,y), (x1,y), (75,85,95), 5, cv2.LINE_AA)
    cv2.line(canvas, (x0,y), (pos,y), accent, 5, cv2.LINE_AA)
    for i in range(21):
        x = int(x0+(x1-x0)*i/20)
        cv2.line(canvas, (x,y+8), (x,y+ (17 if i%5==0 else 12)), muted, 1)
    cv2.circle(canvas, (pos,y), 6, white, -1, cv2.LINE_AA)
    text('FRAME %d / %d' % (frame_index, total_frames-1), 24, 525, .48, muted)
    text('%05.1f%%' % p, 850, 525, .65, accent, 2)
    return canvas


