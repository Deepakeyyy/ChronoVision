import numpy as np

def update_time(calibrated, time_locked, scene_changed, control_detected, smoothed_distance, control_mode, min_distance, max_distance, total_frames, frame_index, frame_position, deadband, max_speed, neutral_zone, video_fps, delta_time):
    status = "PAUSED"
    # Independent temporal engine: once per webcam frame
    playback_speed = 0.0

    if not calibrated:

        status = "CALIBRATING"

    elif time_locked:

        status = "TIME LOCKED"

    elif scene_changed:

        status = "SCENE CHANGED"

    elif not control_detected or smoothed_distance is None:

        status = "NO CONTROL HAND"

    elif control_mode == "POSITION":

        target_frame = int(np.interp(
            smoothed_distance,
            [min_distance, max_distance],
            [0, total_frames - 1]
        ))

        difference = abs(
            target_frame - frame_index
        )

        if difference > deadband or (
            target_frame in (0, total_frames - 1)
            and difference > 0
        ):

            if target_frame > frame_index:
                status = "FORWARD"

            else:
                status = "REVERSE"

            frame_index = target_frame

        else:

            status = "FROZEN"

        frame_position = float(frame_index)

    elif control_mode == "VELOCITY":

        # Normalize distance between 0 and 1
        ratio = np.interp(
            smoothed_distance,
            [min_distance, max_distance],
            [0.0, 1.0]
        )

        # Convert distance to signed speed
        playback_speed = np.interp(
            ratio,
            [0.0, 0.5, 1.0],
            [-max_speed, 0.0, max_speed]
        )

        # Neutral zone
        if abs(ratio - 0.5) <= neutral_zone:

            playback_speed = 0.0

        # Update fractional frame position
        frame_position += (
            playback_speed
            * video_fps
            * delta_time
        )

        # Prevent crossing video boundaries
        frame_position = float(np.clip(
            frame_position,
            0,
            total_frames - 1
        ))

        frame_index = int(frame_position)

        if playback_speed > 0:

            status = "FORWARD"

        elif playback_speed < 0:

            status = "REVERSE"

        else:

            status = "FROZEN"

        if (
            frame_position == 0
            and playback_speed < 0
        ) or (
            frame_position == total_frames - 1
            and playback_speed > 0
        ):

            playback_speed = 0.0
            status = "VIDEO LIMIT"

    return frame_index, frame_position, playback_speed, status
