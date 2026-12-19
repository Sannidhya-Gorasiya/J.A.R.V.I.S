"""
Voice switch for hand tracking.

The tracker is preloaded at launch with the camera closed (core/hands.py), so
"start hand tracking" only has to open the camera. The camera is never opened
until you ask, and "stop hand tracking" releases it — the light goes off.
"""


def hand_tracking(parameters: dict, player=None) -> str:
    action = str((parameters or {}).get("action") or "").strip().lower()
    if player is None or not hasattr(player, "set_hand_tracking"):
        return "Hand tracking needs the JARVIS interface."
    if action == "status":
        return ("Hand tracking is on — the camera is open."
                if player.hand_tracking_on else
                "Hand tracking is off — the camera is closed.")
    on = action in ("start", "on", "enable")
    player.set_hand_tracking(on)
    return ("Hand tracking started — the camera is now on."
            if on else "Hand tracking stopped — the camera is off.")


TOOL = {
    "name": "hand_tracking",
    "description": (
        "Turn hand tracking (controlling the HUD sphere with your hands) on or off. "
        "Starting it opens the webcam; stopping it releases the webcam. Call this "
        "immediately when the user says 'start/stop hand tracking', 'enable hand "
        "control', 'turn off the camera tracking' and the like. Never start it "
        "unless the user asked."
    ),
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "action": {
                "type": "STRING",
                "enum": ["start", "stop", "status"],
                "description": "start = open the camera and track hands, stop = release the camera, status = report.",
            },
        },
        "required": ["action"],
    },
    "handler": hand_tracking,
}
