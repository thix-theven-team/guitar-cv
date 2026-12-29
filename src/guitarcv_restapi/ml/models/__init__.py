from .press_tracker import PressTracker


def __getattr__(name):
    if name == "ModelStore":
        from .model_store import ModelStore
        return ModelStore
    if name == "MediaPipeFingers":
        from .mediapipe_fingers import MediaPipeFingers
        return MediaPipeFingers
    raise AttributeError(name)
