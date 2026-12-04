from robotd.backends.realsense import camera_sizes


def test_camera_sizes():
    assert camera_sizes("front=1280x720, top=640x480") == {"front": (1280, 720), "top": (640, 480)}
    assert camera_sizes(None) == {} and camera_sizes("") == {}
