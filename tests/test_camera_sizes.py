from robotd.backends.realsense import camera_sizes


def test_camera_sizes():
    assert camera_sizes("front=1280x720, top=640x480") == {"front": (1280, 720), "top": (640, 480)}
    assert camera_sizes(None) == {} and camera_sizes("") == {}


def test_agent_view_of_a_1280x720_frame_is_the_640x480_view():
    import numpy as np
    from robotd.backends.realsense import agent_view
    rgb = np.zeros((720, 1280, 3), np.uint8)
    rgb[:, 160:1120] = 255                                   # the 4:3 centre the 640x480 mode shows
    K = np.array([[910.3, 0, 640.0], [0, 910.3, 360.0], [0, 0, 1.0]])
    depth = np.ones((720, 1280), np.float32)
    out, K2, d = agent_view(rgb, K, depth)
    assert out.shape == (480, 640, 3) and d.shape == (480, 640) and out.min() == 255
    assert np.allclose(K2, [[910.3 * 2 / 3, 0, 320.0], [0, 910.3 * 2 / 3, 240.0], [0, 0, 1]])
    same = np.zeros((480, 640, 3), np.uint8)
    assert agent_view(same, K)[0] is same                    # already that size: unchanged
