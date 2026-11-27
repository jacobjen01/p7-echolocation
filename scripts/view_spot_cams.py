#!/usr/bin/env python3
"""Show all of Spot's cameras tiled in one big window.

    front-right | front-left      (Spot's front cameras are crossed, so this
    left | back | right            order gives a natural forward view)

Usage: ./view_spot_cams.py [--scale 2.0] [--no-rotate]
Press q or Esc in the window to quit.

Runs on the laptop or in the container. Uses UDP-only DDS so it also works
from the host against the container (see docker-compose.yml).
"""

import argparse
import os

os.environ.setdefault('FASTDDS_BUILTIN_TRANSPORTS', 'UDPv4')

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import rclpy  # noqa: E402
from rclpy.node import Node  # noqa: E402
from sensor_msgs.msg import CompressedImage  # noqa: E402

# Rotations to make each camera upright (Spot SDK uses -78/-102 deg for the
# front pair; 90 deg is close enough for viewing).
ROTATE = {
    'frontleft': cv2.ROTATE_90_CLOCKWISE,
    'frontright': cv2.ROTATE_90_CLOCKWISE,
    'right': cv2.ROTATE_180,
}
LAYOUT = [['frontright', 'frontleft'], ['left', 'back', 'right']]
WINDOW = 'Spot cameras'


class Viewer(Node):

    def __init__(self, rotate):
        super().__init__('spot_cam_viewer')
        self.rotate = rotate
        self.images = {}
        for row in LAYOUT:
            for cam in row:
                self.create_subscription(
                    CompressedImage, f'/spot/camera/{cam}_fisheye_image/compressed',
                    lambda msg, cam=cam: self.on_image(cam, msg), 5)

    def on_image(self, cam, msg):
        img = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return
        if self.rotate and cam in ROTATE:
            img = cv2.rotate(img, ROTATE[cam])
        self.images[cam] = img


def label(img, text):
    cv2.putText(img, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3)
    cv2.putText(img, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 1)
    return img


def compose(images, tile_h):
    rows = []
    for row in LAYOUT:
        tiles = []
        for cam in row:
            img = images.get(cam)
            if img is None:
                img = np.zeros((240, 320, 3), np.uint8)
                text = f'{cam} (waiting)'
            else:
                text = cam
            w = int(img.shape[1] * tile_h / img.shape[0])
            tiles.append(label(cv2.resize(img, (w, tile_h)), text))
        rows.append(np.hstack(tiles))
    # Stretch every row to the widest one, so the (portrait) front pair is
    # shown bigger instead of leaving black bars beside it.
    width = max(r.shape[1] for r in rows)
    rows = [cv2.resize(r, (width, int(r.shape[0] * width / r.shape[1]))) for r in rows]
    return np.vstack(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scale', type=float, default=2.0,
                    help='tile height = 240 px * scale (default 2.0)')
    ap.add_argument('--no-rotate', action='store_true', help='show images as Spot sends them')
    args = ap.parse_args()

    rclpy.init()
    node = Viewer(rotate=not args.no_rotate)
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.05)
            cv2.imshow(WINDOW, compose(node.images, int(240 * args.scale)))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
