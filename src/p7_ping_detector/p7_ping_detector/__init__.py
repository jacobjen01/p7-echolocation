"""
Ping (chirp) detector for the echolocation tower. Independent of ROS.

Library use::

    from p7_ping_detector import load_config, PingDetector, Template

    cfg = load_config('config/ping_detector.yaml')
    det = PingDetector(cfg, Template.load(cfg.template_path()))
    for block in blocks:              # float audio, full scale = 1.0
        for ping in det.process(block):
            print(ping.sample_pos, ping.snr_db, ping.quality)
    det.flush()
"""

from .config import Config, load_config
from .detect import detect_array, Detection, PingDetector
from .template import Template

__all__ = ['Config', 'load_config', 'Detection', 'detect_array', 'PingDetector', 'Template']
