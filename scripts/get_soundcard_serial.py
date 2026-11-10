#!/usr/bin/env python3
"""List every connected AudioMoth with its USB serial, USB port and ALSA card.

Usage:
    python3 list_audiomoths.py

Tip: plug the AudioMoths in one at a time and run this after each one,
so you know which serial belongs to which physical microphone.
"""

import glob
import os

AUDIOMOTH_VENDOR_ID = '16d0'
AUDIOMOTH_PRODUCT_ID = '06f3'


def read_sysfs(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def find_sound_cards():
    """Return {usb_device_path: alsa_card_number} for all USB sound cards."""
    cards = {}
    for card_path in glob.glob('/sys/class/sound/card[0-9]*'):
        card_number = int(os.path.basename(card_path)[len('card'):])
        interface_path = os.path.realpath(os.path.join(card_path, 'device'))
        cards[os.path.dirname(interface_path)] = card_number
    return cards


def find_audiomoths():
    """Return a list of dicts, one per AudioMoth found on the USB bus."""
    sound_cards = find_sound_cards()
    audiomoths = []

    for device_path in glob.glob('/sys/bus/usb/devices/*'):
        if read_sysfs(os.path.join(device_path, 'idVendor')) != AUDIOMOTH_VENDOR_ID:
            continue
        if read_sysfs(os.path.join(device_path, 'idProduct')) != AUDIOMOTH_PRODUCT_ID:
            continue

        real_path = os.path.realpath(device_path)
        audiomoths.append({
            'serial': read_sysfs(os.path.join(device_path, 'serial')) or '(no serial)',
            'usb_port': os.path.basename(real_path),   # e.g. 1-2.3 = bus 1, port 2, hub port 3
            'product': read_sysfs(os.path.join(device_path, 'product')) or '',
            'card': sound_cards.get(real_path),
        })

    return sorted(audiomoths, key=lambda m: m['usb_port'])


def main():
    audiomoths = find_audiomoths()

    if not audiomoths:
        print('No AudioMoths found.')
        print('Check that they are plugged in and switched to USB/OFF mode,')
        print("and that 'lsusb' shows a device with ID 16d0:06f3.")
        return

    print(f'Found {len(audiomoths)} AudioMoth(s):\n')
    print(f"{'Serial':<26} {'USB port':<12} {'ALSA card':<10} Product")
    print('-' * 75)
    for m in audiomoths:
        card = f"hw:{m['card']},0" if m['card'] is not None else 'none'
        print(f"{m['serial']:<26} {m['usb_port']:<12} {card:<10} {m['product']}")

    print('\nYAML snippet for mics.yaml:\n')
    print('    mic_ids: [' + ', '.join(f'"mic{i}"' for i in range(len(audiomoths))) + ']')
    print('    mics:')
    for i, m in enumerate(audiomoths):
        print(f'      mic{i}:')
        print(f'        serial: "{m["serial"]}"')
        print('        position: [0.00, 0.00, 0.00]')


if __name__ == '__main__':
    main()