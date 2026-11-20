#!/usr/bin/env python3
"""Cut a ROS 2 (Jazzy) bag to an exact fixed-length time window.

By default two std_msgs/Empty messages are written on /cut_marker, one at the
window start and one at the window end, so `ros2 bag info` reports the
duration exactly (e.g. 60.000000000 s). Use --no-exact to skip them.

Examples:
  cut_bag.py my_bag                      # first 60 s  -> my_bag_cut
  cut_bag.py my_bag -d 60 -o out_bag     # first 60 s  -> out_bag
  cut_bag.py my_bag --offset 2.28        # 60 s starting 2.28 s in
  cut_bag.py my_bag --from-end           # last 60 s
  cut_bag.py my_bag --center             # middle 60 s
  cut_bag.py my_bag --no-exact           # real messages only, no markers
"""
import argparse
import os
import sys

import rosbag2_py
from rclpy.serialization import serialize_message
from std_msgs.msg import Empty


def make_topic(name, type_, fmt="cdr"):
    """Build TopicMetadata across rosbag2_py versions (Jazzy added an `id` field)."""
    try:
        return rosbag2_py.TopicMetadata(id=0, name=name, type=type_, serialization_format=fmt)
    except TypeError:
        return rosbag2_py.TopicMetadata(name=name, type=type_, serialization_format=fmt)


def main():
    p = argparse.ArgumentParser(description="Cut a ROS 2 bag to an exact duration.")
    p.add_argument("input", help="input bag directory")
    p.add_argument("-o", "--output", help="output bag directory (default: <input>_cut)")
    p.add_argument("-d", "--duration", type=float, default=60.0, help="length in seconds (default 60)")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--offset", type=float, default=0.0, help="seconds from bag start to begin the cut")
    g.add_argument("--from-end", action="store_true", help="keep the last <duration> seconds")
    g.add_argument("--center", action="store_true", help="keep the middle <duration> seconds")
    p.add_argument("-s", "--storage", help="output storage id (default: same as input)")
    p.add_argument("--marker-topic", default="/cut_marker", help="topic for boundary markers")
    p.add_argument("--no-exact", action="store_true", help="don't write boundary marker messages")
    args = p.parse_args()

    in_bag = args.input.rstrip("/")
    out_bag = args.output or f"{in_bag}_cut"
    if os.path.exists(out_bag):
        sys.exit(f"Output '{out_bag}' already exists; remove it or pass -o.")

    meta = rosbag2_py.Info().read_metadata(in_bag, "")
    bag_start = meta.starting_time.nanoseconds
    bag_len = meta.duration.nanoseconds
    dur = int(round(args.duration * 1e9))

    if dur > bag_len:
        sys.exit(f"Requested {args.duration:.3f} s but bag is only {bag_len / 1e9:.3f} s.")

    if args.from_end:
        offset = bag_len - dur
    elif args.center:
        offset = (bag_len - dur) // 2
    else:
        offset = int(round(args.offset * 1e9))
        if offset < 0 or offset + dur > bag_len:
            sys.exit("Offset + duration falls outside the bag.")

    start = bag_start + offset
    end = start + dur
    storage = args.storage or meta.storage_identifier
    exact = not args.no_exact

    print(f"Input : {in_bag} ({bag_len / 1e9:.3f} s, {meta.storage_identifier})")
    print(f"Cut   : {offset / 1e9:.3f} s -> {(offset + dur) / 1e9:.3f} s  ({dur / 1e9:.9f} s)")
    print(f"Output: {out_bag} ({storage}){'  + markers on ' + args.marker_topic if exact else ''}")

    # --- open reader ---
    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=in_bag, storage_id=meta.storage_identifier),
        rosbag2_py.ConverterOptions(input_serialization_format="", output_serialization_format=""),
    )
    topics = reader.get_all_topics_and_types()
    if exact and any(t.name == args.marker_topic for t in topics):
        sys.exit(f"Topic {args.marker_topic} already exists in the bag; pick another with --marker-topic.")

    # --- open writer ---
    writer = rosbag2_py.SequentialWriter()
    writer.open(
        rosbag2_py.StorageOptions(uri=out_bag, storage_id=storage),
        rosbag2_py.ConverterOptions(input_serialization_format="cdr", output_serialization_format="cdr"),
    )
    for t in topics:
        writer.create_topic(t)

    marker = serialize_message(Empty()) if exact else None
    if exact:
        writer.create_topic(make_topic(args.marker_topic, "std_msgs/msg/Empty"))
        writer.write(args.marker_topic, marker, start)

    # --- copy messages in [start, end] ---
    reader.seek(start)
    count = 0
    while reader.has_next():
        topic, data, t = reader.read_next()
        if t > end:
            break
        if t >= start:
            writer.write(topic, data, t)
            count += 1

    if exact:
        writer.write(args.marker_topic, marker, end)

    del writer  # flush and close the bag
    del reader

    out_meta = rosbag2_py.Info().read_metadata(out_bag, "")
    print(f"Done. Copied {count} messages. "
          f"Output duration: {out_meta.duration.nanoseconds / 1e9:.9f} s")


if __name__ == "__main__":
    main()
