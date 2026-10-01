#!/usr/bin/env python3
"""Inspect an FSboard landmark shard without TensorFlow.

Each shard (e.g. daun_v3/landmarks/daun_v3-validation.arrow-00006-of-00020) is a
Feather table with a single `serialized` column; every row is a
tf.train.SequenceExample. We parse it with a minimal, wire-compatible copy of
TensorFlow's example.proto built at runtime, so only `protobuf` is needed.

Besides a summary (fps, resolution, frames, hand visibility), the script runs an
integrity check on the x/y/z landmark lists. In FSboard v13 we found that
y == x shifted by one value and z == x shifted by two for every frame, i.e. each
list is a window into a flattened [x0, y0, z0, x1, ...] buffer and most
landmarks are lost. See README.md, "Known issue".

Usage:
    python scripts/inspect_fsboard.py SHARD [--limit N] [--show K]
"""
import argparse
import collections

import numpy as np
import pyarrow.feather as feather
from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

PARTS = ("left_hand", "right_hand", "pose", "face")


def build_sequence_example_class():
    """Return a message class equivalent to tf.train.SequenceExample."""
    F = descriptor_pb2.FieldDescriptorProto
    rep, opt = F.LABEL_REPEATED, F.LABEL_OPTIONAL
    fdp = descriptor_pb2.FileDescriptorProto(
        name="fsboard_tf_example.proto", package="tfex", syntax="proto3")

    def add_message(name, fields, oneof=None):
        msg = fdp.message_type.add(name=name)
        if oneof:
            msg.oneof_decl.add(name=oneof)
        for number, (field_name, field_type, label, type_name) in enumerate(fields, 1):
            field = msg.field.add(name=field_name, number=number, type=field_type, label=label)
            if type_name:
                field.type_name = type_name
            if oneof:
                field.oneof_index = 0
        return msg

    def add_map(msg, field_name, value_type_name):
        entry = msg.nested_type.add(name=field_name.title().replace("_", "") + "Entry")
        entry.options.map_entry = True
        entry.field.add(name="key", number=1, type=F.TYPE_STRING, label=opt)
        entry.field.add(name="value", number=2, type=F.TYPE_MESSAGE, label=opt,
                        type_name=value_type_name)
        msg.field.add(name=field_name, number=1, type=F.TYPE_MESSAGE, label=rep,
                      type_name=f".tfex.{msg.name}.{entry.name}")

    add_message("BytesList", [("value", F.TYPE_BYTES, rep, None)])
    add_message("FloatList", [("value", F.TYPE_FLOAT, rep, None)])
    add_message("Int64List", [("value", F.TYPE_INT64, rep, None)])
    add_message("Feature", [("bytes_list", F.TYPE_MESSAGE, opt, ".tfex.BytesList"),
                            ("float_list", F.TYPE_MESSAGE, opt, ".tfex.FloatList"),
                            ("int64_list", F.TYPE_MESSAGE, opt, ".tfex.Int64List")],
                oneof="kind")
    add_map(add_message("Features", []), "feature", ".tfex.Feature")
    add_message("FeatureList", [("feature", F.TYPE_MESSAGE, rep, ".tfex.Feature")])
    add_map(add_message("FeatureLists", []), "feature_list", ".tfex.FeatureList")
    add_message("SequenceExample", [("context", F.TYPE_MESSAGE, opt, ".tfex.Features"),
                                    ("feature_lists", F.TYPE_MESSAGE, opt, ".tfex.FeatureLists")])

    pool = descriptor_pool.DescriptorPool()
    pool.AddSerializedFile(fdp.SerializeToString())
    desc = pool.FindMessageTypeByName("tfex.SequenceExample")
    if hasattr(message_factory, "GetMessageClass"):  # protobuf >= 4.21
        return message_factory.GetMessageClass(desc)
    return message_factory.MessageFactory(pool).GetPrototype(desc)


SequenceExample = build_sequence_example_class()


def values(feature):
    kind = feature.WhichOneof("kind")
    return list(getattr(feature, kind).value) if kind else []


def parse(serialized):
    """Return (context dict, feature_lists) for one serialized SequenceExample."""
    ex = SequenceExample()
    ex.ParseFromString(serialized)
    context = {}
    for key, feature in ex.context.feature.items():
        v = values(feature)
        v = v[0] if v else None
        context[key] = v.decode("utf-8") if isinstance(v, bytes) else v
    return context, ex.feature_lists.feature_list


def quantiles(a, qs=(0.05, 0.5, 0.95)):
    return " / ".join(f"{np.quantile(a, q):.2f}" for q in qs)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("shard")
    ap.add_argument("--limit", type=int, default=None, help="only read the first N sequences")
    ap.add_argument("--show", type=int, default=1, help="print details of the first K sequences")
    args = ap.parse_args()

    column = feather.read_table(args.shard, columns=["serialized"]).column("serialized")
    n_seq = len(column) if args.limit is None else min(args.limit, len(column))
    print(f"Shard: {args.shard}\nSequences read: {n_seq} of {len(column)}\n")

    fps, size, signers, n_frames, frames_per_char, dom_visible = (
        collections.Counter(), collections.Counter(), collections.Counter(), [], [], [])
    dominant = collections.Counter()
    check = collections.Counter()
    for i in range(n_seq):
        ctx, lists = parse(column[i].as_py())
        n = ctx["num_frames"]
        if i < args.show:
            print(f"--- sequence {i} ---")
            for key in sorted(ctx):
                print(f"  context {key:18s} = {ctx[key]!r}")
            for key in sorted(lists):
                lens = collections.Counter(len(values(f)) for f in lists[key].feature)
                print(f"  feature_list {key:22s} per-frame lengths {dict(lens)}")
            for h in ("right_hand", "left_hand"):
                frames = [(t, values(f)) for t, f in enumerate(lists[f"x_{h}"].feature) if values(f)]
                if frames:
                    t, x = frames[0]
                    print(f"  first visible {h} (frame {t}): x[:6] = {np.round(x[:6], 3).tolist()}")
            print()

        fps[round(ctx["image/frame_rate"], 2)] += 1
        size[f"{ctx['image/width']}x{ctx['image/height']}"] += 1
        signers[ctx["signer_id"]] += 1
        n_frames.append(n)
        frames_per_char.append(n / max(1, len(ctx["prompt"])))
        seen = {h: np.array([bool(values(f)) for f in lists[f"x_{h}"].feature])
                for h in ("left_hand", "right_hand")}
        dom = max(seen, key=lambda h: seen[h].sum())
        dominant[(ctx["signer_id"], dom)] += 1
        dom_visible.append(seen[dom].mean())

        for part in PARTS:
            for fx, fy, fz in zip(*(lists[f"{a}_{part}"].feature for a in "xyz")):
                x, y, z = values(fx), values(fy), values(fz)
                if not x:
                    continue
                check[part, "frames"] += 1
                check[part, "shifted"] += (x[1:] == y[:-1]) and (y[1:] == z[:-1])

    print("=== Summary ===")
    print(f"signers: {len(signers)}")
    print(f"fps: {fps.most_common(6)}")
    print(f"resolution (WxH): {size.most_common()}")
    print(f"frames per sequence  p5/median/p95: {quantiles(n_frames)}")
    print(f"frames per character p5/median/p95: {quantiles(frames_per_char)}")
    print(f"dominant-hand visible fraction p5/median/p95: {quantiles(dom_visible)}")
    left = sorted({s for (s, h), c in dominant.items() if h == "left_hand"})
    print(f"signers with >=1 left-dominant sequence: {left}")

    print("\n=== Integrity check: is y == x[1:] and z == x[2:] ? ===")
    corrupted = False
    for part in PARTS:
        frames, shifted = check[part, "frames"], check[part, "shifted"]
        if frames:
            print(f"{part:11s}: {shifted}/{frames} frames shifted")
            corrupted |= shifted == frames
    if corrupted:
        print("-> x/y/z are overlapping windows of one flattened [x0,y0,z0,x1,...] buffer.\n"
              "   Per hand only 23 of 63 values are real (landmarks 0-6 + x,y of 7);\n"
              "   these landmarks cannot be used for fingerspelling recognition.")
    else:
        print("-> OK: x/y/z look like independent coordinate lists.")


if __name__ == "__main__":
    main()
