"""Command-line entry point for the Classroom Focus Detector."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from core.bootstrap import bootstrap

logger = logging.getLogger(__name__)


def _make_demo_frames(n: int = 30):
    import numpy as np

    for i in range(n):
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        img[:] = (40, 40, 40)
        yield i, float(i), img


def _print_report(fp):
    report = fp.report()
    s = report["summary"]
    print("\n" + "=" * 56)
    print("CLASSROOM FOCUS REPORT")
    print("=" * 56)
    print(f"Duration:                {s.get('duration_sec', 0)} s")
    print(f"Snapshots:               {s.get('n_snapshots', 0)}")
    print(f"Avg engagement:          {s.get('avg_engagement', 0)}")
    print(f"Peak engagement:         {s.get('peak_engagement', 0)} @ {s.get('peak_time', 0)}s")
    print(f"Lowest engagement:       {s.get('lowest_engagement', 0)} @ {s.get('lowest_time', 0)}s")
    print(f"Longest attentive run:   {s.get('longest_attentive_stretch_sec', 0)} s")
    print(f"State distribution:      {s.get('state_distribution', {})}")
    print(f"Change points:           {len(report.get('change_points', []))}")
    print("Insights:")
    for ins in report.get("insights", []):
        print(f"  - {ins}")
    print(f"Privacy:                 {report.get('privacy', {})}")
    print("=" * 56)


def cmd_stream(args):
    bootstrap()
    from modules.ingestion.stream import resolve_source
    from pipeline.focus_pipeline import FocusPipeline

    fp = FocusPipeline()
    source = resolve_source(args.source)
    print(f"[stream] source={source} target_fps={fp.cfg.target_fps}")
    fp.run(source, max_frames=args.max_frames)
    _print_report(fp)


def cmd_offline(args):
    bootstrap()
    from pipeline.focus_pipeline import FocusPipeline
    from modules.export.reporter import ReportBuilder

    fp = FocusPipeline()
    print(f"[offline] video={args.video} max_frames={args.max_frames}")
    fp.run(args.video, max_frames=args.max_frames)
    _print_report(fp)

    if args.report:
        out = Path(args.report)
        rb = ReportBuilder()
        rb.save_json(fp.report(), out)
        rb.save_html(fp.report(), out.with_suffix(".html"))
        print(f"[offline] reports written to {out} and {out.with_suffix('.html')}")


def cmd_serve(args):
    bootstrap(print_banner=False)
    from api.server import serve

    serve(host=args.host, port=args.port)


def cmd_train(args):
    bootstrap()
    from training.train import train_daisee

    print(f"[train] DAiSEE root: {args.daisee_root}")
    print(f"[train] max_clips={args.max_clips or 'all'}, max_frames={args.max_frames}")
    out = train_daisee(
        Path(args.daisee_root),
        out=Path(args.out),
        max_clips=args.max_clips,
        max_frames=args.max_frames,
        target_fps=args.fps,
    )
    print(f"[train] Model saved to {out}")


def cmd_verify_dataset(args):
    bootstrap(print_banner=False)
    from training.prepare_daisee import dataset_stats

    print(json.dumps(dataset_stats(Path(args.daisee_root)), indent=2))


def cmd_demo(args):
    bootstrap()
    from pipeline.focus_pipeline import FocusPipeline

    fp = FocusPipeline()
    fp.start()
    print("[demo] running on synthetic frames (no camera)")
    for idx, ts, img in _make_demo_frames(args.frames):
        fp.process_frame(idx, ts, img)
    fp.stop()
    _print_report(fp)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="classroom-focus")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_stream = sub.add_parser("stream", help="Run on a live camera/RTSP stream")
    p_stream.add_argument("source", nargs="?", default=None)
    p_stream.add_argument("--max-frames", type=int, default=0)
    p_stream.set_defaults(func=cmd_stream)

    p_offline = sub.add_parser("offline", help="Process a video file")
    p_offline.add_argument("video")
    p_offline.add_argument("--max-frames", type=int, default=0)
    p_offline.add_argument("--report", default=None)
    p_offline.set_defaults(func=cmd_offline)

    p_serve = sub.add_parser("serve", help="Start API + dashboard")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.set_defaults(func=cmd_serve)

    p_train = sub.add_parser("train", help="Train on DAiSEE")
    p_train.add_argument("daisee_root", default="data/input/DAiSEE", nargs="?")
    p_train.add_argument("--out", default="models/weights/engagement_gb.joblib")
    p_train.add_argument("--max-clips", type=int, default=0)
    p_train.add_argument("--max-frames", type=int, default=30)
    p_train.add_argument("--fps", type=float, default=1.0)
    p_train.set_defaults(func=cmd_train)

    p_verify = sub.add_parser("verify-dataset", help="Check DAiSEE layout")
    p_verify.add_argument("daisee_root", default="data/input/DAiSEE", nargs="?")
    p_verify.set_defaults(func=cmd_verify_dataset)

    p_demo = sub.add_parser("demo", help="Run on synthetic frames")
    p_demo.add_argument("--frames", type=int, default=30)
    p_demo.set_defaults(func=cmd_demo)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
