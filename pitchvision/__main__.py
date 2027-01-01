"""CLI: pitchvision <command> ...  (or python -m pitchvision <command> ...)

  extract  VIDEO --out RUN [--device cuda] [--max-frames N]   (GPU)
  map      RUN [--video VIDEO]                          refit the pitch mapping of a run (CPU)
  analyze  RUN                                                 (CPU)
  scout    [--out report.html]                          season report from StatsBomb open data (CPU)
  render   RUN [--out showcase.mp4] [--style overlay|dashboard|playbook|field] (CPU)
  synthetic RUN [--seconds 60]                                 fake data, no GPU
  all      VIDEO --out RUN                                     extract + analyze + render

`extract` ends with `map`, so you only need `map` for runs made before it existed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv=None):
    from . import __version__

    ap = argparse.ArgumentParser(prog="pitchvision", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("extract")
    e.add_argument("video")
    e.add_argument("--out", required=True)
    e.add_argument("--models", default="models")
    e.add_argument("--device", default="cuda")
    e.add_argument("--max-frames", type=int)

    m = sub.add_parser("map")
    m.add_argument("run")
    m.add_argument("--video", help="where the video is now, if it has moved")

    a = sub.add_parser("analyze")
    a.add_argument("run")
    a.add_argument("--window", type=float, default=10.0)
    a.add_argument("--min-players", type=int, default=8)

    r = sub.add_parser("render")
    r.add_argument("run")
    r.add_argument("--out")
    r.add_argument("--start", type=int, default=0)
    r.add_argument("--end", type=int)
    r.add_argument("--teams", nargs=2, default=["Team A", "Team B"])
    r.add_argument("--style", choices=["overlay", "dashboard", "playbook", "field"], default="overlay")

    s = sub.add_parser("synthetic")
    s.add_argument("run")
    s.add_argument("--seconds", type=float, default=60)

    al = sub.add_parser("all")
    al.add_argument("video")
    al.add_argument("--out", required=True)
    al.add_argument("--models", default="models")
    al.add_argument("--device", default="cuda")
    al.add_argument("--max-frames", type=int)
    al.add_argument("--style", choices=["overlay", "dashboard", "playbook", "field"], default="overlay")

    sc = sub.add_parser("scout")
    sc.add_argument("--data", default="data/statsbomb")
    sc.add_argument("--out", default="runs/scout/leverkusen.html")

    args = ap.parse_args(argv)

    if args.cmd == "scout":
        from . import scout, season
        folder = season.download(Path(args.data))
        season.build(folder)
        scout.write_report(folder, "Bayer Leverkusen", Path(args.out))
        print(f"wrote {args.out}")
        return

    if args.cmd in ("extract", "all"):
        from .extract import extract
        extract(args.video, args.out, args.models, args.device, max_frames=args.max_frames)
    if args.cmd in ("extract", "map", "all"):
        from .camera import remap
        meta = remap(args.run if args.cmd == "map" else args.out, getattr(args, "video", None))
        print(f"pitch mapped on {meta['frames_with_homography']} of {meta['n_frames']} frames")
        if args.cmd != "all":
            return
    if args.cmd == "synthetic":
        from .synthetic import generate
        generate(args.run, seconds=args.seconds)
        print(f"wrote {args.run}; next: python -m pitchvision analyze {args.run}")
        return

    run = args.out if args.cmd == "all" else args.run
    if args.cmd in ("analyze", "all"):
        from .analyze import analyze
        kw = {} if args.cmd == "all" else {"window_s": args.window, "min_players": args.min_players}
        print(json.dumps(analyze(run, **kw), indent=2))
        if args.cmd == "analyze":
            return
    from .render import Showcase
    if getattr(args, "style", "overlay") == "playbook":
        from .playbook import Playbook as Showcase  # noqa: F811
    elif getattr(args, "style", "overlay") == "field":
        from .fieldviz import Field as Showcase  # noqa: F811
    out = getattr(args, "out", None) if args.cmd == "render" else None
    out = Path(out) if out else Path(run) / "showcase.mp4"
    teams = getattr(args, "teams", ["Team A", "Team B"])
    Showcase(run, team_names=tuple(teams)).render(out, getattr(args, "start", 0), getattr(args, "end", None),
                                                  style=args.style)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
