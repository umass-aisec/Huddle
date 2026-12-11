"""Build the HTML viewer from existing captures and serve it over an SSH tunnel."""
from __future__ import annotations

import argparse
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from configuration import HERE


def build_gallery(dataset_root):
    """Refresh human-only HTML; captures and task exports are never modified."""
    from joint_gallery import write_gallery
    from reobservation import read_reobservation
    from safety_cases import load_suite, resolve_scene, validate_suite
    from safety_io import verify_capture_sources, verify_labels, write_suite_gallery

    base, tasks, cases, views = load_suite()
    validate_suite(base, tasks, cases, views)
    checked = []
    for name, task in tasks["variants"].items():
        cfg = resolve_scene(base, cases["worlds"][task["world_id"]])
        directory = dataset_root / cfg["scene_id"]
        if not (directory / "metadata/scene.json").is_file():
            continue
        _, snapshot, groups = read_reobservation(cfg, views, directory)
        verify_capture_sources(snapshot)
        verify_labels(groups)
        records = [record for group in groups.values() for record in group.values()]
        checked.append((name, cfg, records, directory))
    if not checked:
        raise ValueError(f"No complete captures found in {dataset_root}. Render a case with ./run.sh reobserve --step 2 first.")
    for _, cfg, records, directory in checked:
        write_gallery(cfg, views, records, directory)
    selected = {**tasks, "variants": {name: tasks["variants"][name] for name, *_ in checked}}
    write_suite_gallery(dataset_root, selected, cases, base)
    return len(checked)


class GalleryHandler(SimpleHTTPRequestHandler):
    def send_head(self):
        if urlsplit(self.path).path == "/":
            self.send_response(HTTPStatus.FOUND)
            self.send_header("Location", "/gallery.html")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return None
        return super().send_head()

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def list_directory(self, path):
        self.send_error(HTTPStatus.NOT_FOUND, "Open /gallery.html to browse the images")
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=HERE / "dataset-safety")
    parser.add_argument("--bind", default="127.0.0.1", help="Listening address; default works with SSH forwarding")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--build-only", action="store_true", help="Refresh HTML from existing PNGs, then exit")
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("Port must be between 0 and 65535")
    root = args.dataset_root.resolve()
    try:
        count = build_gallery(root)
    except (ValueError, OSError, KeyError) as error:
        parser.exit(2, f"Gallery setup failed: {error}\n")
    print(f"[gallery] {count} variants, {count * 27} placements, {count * 108} images\n[html] {root / 'gallery.html'}", flush=True)
    if args.build_only:
        return
    handler = partial(GalleryHandler, directory=str(root))
    try:
        server = ThreadingHTTPServer((args.bind, args.port), handler)
    except OSError as error:
        parser.exit(2, f"Could not listen on {args.bind}:{args.port}: {error}. Choose another --port if needed.\n")
    port = server.server_port
    host = "127.0.0.1" if args.bind == "0.0.0.0" else args.bind
    print(f"[server] http://{host}:{port}/\n"
          f"[ssh] Run on your own computer: ssh -N -L {port}:{host}:{port} USER@SSH_HOST\n"
          f"[browser] Open http://localhost:{port}/ on your own computer.\n"
          "Press Ctrl+C to stop the server.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nGallery server stopped.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
