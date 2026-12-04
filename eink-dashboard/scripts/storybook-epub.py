#!/opt/homebrew/bin/python3
"""
Builds the desk story book (DECISIONS #95) as an EPUB from the frames the storybook job saved
in Dropbox: one chapter per day, one frame per story moment (the first one saved for it, by the
index's `moment` key), captioned with the moment's start time. A frame whose story text and log (the page below the
scene) match the last kept frame's is the same moment again and is left out: rows saved while the
engine could not say the moment carry no key, and repeated what was already showing. Prints counts only: the story is
a surprise (#93). Runs every night (com.eink.storybook-epub) and by hand; reads only Dropbox.

    /opt/homebrew/bin/python3 -I scripts/storybook-epub.py [FOLDER] [OUT.epub]   (-I: ignore user site-packages)
"""

import json
import sys
import zipfile
import zlib
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

def dropbox_root() -> Path:
    """This Mac's Dropbox, from ~/.config/eink/paths.json like scripts/eink-paths.mjs (DECISIONS #99)."""
    try:
        return Path(json.loads((Path.home() / ".config" / "eink" / "paths.json").read_text())["dropbox"])
    except (OSError, ValueError, KeyError):
        return Path("/Volumes/SamsungSSD/.CloudStorage/Data/Dropbox")


FOLDER = Path(sys.argv[1]) if len(sys.argv) > 1 else dropbox_root() / "00_STORYBOOK_SURPRISE_do_not_open"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else FOLDER / "storybook.epub"
TITLE = "The Desk Story"
CHICAGO = ZoneInfo("America/Chicago")
SCENE_BOTTOM = 352   # src/hud/castaway-page.ts: the story text and log are drawn below this row
LOG = Path.home() / "Library" / "Logs" / "eink-series" / "storybook.log"


def frames(day_dir: Path) -> list[dict]:
    rows = [json.loads(line) for line in (day_dir / "index.jsonl").read_text().splitlines() if line.strip()]
    return sorted(rows, key=lambda r: r["at"])


def text_area(png: bytes):
    """The raw rows below the scene of a PNG as src/png.ts writes it (unfiltered), or None."""
    pos, ihdr, idat = 8, None, []
    while pos + 8 <= len(png):
        length, kind = int.from_bytes(png[pos:pos + 4], "big"), png[pos + 4:pos + 8]
        if kind == b"IHDR":
            ihdr = png[pos + 8:pos + 8 + length]
        elif kind == b"IDAT":
            idat.append(png[pos + 8:pos + 8 + length])
        pos += 12 + length
    if not ihdr or ihdr[12] != 0:
        return None
    width, height = int.from_bytes(ihdr[0:4], "big"), int.from_bytes(ihdr[4:8], "big")
    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}.get(ihdr[9], 0)
    stride = 1 + -(-width * ihdr[8] * channels // 8)
    try:
        raw = zlib.decompress(b"".join(idat))
    except zlib.error:
        return None
    if not channels or len(raw) < stride * height or any(raw[y * stride] for y in range(SCENE_BOTTOM, height)):
        return None
    return raw[SCENE_BOTTOM * stride:stride * height]


def one_per_moment(day_dir: Path, rows: list) -> list:
    """The first saved frame of each moment, in time order, with its caption."""
    kept, seen, last_text = [], set(), None
    for r in rows:
        key = r.get("moment") or r["file"]
        if key in seen:
            continue
        seen.add(key)
        text = text_area((day_dir / r["file"]).read_bytes())
        if text is not None and text == last_text:
            continue
        last_text = text
        start = r.get("moment_start")
        caption = (datetime.fromisoformat(start.replace("Z", "+00:00")).astimezone(CHICAGO).strftime("%H:%M")
                   if start else r["time"])
        kept.append({**r, "caption": caption})
    return kept


def page(title: str, body: str) -> str:
    return ('<?xml version="1.0" encoding="utf-8"?>\n<!DOCTYPE html>\n'
            '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">'
            f'<head><meta charset="utf-8"/><title>{title}</title><link rel="stylesheet" href="book.css"/></head>'
            f'<body>{body}</body></html>')


def main() -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    days = sorted(d for d in FOLDER.iterdir() if d.is_dir() and (d / "index.jsonl").exists())
    chapters, images, total, kept_total = [], [], 0, 0
    for d in days:
        rows = frames(d)
        total += len(rows)
        kept = one_per_moment(d, rows)
        if not kept:
            continue
        n = len(chapters) + 1
        figures = []
        for r in kept:
            name = f"img/{d.name}-{Path(r['file']).stem}.png"
            images.append((name, d / r["file"]))
            figures.append(f'<figure><img src="{name}" alt="{r["caption"]}"/><figcaption>{r["caption"]}</figcaption></figure>')
        heading = f"Day {kept[0]['day']}"
        chapters.append((f"day{n:03d}.xhtml", heading,
                         page(heading, f'<h1>{heading}</h1><p class="date">{d.name}</p>{"".join(figures)}')))
        kept_total += len(kept)
        print(f"{d.name}: {len(kept)} moments from {len(rows)} frames")

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest = "".join(f'<item id="c{i}" href="{f}" media-type="application/xhtml+xml"/>' for i, (f, _, _) in enumerate(chapters))
    manifest += "".join(f'<item id="i{i}" href="{n}" media-type="image/png"/>' for i, (n, _) in enumerate(images))
    spine = "".join(f'<itemref idref="c{i}"/>' for i in range(len(chapters)))
    opf = ('<?xml version="1.0" encoding="utf-8"?>\n<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="id">'
           '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
           f'<dc:identifier id="id">urn:eink:desk-story</dc:identifier><dc:title>{TITLE}</dc:title><dc:language>en</dc:language>'
           f'<dc:creator>Claude</dc:creator><meta property="dcterms:modified">{stamp}</meta></metadata>'
           '<manifest><item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>'
           f'<item id="css" href="book.css" media-type="text/css"/>{manifest}</manifest><spine>{spine}</spine></package>')
    nav = page("Contents", '<nav epub:type="toc"><h1>Contents</h1><ol>'
               + "".join(f'<li><a href="{f}">{t}</a></li>' for f, t, _ in chapters) + "</ol></nav>")
    css = ("body{margin:0 4%;font-family:serif}h1{text-align:center;margin:1.5em 0 .2em}"
           ".date{text-align:center;margin:0 0 1.5em}figure{margin:0 0 1.5em;page-break-inside:avoid}"
           "img{width:100%;height:auto;display:block}figcaption{text-align:center;font-size:.8em}")

    with zipfile.ZipFile(OUT, "w") as z:
        z.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        z.writestr("META-INF/container.xml",
                   '<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                   '<rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles></container>',
                   compress_type=zipfile.ZIP_DEFLATED)
        z.writestr("OEBPS/content.opf", opf, compress_type=zipfile.ZIP_DEFLATED)
        z.writestr("OEBPS/nav.xhtml", nav, compress_type=zipfile.ZIP_DEFLATED)
        z.writestr("OEBPS/book.css", css, compress_type=zipfile.ZIP_DEFLATED)
        for f, _, html in chapters:
            z.writestr(f"OEBPS/{f}", html, compress_type=zipfile.ZIP_DEFLATED)
        for name, src in images:
            z.write(src, f"OEBPS/{name}", compress_type=zipfile.ZIP_STORED)
    line = f"{kept_total} moments from {total} frames in {len(chapters)} chapters -> {OUT} ({OUT.stat().st_size // 1024} KB)"
    print(line)
    with open(LOG, "a") as f:
        f.write(f"{datetime.now(timezone.utc).isoformat(timespec='milliseconds').replace('+00:00', 'Z')} epub: {line}\n")


if __name__ == "__main__":
    main()
