"""Fetch 20 complete training sequences from Zenodo without storing the 4 GB ZIP."""
from pathlib import Path
import subprocess
from tempfile import TemporaryFile
from zipfile import ZipFile

ROOT = Path("data/geo")
URL = "https://zenodo.org/records/4432143/files/SpotGEOv2.zip"
# Central directory offset and archive size for this immutable record.
INDEX, SIZE = 4226577622, 4230495720


def fetch(name, start, stop):
    path = ROOT / name
    length = stop - start
    if not path.exists() or path.stat().st_size != length:
        subprocess.run(["curl", "-fsSL", "--retry", "2", "--max-time", "180",
                        "--max-filesize", str(length), "-r", f"{start}-{stop-1}",
                        URL, "-o", str(path)], check=True)
    if path.stat().st_size != length:
        raise ValueError("Incomplete byte range")
    return path


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    # Sparse file preserves ZIP offsets while storing only selected ranges.
    with TemporaryFile(dir=ROOT) as stream:
        stream.seek(INDEX)
        stream.write(fetch("index", INDEX, SIZE).read_bytes())
        with ZipFile(stream) as archive:
            extract(stream, archive)


def extract(stream, archive):
    images = [i for i in archive.infolist() if "/train/" in i.filename
              and i.filename.endswith(".png")]
    for name, entries, end in [
        ("labels", [archive.getinfo("SpotGEOv2/train_anno.json")],
         archive.getinfo("SpotGEOv2/test_anno.json")),
        ("frames", images[:100], images[100]),
    ]:
        base = entries[0].header_offset
        stream.seek(base)
        stream.write(fetch(name, base, end.header_offset).read_bytes())
        for info in entries:
            out = ROOT / Path(info.filename).relative_to("SpotGEOv2")
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(archive.read(info))
    (ROOT / "ids.txt").write_text("".join(
        Path(i.filename).parent.name + "\n" for i in images[:100:5]))


if __name__ == "__main__":
    main()
