"""Reproduce the two bundled wheels from hash-verified release artifacts.

Uses only the standard library; runs on Linux or Windows without a compiler.
See wheels/README.md for download URLs and provenance.
"""

import argparse
import base64
import csv
from email.parser import BytesParser
import hashlib
import io
from pathlib import Path
import tarfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


def checked(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise SystemExit(f"SHA256 mismatch: {path}")
    return io.BytesIO(data)


def write_wheel(destination, name, version, tag, files):
    info = f"{name}-{version}.dist-info"
    files[f"{info}/WHEEL"] = (
        "Wheel-Version: 1.0\nGenerator: ExploreMag prepare_wheels.py\n"
        f"Root-Is-Purelib: {'true' if tag == 'py3-none-any' else 'false'}\n"
        f"Tag: {tag}\n"
    ).encode()
    files[f"{info}/top_level.txt"] = f"{name}\n".encode()
    record = io.StringIO(newline="")
    writer = csv.writer(record, lineterminator="\n")
    for path, data in sorted(files.items()):
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=")
        writer.writerow([path, "sha256=" + digest.decode(), len(data)])
    writer.writerow([f"{info}/RECORD", "", ""])
    files[f"{info}/RECORD"] = record.getvalue().encode()
    output = destination / f"{name}-{version}-{tag}.whl"
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as wheel:
        for path, data in sorted(files.items()):
            entry = ZipInfo(path, date_time=(2026, 12, 5, 0, 0, 0))
            entry.compress_type = ZIP_DEFLATED
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            wheel.writestr(entry, data)
    print(f"{output.name}  sha256:{hashlib.sha256(output.read_bytes()).hexdigest()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-zip", type=Path, required=True)
    parser.add_argument("--aacgm-source", type=Path, required=True)
    parser.add_argument("--wget-source", type=Path, required=True)
    args = parser.parse_args()
    destination = Path(__file__).resolve().parent / "wheels"
    destination.mkdir(exist_ok=True)

    release_data = checked(args.release_zip, "83b32682adaaab66085375d082e05cb560959ada215f4c542de980e0fbf5fee8")
    source_data = checked(args.aacgm_source, "76fa1d616cabccd27a56dae65d0a76a18be0644380698e354e9fe415a7b44d0e")
    wget_data = checked(args.wget_source, "35e630eca2aa50ce998b9b1a127bb26b30dfee573702782aa982f875e3f16061")
    files = {}
    with tarfile.open(fileobj=source_data) as source, ZipFile(release_data) as release:
        for member in source.getmembers():
            relative = member.name.removeprefix("aacgmv2-2.6.3/")
            if member.isfile() and relative.startswith("aacgmv2/") and "/tests/" not in relative:
                if relative.endswith((".py", ".asc", ".txt")):
                    files[relative] = source.extractfile(member).read()
        # Keep the exact native extension used in ExploreMag's published build.
        binary = "aacgmv2/_aacgmv2.cp311-win_amd64.pyd"
        files[binary] = release.read("ExploreMag/_internal/" + binary)
        assert hashlib.sha256(files[binary]).hexdigest() == "8e8341cbf0dc69c6d727ee03185e57b0777c807f93937a786724d126d8f56f0d"
        # Confirm that the release and upstream coefficient files are identical.
        for path, data in files.items():
            if path.endswith(".asc") or path == "aacgmv2/magmodel_1590-2020.txt":
                if release.read("ExploreMag/_internal/" + path) != data:
                    raise SystemExit(f"Release coefficient mismatch: {path}")
        info = "aacgmv2-2.6.3.dist-info"
        metadata = BytesParser().parsebytes(release.read("ExploreMag/_internal/aacgmv2.egg-info/PKG-INFO"))
        # Egg metadata stores requirements separately; wheels use Requires-Dist.
        metadata["Requires-Dist"] = "numpy"
        files[f"{info}/METADATA"] = metadata.as_bytes()
        for license_name in ("LICENSE", "LICENSE-AstAlg.txt"):
            files[f"{info}/{license_name}"] = source.extractfile("aacgmv2-2.6.3/" + license_name).read()
    write_wheel(destination, "aacgmv2", "2.6.3", "cp311-cp311-win_amd64", files)

    # wget is pure Python, but PyPI only distributes its source archive.
    with ZipFile(wget_data) as source:
        files = {
            "wget.py": source.read("wget-3.2/wget.py"),
            "wget-3.2.dist-info/METADATA": source.read("wget-3.2/PKG-INFO"),
            "wget-3.2.dist-info/README.txt": source.read("wget-3.2/README.txt"),
        }
    write_wheel(destination, "wget", "3.2", "py3-none-any", files)


if __name__ == "__main__":
    main()
