"""Install the exact Windows FFmpeg build used by this project."""
import hashlib
from http.client import HTTPException
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
DESTINATION = ROOT / "tools" / "ffmpeg"
VERSION = "ffmpeg-9.1-essentials_build"
ARCHIVE_BYTES = 36_671_021
ARCHIVE_SHA256 = "835b9a733445ba7a56a37a26cf7bde84e2f3ce7da2a8ec984276bb2abb1b922c"
SOURCES = (
    "https://github.com/GyanD/codexffmpeg/releases/download/9.1/ffmpeg-9.1-essentials_build.7z",
    "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.7z",
)
EXECUTABLES = {
    "ffmpeg.exe": "ed8f66cb877087a96f5bbb40a2944f0e764f2ad8870d5cb647360d912e62bc07",
    "ffprobe.exe": "df0199f606faa88e9ad192732a7c3987acfb647663534c297772e17730611a08",
    "ffplay.exe": "b548206c6ecfef75675816c04eda3ca7414dea31ce02ddfc016fd804e0c6a897",
}


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def matches_install(path):
    return all(
        (binary := path / "bin" / name).is_file() and sha256(binary) == expected
        for name, expected in EXECUTABLES.items()
    )


def download(url, archive):
    for _ in range(5):
        received = archive.stat().st_size if archive.exists() else 0
        if received == ARCHIVE_BYTES:
            return sha256(archive) == ARCHIVE_SHA256
        if received > ARCHIVE_BYTES:
            return False
        headers = {"Accept-Encoding": "identity", "User-Agent": "billiards-ai-setup"}
        if received:
            headers["Range"] = f"bytes={received}-"
        try:
            with urlopen(Request(url, headers=headers), timeout=45) as response:
                if response.status == 206:
                    if not response.headers.get("Content-Range", "").startswith(f"bytes {received}-"):
                        return False
                    mode = "ab"
                else:
                    mode = "wb"
                with archive.open(mode) as file:
                    shutil.copyfileobj(response, file, length=1024 * 1024)
        except (OSError, HTTPException):
            continue
    return (archive.is_file() and archive.stat().st_size == ARCHIVE_BYTES
            and sha256(archive) == ARCHIVE_SHA256)


def main():
    if matches_install(DESTINATION):
        print("FFmpeg 9.1 already matches the project build.")
        return
    tar = shutil.which("tar.exe")
    if not tar:
        raise SystemExit("Windows tar.exe is required to extract the FFmpeg package.")
    with TemporaryDirectory(prefix="billiards-ffmpeg-") as folder:
        temp = Path(folder)
        archive = temp / f"{VERSION}.7z"
        print("Getting FFmpeg 9.1 Essentials (35 MB)...", flush=True)
        for url in SOURCES:
            archive.unlink(missing_ok=True)
            if download(url, archive):
                break
        else:
            raise SystemExit("FFmpeg download did not match the locked SHA-256. Check the network and retry.")
        subprocess.run([tar, "-xf", str(archive), "-C", str(temp)], check=True)
        extracted = temp / VERSION
        if not matches_install(extracted):
            raise SystemExit("Extracted FFmpeg executables did not match the project SHA-256.")
        shutil.copytree(extracted, DESTINATION, dirs_exist_ok=True)
    print("Installed and verified FFmpeg 9.1.")


if __name__ == "__main__":
    main()
