"""Runs when Forge installs or starts the extension.

Downloads texconv.exe (Microsoft DirectXTex, MIT license) into this folder if it
isn't there yet. The download is pinned to one release and checked against its
SHA-256, so nothing unexpected is ever saved. To skip this, put your own
texconv.exe here, or set DDS_UPSCALER_NO_DOWNLOAD=1.
"""
import hashlib
import os
import urllib.request

RELEASE = "may2026"
URL = f"https://github.com/microsoft/DirectXTex/releases/download/{RELEASE}/texconv.exe"
SHA256 = "dcfdec10244e02cf5037fba089c55fb7e1326b1c8181742d77d15fa5cb5eef06"

ROOT = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(ROOT, "texconv.exe")


def main():
    if os.path.isfile(DEST) or os.name != "nt" or os.environ.get("DDS_UPSCALER_NO_DOWNLOAD"):
        return
    print(f"[DDS Upscaler] Downloading texconv.exe ({RELEASE}) from Microsoft's DirectXTex releases...")
    try:
        with urllib.request.urlopen(URL, timeout=60) as response:
            data = response.read()
        digest = hashlib.sha256(data).hexdigest()
        if digest != SHA256:
            raise RuntimeError(f"checksum mismatch ({digest})")
        part = DEST + ".part"
        with open(part, "wb") as f:
            f.write(data)
        os.replace(part, DEST)
        print("[DDS Upscaler] texconv.exe installed.")
    except Exception as e:
        # stdout, not stderr: Forge only shows an installer's stdout when it succeeds
        print(f"[DDS Upscaler] Couldn't download texconv.exe: {e}\n"
              f"[DDS Upscaler] Download it from https://github.com/microsoft/DirectXTex/releases "
              f"and put it in {ROOT}")


main()
