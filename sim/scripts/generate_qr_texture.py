"""Generate the 2m x 2m Kamikaze QR code PNG texture from arena_config.json."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import qrcode
from PIL import Image


def generate_qr(config_path: Path, out_path: Path) -> Path:
    with config_path.open("r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    secret = cfg["qr_target"]["secret_text"]

    qr = qrcode.QRCode(
        version=None,
        error_correction=qrcode.constants.ERROR_CORRECT_M,
        box_size=24,
        border=2,
    )
    qr.add_data(secret)
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white").convert("RGB")
    img = img.resize((1024, 1024), Image.Resampling.NEAREST)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    print(f"Generated QR texture ({secret}) -> {out_path}")
    return out_path


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    cfg_path = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "mock_server" / "arena_config.json"
    tex_path = (
        Path(sys.argv[2])
        if len(sys.argv) > 2
        else root / "sim" / "models" / "qr_kamikaze_target" / "materials" / "textures" / "qr_code.png"
    )
    generate_qr(cfg_path, tex_path)
