import json
import re
from pathlib import Path

CLOUDFLARE_DIR = Path(__file__).resolve().parents[1]
STATIC_DIR = CLOUDFLARE_DIR / "static"


def test_cloudflare_static_copy_exists():
    for name in ("index.html", "style.css", "app.js"):
        path = STATIC_DIR / name
        assert path.is_file(), f"missing {path}"
        assert path.stat().st_size > 0


def test_cloudflare_frontend_uses_4mib_limit():
    index_html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    app_js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")

    assert "Tối đa 4 MB · chỉ nhận .pdf" in index_html
    assert "10 MB" not in index_html

    match = re.search(
        r"const MAX_FILE_SIZE = (\d+) \* 1024 \* 1024;",
        app_js,
    )
    assert match is not None
    max_file_size = int(match.group(1)) * 1024 * 1024

    assert max_file_size == 4 * 1024 * 1024
    assert "File vượt quá giới hạn 4 MB." in app_js
    assert "10 MB" not in app_js

    # The existing browser check rejects >4 MiB and accepts a normal 1 MiB PDF.
    assert 4 * 1024 * 1024 + 1 > max_file_size
    assert 1 * 1024 * 1024 <= max_file_size


def test_cloudflare_index_uses_static_asset_paths():
    index_html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    assert 'href="/static/style.css"' in index_html
    assert 'src="/static/app.js"' in index_html
    assert "Chat" in index_html


def test_wrangler_uses_cloudflare_static_and_disables_preview_urls():
    config = json.loads(
        (CLOUDFLARE_DIR / "wrangler.jsonc").read_text(encoding="utf-8")
    )

    assets = config["assets"]
    assert assets["directory"] == "./static"
    assert assets["binding"] == "ASSETS"
    assert assets["run_worker_first"] is True
    assert config["preview_urls"] is False
