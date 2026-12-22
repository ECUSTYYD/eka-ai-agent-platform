"""前端静态安全回归：统一转义、安全渲染入口、无外部 CDN、输入上限一致。"""

from pathlib import Path
import re

STATIC = Path(__file__).resolve().parent.parent / "app" / "static"


def test_frontend_uses_single_escaped_render_sink():
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    assert "class SafeHTML" in js
    assert "function escapeHTML" in js
    assert js.count("innerHTML") == 1, "只允许 paint() 一个 innerHTML 渲染入口"
    assert 'paint() only accepts safe HTML templates' in js
    for entity in ("&amp;", "&lt;", "&gt;", "&quot;", "&#39;"):
        assert entity in js
    assert not re.search(r"\beval\s*\(", js) and "new Function" not in js


def test_frontend_has_no_external_cdn_and_limits_match_backend():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    css = (STATIC / "styles.css").read_text(encoding="utf-8")
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    for content in (html, css, js):
        normalized = content.replace('xmlns="http://www.w3.org/2000/svg"', "")
        assert "http://" not in normalized and "https://" not in normalized
        assert "@import" not in normalized
    assert 'maxlength="1000"' in html
    assert "content.length > 1000" in js
