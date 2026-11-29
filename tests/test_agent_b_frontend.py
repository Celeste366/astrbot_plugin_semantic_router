"""Agent B: WebUI frontend contract + bridge-sdk boot/theme robustness.

Runs the real app.js inside a Node VM with a stub DOM so that host-bridge
signature variants are exercised without a browser or any external CDN.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CONSOLE = ROOT / "views" / "console"
PLUGIN_PREFIX = "astrbot_plugin_semantic_router/"

HARNESS = r'''
const fs = require('fs');
const vm = require('vm');
const appSrc = fs.readFileSync(process.argv[2], 'utf8');

function makeEl() {
  return {
    value: '', checked: false, textContent: '', innerHTML: '', files: [],
    dataset: {}, style: {},
    classList: { add() {}, remove() {}, toggle() {}, contains() { return false; } },
    addEventListener() {}, removeEventListener() {},
    setAttribute() {}, getAttribute() { return null; },
    querySelectorAll() { return []; }, appendChild() {}, focus() {}, click() {}
  };
}

const variants = {
  promise: { initial: null, make: () => () => Promise.resolve({ theme: 'dark' }) },
  object:  { initial: 'dark', make: () => () => ({ theme: 'light' }) },
  undefined: { initial: 'dark', make: () => () => undefined },
  callback: { initial: null, make: () => (cb) => { cb({ theme: 'dark' }); return undefined; } },
  throws:  { initial: null, make: () => () => { throw new Error('bridge variant'); } },
  no_theme: { initial: 'dark', make: () => () => Promise.resolve({}) },
  ctx_throws: { initial: 'dark', make: () => () => Promise.resolve({ theme: 'dark' }),
                onContext: () => { throw new Error('onContext variant'); } }
};

const output = {};
const doms = {};
for (const name of Object.keys(variants)) {
  const variant = variants[name];
  const dom = {
    _theme: variant.initial,
    // theme is read again after microtasks flush (Promise-based ready())
    getAttribute(n) { return n === 'data-theme' ? this._theme : null; },
    setAttribute(n, v) { if (n === 'data-theme') this._theme = v; }
  };
  const els = {};
  const document = {
    documentElement: dom,
    getElementById(id) { if (!els[id]) els[id] = makeEl(); return els[id]; },
    querySelectorAll() { return []; },
    addEventListener() {}
  };
  const calls = [];
  const view = {
    ready: variant.make(),
    onContext: variant.onContext || undefined,
    apiGet(ep) {
      calls.push(ep);
      const data = ep === 'overview' ? { router_mode: 'on_demand' } : {};
      return Promise.resolve({ status: 'ok', data });
    },
    apiPost(ep) { calls.push(ep); return Promise.resolve({ status: 'ok', data: {} }); }
  };
  const window = {
    AstrBotPluginView: view,
    matchMedia: () => ({ matches: false }),
    addEventListener() {},
    prompt: () => null
  };
  const sandbox = {
    window, document, console: { log() {}, warn() {}, error() {} },
    setTimeout, clearTimeout, Promise, JSON, Date, Math, RegExp, Symbol,
    FileReader: function () {},
    Array, Object, String, Number, Boolean, Error
  };
  doms[name] = { dom, els };
  vm.createContext(sandbox);
  let crashed = false;
  try { vm.runInContext(appSrc, sandbox, { filename: 'app.js' }); }
  catch (e) { crashed = true; }
  output[name] = {
    crashed,
    theme: dom._theme,
    firstCall: calls.length ? calls[0] : null,
    calls
  };
}

setTimeout(() => {
  // Read the DOM after Promise microtasks have resolved.
  for (const name of Object.keys(output)) {
    output[name].theme = doms[name].dom._theme;
    output[name].modeDot = doms[name].els['sr-dot-mode']?.className;
  }
  process.stdout.write(JSON.stringify(output));
}, 20);
'''


def _node() -> str:
    executable = shutil.which("node")
    if not executable:
        pytest.skip("node not available; frontend VM harness skipped")
    return executable


def test_static_frontend_contract() -> None:
    html = (CONSOLE / "index.html").read_text(encoding="utf-8")
    js = (CONSOLE / "app.js").read_text(encoding="utf-8")
    css = (CONSOLE / "style.css").read_text(encoding="utf-8")

    assert '<script src="/api/plugin/page/bridge-sdk.js"></script>' in html
    assert "data-theme" in html
    assert '<option value="on_demand">on_demand（常驻按需·保缓存）</option>' in html
    for page in ("overview", "resources", "prompts", "playground", "traces"):
        assert f'id="page-{page}"' in html

    # No external CDN / absolute URLs anywhere in the console.
    assert "https://" not in html + js + css
    assert "http://" not in html + js + css
    assert "[data-theme=\"dark\"]" in css

    # Endpoint arguments must never carry the plugin-name prefix.
    assert PLUGIN_PREFIX not in js
    assert 'apiGet("overview")' in js
    assert 'apiPost("resources/override"' in js
    assert 'apiPost("playground"' in js
    assert 'apiPost("calibrate"' in js


def test_js_syntax() -> None:
    node = _node()
    result = subprocess.run(
        [node, "--check", str(CONSOLE / "app.js")],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr


def test_boot_theme_and_endpoint_contract(tmp_path: Path) -> None:
    node = _node()
    harness = tmp_path / "harness.js"
    harness.write_text(HARNESS, encoding="utf-8")
    result = subprocess.run(
        [node, str(harness), str(CONSOLE / "app.js")],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)

    expected_theme = {
        "promise": "dark",
        "object": "light",
        "undefined": "dark",   # host-injected dark must NOT be overwritten
        "callback": "dark",
        "throws": "light",
        "no_theme": "dark",    # empty context keeps host theme
        "ctx_throws": "dark",
    }
    for name, theme in expected_theme.items():
        assert data[name]["crashed"] is False, name
        assert data[name]["theme"] == theme, (name, data[name])
        assert data[name]["modeDot"] == "status-dot", name
        # boot() must always continue to load the overview, even if ready() breaks.
        assert data[name]["firstCall"] == "overview", (name, data[name])
        for endpoint in data[name]["calls"]:
            assert PLUGIN_PREFIX not in endpoint, (name, endpoint)
