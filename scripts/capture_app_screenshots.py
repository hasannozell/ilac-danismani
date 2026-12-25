"""Uygulamanın 5 canlı ekran görüntüsünü (1440x900) doğrudan Chrome DevTools Protocol (CDP) ile yakalar.

Harici chromedriver veya internet bağlantısı gerektirmez; tek oturumda geçici Streamlit sunucusu
ve headless Chrome başlatır, 5 temel ekranı gezip PNG olarak rapor/gorseller/ekran_*.png yoluna kaydeder.
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import websocket

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = BASE_DIR / "rapor" / "gorseller"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CHROME_PATH = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
if not Path(CHROME_PATH).exists():
    CHROME_PATH = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

ST_PORT = 8599
CDP_PORT = 9229
ST_URL = f"http://127.0.0.1:{ST_PORT}"


class CDPClient:
    def __init__(self, ws_url: str):
        self.ws = websocket.create_connection(ws_url, timeout=30)
        self.msg_id = 0

    def send(self, method: str, params: dict | None = None) -> dict:
        self.msg_id += 1
        cid = self.msg_id
        self.ws.send(json.dumps({"id": cid, "method": method, "params": params or {}}))
        while True:
            raw = self.ws.recv()
            data = json.loads(raw)
            if data.get("id") == cid:
                if "error" in data:
                    raise RuntimeError(f"CDP error ({method}): {data['error']}")
                return data.get("result", {})

    def eval_js(self, expr: str):
        res = self.send("Runtime.evaluate", {"expression": expr, "returnByValue": True, "awaitPromise": True})
        return res.get("result", {}).get("value")

    def screenshot(self, path: Path) -> None:
        res = self.send("Page.captureScreenshot", {"format": "png", "fromSurface": True})
        path.write_bytes(base64.b64decode(res["data"]))

    def close(self) -> None:
        self.ws.close()


def wait_http(url: str, timeout: int = 35) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.4)
    raise RuntimeError(f"Sunucu açılmadı: {url}")


def wait_for_text(cdp: CDPClient, substr: str, timeout: int = 55) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        ok = cdp.eval_js(f"document.body && document.body.innerText.includes({json.dumps(substr)})")
        if ok:
            time.sleep(1.0)
            return
        time.sleep(0.5)
    body = cdp.eval_js("document.body ? document.body.innerText.slice(0, 600) : 'NO_BODY'")
    raise RuntimeError(f"Beklenen metin bulunamadı: {substr} | Sayfa metni: {body!r}")


def wait_idle(cdp: CDPClient, extra: float = 1.2) -> None:
    time.sleep(0.6)
    for _ in range(45):
        busy = cdp.eval_js("Boolean(document.querySelector('[data-testid=\"stStatusWidget\"]'))")
        if not busy:
            break
        time.sleep(0.3)
    time.sleep(extra)


def click_button(cdp: CDPClient, substr: str) -> None:
    js = f"""
    (() => {{
        const btns = Array.from(document.querySelectorAll('button'));
        const b = btns.find(x => x.innerText && x.innerText.includes({json.dumps(substr)}));
        if (!b) return false;
        b.scrollIntoView({{block: 'center'}});
        b.click();
        return true;
    }})()
    """
    for _ in range(25):
        if cdp.eval_js(js):
            wait_idle(cdp, 1.3)
            return
        time.sleep(0.35)
    raise RuntimeError(f"Buton bulunamadı: {substr}")


def type_and_select_dropdown(cdp: CDPClient, selector: str, query_text: str, option_substr: str | None = None) -> None:
    focus_js = f"""
    (() => {{
        const el = document.querySelector({json.dumps(selector)});
        if (!el) return false;
        el.scrollIntoView({{block: 'center'}});
        el.focus();
        el.click();
        return true;
    }})()
    """
    if not cdp.eval_js(focus_js):
        raise RuntimeError(f"Input bulunamadı: {selector}")
    time.sleep(0.35)
    for ch in query_text:
        cdp.send("Input.dispatchKeyEvent", {"type": "char", "text": ch})
        time.sleep(0.025)
    time.sleep(0.9)
    needle = json.dumps(option_substr or query_text)
    click_opt = f"""
    (() => {{
        const opts = Array.from(document.querySelectorAll('li[role="option"]'));
        const opt = opts.find(x => x.innerText && x.innerText.includes({needle})) || opts[0];
        if (!opt) return false;
        opt.click();
        return true;
    }})()
    """
    for _ in range(15):
        if cdp.eval_js(click_opt):
            time.sleep(0.6)
            return
        time.sleep(0.25)
    raise RuntimeError(f"Dropdown seçeneği bulunamadı: {query_text}")


def main() -> None:
    tmp_home = BASE_DIR / ".tmp_streamlit_home"
    tmp_chrome = BASE_DIR / ".tmp_chrome_profile"
    (tmp_home / ".streamlit").mkdir(parents=True, exist_ok=True)
    (tmp_home / ".streamlit" / "credentials.toml").write_text('[general]\nemail = ""\n', encoding="utf-8")
    tmp_chrome.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["FORCE_LIGHT_MODE"] = "1"
    env["STREAMLIT_SERVER_HEADLESS"] = "true"
    env["STREAMLIT_SERVER_FILE_WATCHER_TYPE"] = "none"
    env["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
    env["USERPROFILE"] = str(tmp_home)
    env["HOME"] = str(tmp_home)

    prefs_path = BASE_DIR / "data" / "ui_prefs.json"
    hist_path = BASE_DIR / "data" / "chat_history.json"
    old_prefs = prefs_path.read_text(encoding="utf-8") if prefs_path.exists() else None
    old_hist = hist_path.read_text(encoding="utf-8") if hist_path.exists() else None
    prefs_path.write_text('{"tema": "koyu"}', encoding="utf-8")

    st_proc = subprocess.Popen(
        [
            sys.executable, "-m", "streamlit", "run", str(BASE_DIR / "app" / "app.py"),
            "--server.port", str(ST_PORT),
            "--server.address", "127.0.0.1",
            "--server.headless", "true",
            "--server.fileWatcherType", "none",
        ],
        cwd=str(BASE_DIR),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    chrome_proc = None
    cdp = None
    try:
        wait_http(f"{ST_URL}/_stcore/health", timeout=35)
        chrome_proc = subprocess.Popen(
            [
                CHROME_PATH,
                "--headless=new",
                f"--remote-debugging-port={CDP_PORT}",
                f"--user-data-dir={tmp_chrome}",
                "--window-size=1440,900",
                "--disable-gpu",
                "--no-sandbox",
                "--hide-scrollbars",
                "about:blank",
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        wait_http(f"http://127.0.0.1:{CDP_PORT}/json", timeout=20)
        with urllib.request.urlopen(f"http://127.0.0.1:{CDP_PORT}/json", timeout=5) as r:
            targets = json.loads(r.read().decode("utf-8"))
        ws_url = next(t["webSocketDebuggerUrl"] for t in targets if t.get("type") == "page")

        cdp = CDPClient(ws_url)
        cdp.send("Emulation.setDeviceMetricsOverride", {"width": 1440, "height": 900, "deviceScaleFactor": 1.5, "mobile": False})
        cdp.send("Page.enable")
        cdp.send("Page.navigate", {"url": ST_URL})
        wait_for_text(cdp, "Nereden başlayalım?", timeout=20)
        wait_idle(cdp, 1.5)

        # 1-4 zaten mevcutsa yalnızca eksik olanları yakala
        if not (OUT_DIR / "ekran_01_ana_ekran_koyu.png").exists():
            cdp.screenshot(OUT_DIR / "ekran_01_ana_ekran_koyu.png")
            print("OK: ekran_01_ana_ekran_koyu.png", flush=True)

        if not (OUT_DIR / "ekran_02_sohbet_etkilesim.png").exists():
            click_button(cdp, "Apranax + Coraspin")
            wait_for_text(cdp, "İlaç Etkileşimi Kontrolü", timeout=20)
            wait_idle(cdp, 1.2)
            cdp.screenshot(OUT_DIR / "ekran_02_sohbet_etkilesim.png")
            print("OK: ekran_02_sohbet_etkilesim.png", flush=True)

        if not (OUT_DIR / "ekran_03_ilac_karsilastirma.png").exists():
            click_button(cdp, "İlaç Karşılaştır")
            wait_for_text(cdp, "Yan Yana İlaç Karşılaştırma", timeout=15)
            click_button(cdp, "Apranax vs Arveles")
            wait_for_text(cdp, "Birlikte Kullanım", timeout=15)
            wait_idle(cdp, 1.2)
            cdp.screenshot(OUT_DIR / "ekran_03_ilac_karsilastirma.png")
            print("OK: ekran_03_ilac_karsilastirma.png", flush=True)

        if not (OUT_DIR / "ekran_04_coklu_etkilesim_matrisi.png").exists():
            click_button(cdp, "Etkileşim Kontrolü")
            wait_for_text(cdp, "Çoklu İlaç Etkileşim Kontrolü", timeout=15)
            for ilac in ("Apranax", "Coraspin", "Beloc Zok"):
                type_and_select_dropdown(cdp, '[data-testid="stMultiSelect"] input', ilac)
                wait_idle(cdp, 0.7)
            # Açılır menüyü kapatmak için başlığa tıkla
            cdp.eval_js("(() => { const h = document.querySelector('h3'); if (h) h.click(); document.activeElement && document.activeElement.blur(); })()")
            wait_for_text(cdp, "Yüksek Riskli Çift", timeout=15)
            wait_idle(cdp, 1.2)
            cdp.screenshot(OUT_DIR / "ekran_04_coklu_etkilesim_matrisi.png")
            print("OK: ekran_04_coklu_etkilesim_matrisi.png", flush=True)

        # 5) İlaç Rehberi & Muadil Listesi (Parlak Modda gösterim!)
        click_button(cdp, "Parlak Moda Geç")
        wait_idle(cdp, 1.0)
        click_button(cdp, "İlaç Rehberi")
        wait_for_text(cdp, "İlaç Rehberi ve Muadil Listesi", timeout=15)
        type_and_select_dropdown(cdp, '[data-testid="stMain"] [data-testid="stSelectbox"] input', "Parol", "Parol —")
        wait_for_text(cdp, "Aynı Etken Maddeye Sahip TİTCK Muadilleri", timeout=15)
        wait_idle(cdp, 1.2)
        cdp.screenshot(OUT_DIR / "ekran_05_ilac_rehberi_parlak.png")
        print("OK: ekran_05_ilac_rehberi_parlak.png", flush=True)

    finally:
        if cdp is not None:
            try:
                cdp.close()
            except Exception:
                pass
        for p in (chrome_proc, st_proc):
            if p is not None:
                p.terminate()
                try:
                    p.wait(timeout=5)
                except Exception:
                    p.kill()
        if old_prefs is not None:
            prefs_path.write_text(old_prefs, encoding="utf-8")
        if old_hist is not None:
            hist_path.write_text(old_hist, encoding="utf-8")
        for d in (tmp_home, tmp_chrome):
            shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    main()
