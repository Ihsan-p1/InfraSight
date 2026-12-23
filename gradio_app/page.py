"""The whole workspace page, and the one place the browser's changes are applied.

The page is one gr.HTML (the Gradio spike, approved 2026-12-17): header with the two tabs,
the photo and the result panel, the details drawer, the report menu and the price popover.
view.js sends the user's changes back as actions; `apply_action` takes them as untrusted
input and ignores anything it does not recognise.
"""
import datetime
import json
import re
from pathlib import Path

import yaml

from gradio_app.fmt import keep_units, nf
from gradio_app.view import View, e
from src.core.volumetric import FILLED_SHARE

HERE = Path(__file__).resolve().parent
CONFIG = HERE.parent / "config" / "config.yaml"
SOURCE = "https://github.com/Ihsan-p1/InfraSight"
SURFACES = ("asphalt", "concrete", "paving")
MAX_RATE = 10_000_000
START = {"id": None, "surface": "asphalt", "rate": None, "used": [], "depths": {}}
MAX_DEPTH_CM = 50
# One plain sentence per failure key from measure.error_key; never the exception's text.
MESSAGES = {"unsupported_file": "File ini tidak bisa dibaca. Kirim foto JPG atau PNG.",
            "gpu_quota": "Kuota GPU gratis hari ini habis. Coba lagi nanti, atau buka contoh.",
            "server_failed": "Server sedang penuh atau terganggu, bukan karena fotonya. Coba lagi sebentar lagi, atau buka contoh.",
            "model_missing": "Model pengukur belum terpasang, bukan karena fotonya. Lima contoh tetap bisa dibuka.",
            "analysis_failed": "Pengukuran gagal. Coba lagi; kalau tetap gagal, pakai foto lain."}
# The price note names the rate's source item by item; page_data checks each part against
# config.yaml's rate_source so the page cannot drift from the rate the pipeline uses.
RATE_INFO = dict(region="Kabupaten Gresik", year=2025, reg="Perbup Gresik 38/2024",
                 item="8.1.02.03.04.0003", name="penambalan lubang AC-BC L dan overlay AC-WC")
RATE_PARTS = ("Gresik", "2025", RATE_INFO["reg"], RATE_INFO["item"], RATE_INFO["name"],
              "includes the overlay", "excludes PPN", "not for HPS")


def page_data(config_path: Path = CONFIG) -> dict:
    """The rate, its source and the measured figures the page quotes."""
    repair = yaml.safe_load(config_path.read_text(encoding="utf-8"))["repair"]
    missing = [part for part in RATE_PARTS if part not in repair["rate_source"]]
    if missing or repair.get("patch_margin_cm", 0) != 0:
        raise ValueError(f"config rate_source no longer matches the price note: {missing}, "
                         f"patch_margin_cm {repair.get('patch_margin_cm')}")
    return dict(rate=repair["rate_per_m2_idr"], rateInfo=RATE_INFO,
                rateSource="SHSPK Kabupaten Gresik 2025 (Perbup Gresik 38/2024), tanpa PPN",
                measured=datetime.date.today().isoformat(),
                metrics=json.loads((HERE / "metrics.json").read_text(encoding="utf-8")))


def apply_action(state: dict, action, samples: dict) -> dict:
    """The state after one browser action; the same state for anything malformed."""
    if not isinstance(action, dict):
        return state
    kind, sample = action.get("type"), samples.get(state.get("id"))
    if kind == "sample" and isinstance(action.get("id"), str) and action["id"] in samples:
        chosen = samples[action["id"]]
        return dict(START, rate=state.get("rate"), id=action["id"], used=[h["n"] for h in chosen["holes"]])
    if kind == "reset":
        return dict(START, rate=state.get("rate"))
    if kind == "surface" and action.get("value") in SURFACES:
        return dict(state, surface=action["value"])
    if kind == "toggle" and sample and isinstance(action.get("on"), bool):
        n = whole(action.get("n"))
        if n in {h["n"] for h in sample["holes"]}:
            return dict(state, used=[u for u in state["used"] if u != n] + ([n] if action["on"] else []))
    if kind == "depth" and sample and sample["rated"]:
        n, depth = whole(action.get("n")), centimetres(action.get("value"))
        if n in {h["n"] for h in sample["holes"]} and depth is not None:
            others = {k: v for k, v in state["depths"].items() if k != n}
            return dict(state, depths=others if depth == 0 else {**others, n: depth})
    if kind == "rate":
        rate = whole(action.get("value"))
        if rate is not None and 1 <= rate <= MAX_RATE:
            return dict(state, rate=rate)
    return state


def whole(value):
    """An int from a browser value, or None; booleans and fractions are not numbers here."""
    if isinstance(value, bool):
        return None
    try:
        number = int(str(value).strip())
    except (TypeError, ValueError):
        return None
    return number


def centimetres(value):
    """A ruler reading in cm, to the millimetre, from a browser value; 0 for an emptied field,
    None for anything else."""
    text = str(value).strip()
    if text == "":
        return 0
    if not re.fullmatch(r"[0-9]{1,2}([.,][0-9])?", text):
        return None
    number = float(text.replace(",", "."))
    return number if 0 < number <= MAX_DEPTH_CM else None


def page(state: dict, samples: dict, data: dict, url) -> str:
    """The workspace HTML. `url(rel)` gives a served address for a file under the samples or
    upload folders; photos never travel inside the HTML."""
    s = samples.get(state.get("id"))
    rate = state.get("rate") or data["rate"]
    v = View(data, s, state["surface"], rate, state["used"], state["depths"]) if s else None
    error = MESSAGES.get(state.get("error"), "")
    stage = v.photo(url) if v else f"""<div class="drop"><input id="photo" class="sr" type="file" accept="image/jpeg,image/png">
      <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" aria-hidden="true"><path d="M12 16V4m0 0-4 4m4-4 4 4M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3"/></svg>
      <p class="drop-title" role="status">Seret foto ke sini</p><label class="btn primary" for="photo">Pilih foto</label>
      <p class="muted">JPG atau PNG, sampai 10 MB</p>
      <p class="muted">Foto asli dihapus setelah dibaca. Salinan tanpa data lokasi dihapus pada unggahan baru setelah 24\u00a0jam atau saat server mulai ulang.</p>
      <p class="drop-err" role="alert">{error}</p></div>"""
    listed = [x for x in samples.values() if x.get("thumb")]
    items = "".join(f'<li><button type="button" data-act="sample" data-id="{e(str(x["id"]))}"><img src="{url(x["thumb"])}" alt="">'
                    f'<span>{keep_units(e(x["name"]))}</span></button></li>' for x in listed)
    panel = v.result() if v else f"""<div id="start"><h1 tabindex="-1">Ukur lubang jalan dari satu foto</h1>
      <p class="lead">Taruh kertas A4 di samping lubang, foto dari sekitar 1 m, lalu ukur dalamnya dengan penggaris.</p>
      {f'<h2 class="h-small">Atau coba contoh</h2><ul class="samples">{items}</ul>' if items else ""}
      <p class="muted small"><a href="{SOURCE}">Kode sumber</a>, lisensi AGPL-3.0</p></div>"""
    again = '<button type="button" class="btn" data-act="reset">Foto lain</button>' if v else ""
    measured = v and s["state"] == "measured"
    # data-seq is the number of the action this page answers. view.js waits for it, and it makes
    # every answer differ: Gradio skips a page identical to the last one.
    return f"""<div class="ws-root" data-sample="{e(str(state.get("id") or ""))}" data-seq="{max(0, state.get("seq") or 0)}" data-server-err="{e(MESSAGES["server_failed"])}">
      <p class="sr" role="status">{v.spoken() if v else ""}</p>
      <header class="top"><span class="mark">InfraSight</span><nav class="tabs" aria-label="Halaman">
        <a href="#ukur" data-ui="tab-ukur" aria-current="page">Ukur</a><a href="#cara" data-ui="tab-cara">Cara mengukur</a></nav>{again}</header>
      <p class="print-only" id="print-head"></p>
      <main class="work"><section class="stage" aria-label="Foto">{stage}</section><aside class="panel" aria-label="Hasil">{panel}</aside></main>
      <article class="method" hidden>{method_page(data)}</article>
      <div class="scrim" data-ui="close" hidden></div>
      <aside class="drawer" data-drawer="detail" role="dialog" aria-modal="true" aria-labelledby="drawer-h" hidden><header class="drawer-top"><h2 id="drawer-h">Rincian</h2>
        <button type="button" class="btn ghost icon" data-ui="close" aria-label="Tutup rincian">×</button></header>
        <div class="drawer-body">{v.drawer() if measured else ""}</div></aside>
      <div class="menu" data-pop="menu" role="dialog" aria-label="Unduh laporan" hidden><label for="loc">Lokasi atau nama ruas</label>
        <input id="loc" data-k="loc" type="text" autocomplete="off" placeholder="misalnya Jl. Veteran, depan No. 12">
        <div class="menu-row"><button type="button" class="btn" data-ui="pdf">PDF</button><button type="button" class="btn" data-ui="csv">CSV</button></div>
        <p class="muted small">Lokasi ikut masuk ke laporan. Untuk PDF, pilih "Simpan sebagai PDF" di jendela cetak.</p></div>
      <aside class="drawer" data-drawer="price" role="dialog" aria-modal="true" aria-labelledby="price-h" hidden><header class="drawer-top"><h2 id="price-h">Dari mana harga ini?</h2>
        <button type="button" class="btn ghost icon" data-ui="close" aria-label="Tutup">×</button></header>
        <div class="drawer-body">{v.price_body() if v and s["rated"] else ""}</div></aside>
      <textarea class="csv-data" hidden>{e(v.csv()) if measured else ""}</textarea></div>"""


def method_page(data: dict) -> str:
    m = data["metrics"]
    a, d = m["area"], m["depth"]
    return f"""<section><h1 tabindex="-1">Cara mengukur</h1><p class="lead">Satu foto, satu kertas A4, satu penggaris. Hasilnya taksiran untuk memilah lubang yang dicek dulu, bukan dasar RAB.</p>
      <h2>Di lokasi</h2><ol><li>Taruh kertas A4 rata di samping lubang, jangan di dalamnya.</li>
      <li>Foto dari sekitar 1 m, kamera agak miring ke bawah; lubang dan keempat sudut kertas masuk foto.</li>
      <li>Ukur titik terdalam: bentangkan bilah lurus di atas lubang, lalu ukur dari bilah ke dasarnya dengan penggaris. Pastikan aman dari lalu lintas.</li>
      <li>Kirim foto aslinya dari kamera, bukan kiriman ulang WhatsApp, agar data lensanya ikut.</li></ol>
      <h2>Menghitung</h2><ol><li>Model menandai tepi tiap lubang. Luasnya dihitung di bidang jalan, yang dibaca dari sudut kertas A4. Dari lebih 1,5 m paling banyak luas kasar, tanpa kelas dan biaya.</li>
      <li>Biaya: luas persegi panjang tambalan × tarif per m² ({e(data["rateSource"])}). Hanya jalan aspal.</li>
      <li>Kelas: Bina Marga Pd 01-2016-B Tabel 3, dari dalam yang Anda ukur dan garis tengah. Perbaikan: P6 perataan di bawah 2 cm, P5 penambalan mulai 2 cm.</li>
      <li>Volume = luas × titik terdalam × {nf(FILLED_SHARE, 2)}, bagian yang umumnya terisi.</li></ol>
      <h2>Kenapa dalamnya tidak dibaca dari foto</h2><p>Sudah dicoba dan gagal. Model kedalaman membaca kemiringan kamera sebagai lubang: jalan rata, difoto semiring foto uji kami, terbaca sedalam {nf(d["flat"], 1)} cm. Setelah kemiringannya dibuang, melesetnya masih {nf(d["level"], 1)} cm, kalah dari tebakan menurut lebar lubang saja ({nf(d["width"], 1)} cm, {d["n"]} lubang).</p></section>
      <section><h2>Seberapa tepat</h2><table class="facts"><thead><tr><th scope="col">Yang diuji</th><th scope="col">Jumlah</th><th scope="col">Meleset</th></tr></thead><tbody>
      <tr><th scope="row">Luas di foto berkertas A4</th><td>{a["n"]} lubang ({a["photos"]} foto)</td><td>median {nf(a["med"], 1)} %<span class="sub">9 dari 10 di bawah {a["p90"]} %; sampai 1,5 m {nf(a["near"], 1)} % ({a["nearN"]} lubang di {a["nearPhotos"]} foto)</span></td></tr>
      <tr><th scope="row">Garis tepi di lokasi baru</th><td>{m["outline"]["n"]} lubang</td><td>median {nf(m["outline"]["med"], 1)} %<span class="sub">9 dari 10 di bawah {m["outline"]["p90"]} %</span></td></tr>
      <tr><th scope="row">Skala dari kertas A4</th><td>{m["ref"]["a4n"]} foto</td><td>median {nf(m["ref"]["a4"], 1)} % luas</td></tr>
      <tr><th scope="row">Volume dari dalam yang benar</th><td>{m["volume"]["n"]} lubang</td><td>median {m["volume"]["med"]} %<span class="sub">9 dari 10 di bawah {m["volume"]["p90"]} %</span></td></tr></tbody></table>
      <p class="muted">Luas dibandingkan dengan garis yang ditandai tangan, bukan meteran. Garis tangan itu memakai anggapan lensa dan kemiringan yang sama dengan aplikasi, jadi salah di sana tidak terlihat di angka ini. Garis tepi diuji di lokasi baru, tapi kameranya sama dengan sebagian besar foto latih. Lubang ditemukan: {m["found"]["hit"]} dari {m["found"]["total"]} di set uji ({m["found"]["photos"]} foto), plus {m["found"]["false"]} tanda keliru; di foto berkertas A4 hanya {m["found"]["a4hit"]} dari {m["found"]["a4"]}. Di foto HP orang lain, dengan kamera dan lokasi yang belum pernah dilatihkan, hanya {m["found"]["other"]["hit"]} dari {m["found"]["other"]["total"]}. Jadi periksa juga fotonya: lubang yang tidak ditandai tidak ikut dihitung.</p>
      <h2>Belum diperiksa</h2><ul><li>Luas terhadap meteran di lapangan.</li>
      <li>Tampilan 3D: lekuk dasar lubang. Terhadap sensor, taksirannya belum lebih baik dari bentuk mangkuk biasa.</li><li>Jalan beton dan paving: di luar cakupan Tabel 3 yang dipakai.</li></ul>
      <p class="muted">Kode sumber: <a href="{SOURCE}">github.com/Ihsan-p1/InfraSight</a>, lisensi AGPL-3.0.</p></section>"""
