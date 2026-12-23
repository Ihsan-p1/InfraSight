"""The desktop workspace's photo, result panel, details and CSV, as HTML built in Python.

Python owns every number shown (costs, totals, class, the CSV rows); view.js only opens and
closes panels and sends the user's changes back. Markup and class names follow the approved
desktop mockup (abc_desktop.html), so its stylesheet (style.css) applies unchanged. A page
datum `s` comes from result_view.to_view, or from a stored sample that carries a `source`. Class,
repair method and volume come from the depth a person typed for a hole, never from the photo."""
import html
import json

from gradio_app.fmt import NB, area, idr as rp, nf, volume
from gradio_app.fmt import depth as cm
from gradio_app.result_view import discs
from src.core.repair_advisor import cold_mix_kg, method_code
from src.core.severity import MAX_TABLE_DIAMETER_MM, SeverityClassifier
from src.core.volumetric import FILLED_SHARE, volume_cm3

ORDER = {"Kecil": 0, "Rendah": 1, "Sedang": 2, "Tinggi": 3}
SURF = {"asphalt": "Aspal", "concrete": "Beton", "paving": "Paving"}
SEVERITY = {"LOW": "Rendah", "MEDIUM": "Sedang", "HIGH": "Tinggi", "UNRATED": "Kecil"}
# A hole not measured yet is drawn this deep in 3D, as a share of its width, and labelled so: the
# median over 1005 holes of PothRGBD. Never shown as a figure.
TYPICAL_DEPTH = 0.1
BELOW = "di bawah batas kelas"  # "Kecil" in the page data: Tabel 3 gives such a hole no class
AGAIN = "Foto ulang dari sekitar 1\u00a0m dengan kertas A4 di samping lubang, lalu pilih Foto lain."
e = html.escape


def cell(text):
    """A CSV text cell, quoted; a leading = + - @ is defused so a spreadsheet shows it as text."""
    text = str(text)
    return '"' + ("'" + text if text[:1] in "=+-@" else text).replace('"', '""') + '"'


class View:
    """One sample under the user's choices: surface, rate, which holes count, and their typed
    depths ({n: cm})."""

    def __init__(self, data, s, surface, rate, used, depths=None):
        self.D, self.s, self.surface, self.rate, self.used = data, s, surface, rate, set(used)
        self.M, self.depths = data["metrics"], depths or {}

    # ---- figures --------------------------------------------------------------
    @property
    def priced(self):
        return self.s["rated"] and self.surface == "asphalt"

    def counted(self, h):
        return h["n"] in self.used and not h["far"]

    def deep(self, h):
        """The deepest point in cm as typed, or None."""
        return self.depths.get(h["n"]) if self.s["rated"] and not h["far"] else None

    def sev(self, h):
        deep = self.deep(h)
        return None if deep is None else SEVERITY[SeverityClassifier().classify(deep, h["area"]).level]

    def equivalent(self, h):
        """How many holes this one counts as (Pd 01-2016-B 9.15.2 b); None without a class."""
        if not self.priced or self.sev(h) in (None, "Kecil"):
            return None
        return SeverityClassifier().classify(self.deep(h), h["area"]).equivalent_holes

    def cost(self, h):
        return h["m2"] * self.rate if self.priced and self.counted(h) else None

    def near(self):
        """The holes within the distance limit, which can get a class and a cost."""
        return [h for h in self.s["holes"] if not h["far"]]

    def shown(self):
        return [h for h in self.s["holes"] if self.counted(h)]

    def total(self):
        return sum(self.cost(h) or 0 for h in self.s["holes"])

    def worst(self):
        """The worst class once every counted hole has one; None before, when it could still change."""
        classes = [self.sev(h) for h in self.shown()]
        return max(classes, key=ORDER.get) if classes and None not in classes else None

    def own_rate(self):
        return self.rate != self.D["rate"]

    def method(self, h):
        return "P5 penambalan lubang" if method_code(self.deep(h)) == "P5" else "P6 perataan"

    # ---- photo ----------------------------------------------------------------
    def photo(self, url):
        """url(relative path) gives the served address; photos never travel inside the HTML."""
        s = self.s
        x, y, w, h = s["box"]
        out = []
        if s.get("ref"):
            out.append(f'<path class="ref-line" d="{s["ref"]["d"]}"/>')

        places = discs(s)

        def number(n):
            cx, cy, r = places[n]
            return f'<g class="disc"><circle cx="{cx}" cy="{cy}" r="{r}"/><text x="{cx}" y="{cy}" font-size="{r * 1.15}">{n}</text></g>'

        for f in s.get("found", []):
            out.append(f'<g class="found"><path class="hole-case" d="{f["d"]}"/><path class="found-line" d="{f["d"]}"/>'
                       f'{number(f["n"])}</g>')
        for hl in s["holes"]:
            cls = "hole" if self.counted(hl) else "hole out"
            out.append(f'<g class="{cls}" data-n="{hl["n"]}"><path class="hole-case" d="{hl["d"]}"/>'
                       f'<path class="hole-line" d="{hl["d"]}"/>{number(hl["n"])}</g>')
        legend = []
        if self.shown():
            legend.append('<span><i style="background-color:var(--hole)"></i>Tepi lubang</span>')
        if len(self.shown()) < len(s["holes"]):
            legend.append('<span><i class="dash" style="background-color:var(--hole)"></i>Tidak dihitung</span>')
        if s.get("found"):
            legend.append('<span><i class="dash" style="background-color:#c9c9c9"></i>Lubang, tidak diukur</span>')
        if s.get("ref"):
            legend.append('<span><i style="background-color:var(--ref)"></i>Kertas A4, skala</span>')
        marks = len(s["holes"]) + len(s.get("found", []))
        marked = f"Foto jalan, {marks or 'tidak ada'} lubang ditandai"
        drawn = s.get("drawn")
        dl = (f'<a class="btn" href="{url(drawn)}" '
              f'download="infrasight_{e(str(s["id"]))}.jpg">Unduh foto bergaris</a>') if drawn else ""
        lines = '<label class="check"><input type="checkbox" data-ui="lines" checked> Garis</label>' if out else ""
        scene, solid = self.solid(url)
        return f"""<figure class="photo" style="--ar:{w / h:.4f}">{scene}<svg id="pic" viewBox="{x} {y} {w} {h}" role="img" aria-label="{marked}">
          <image href="{url(s["img"])}" x="{x}" y="{y}" width="{w}" height="{h}" preserveAspectRatio="none"/>
          <g class="lines">{"".join(out)}</g></svg>
          <figcaption class="photo-bar"><span class="legend">{"".join(legend)}</span>
          <span class="photo-tools">{lines}{dl}</span></figcaption>{solid}</figure>"""

    def solid(self, url):
        """The Foto / 3D switch and the 3D view (solid.js draws it), or two empty strings when no
        hole of this photo can be drawn to scale."""
        holes = [h for h in self.shown() if h.get("solid")] if self.s["rated"] else []
        if not holes:
            return "", ""

        def pick(label, ui, options):
            return (f'<div class="seg pick" role="group" aria-label="{label}">' + "".join(
                f'<button type="button" data-ui="{ui}" data-v="{v}" aria-pressed="{"true" if i == 0 else "false"}">{t}</button>'
                for i, (v, t) in enumerate(options)) + "</div>")

        drawn = [self.drawn(h, url) for h in holes]
        span, deep = max(max(d["w"], d["d"]) for d in drawn), max(d["deep"] for d in drawn)
        deepest = cm(deep) if all(self.deep(h) for h in holes) else "terdalam"
        names = [(d["n"], f'Lubang {d["n"]}' if len(drawn) < 5 else d["n"]) for d in drawn]
        scene = pick("Tampilan", "scene", [("photo", "Foto"), ("solid", "3D")]).replace('class="seg pick"', 'class="seg pick scene"')
        return scene, f"""<div class="solid" data-span="{span}" data-deep="{deep}" data-holes="{e(json.dumps(drawn))}"><canvas tabindex="0" role="img"></canvas>
          <div class="solid-words"><p class="solid-name"></p><p><span class="solid-from"></span> <b>Lekuk dasarnya perkiraan.</b></p>
          <p>Penggaris: 5\u00a0cm tiap ruas. Seret untuk memutar, gulir untuk memperbesar.</p></div></div>
          <div class="solid-bar">{pick("Lubang", "solid-hole", names) if len(drawn) > 1 else ""}{pick("Warna", "look", [("photo", "Foto jalan"), ("deep", "Warna kedalaman")])}
          <span class="ramp" hidden>0<i></i>{deepest}</span><button type="button" class="btn" data-ui="solid-reset">Atur ulang</button></div>"""

    def drawn(self, h, url):
        """What solid.js needs for one hole: its files, its depth in cm and the words beside it."""
        deep = self.deep(h)
        label, source = ((f"terdalam {cm(deep)}", "dalamnya dari penggaris Anda.") if deep
                         else ("dalam belum diukur", "dalamnya contoh: sepersepuluh lebar lubang."))
        return dict(h["solid"], n=h["n"], texture=url(h["solid"]["texture"]), height=url(h["solid"]["height"]),
                    deep=deep or round(h["dia"] / 10 * TYPICAL_DEPTH, 1),
                    label=f'Lubang {h["n"]}, {label}', source=f"Tepi dan skala dari kertas A4, {source}")

    # ---- result panel ---------------------------------------------------------
    def headline(self):
        s, n = self.s, len(self.s["holes"])
        if s["state"] == "none":
            return "Tidak ada temuan", "Model tidak menemukan lubang di foto ini."
        if s["state"] != "measured":
            return "Tidak diukur", f"{len(s['found'])} lubang ditemukan, garis putus-putus di foto."
        if s["rated"] and not self.priced:
            return "Tanpa biaya", "Kelas dan biaya di sini hanya diberikan untuk jalan aspal."
        if not self.near():
            return "Tanpa biaya", f'Semua lubang lebih dari {nf(s["maxDist"], 1)}\u00a0m dari kamera. Foto ulang dari sekitar 1\u00a0m.'
        if not self.shown():
            return "Pilih lubang dulu", "Centang lubang di tabel untuk menghitungnya."
        if not s["rated"]:
            return "≈ " + area(sum(h["area"] for h in self.shown())), f"Luas kasar, {len(self.shown())} dari {n} lubang. Tanpa kelas dan biaya."
        return rp(self.total()), f"Perkiraan kasar biaya tambal {len(self.shown())} lubang di jalan aspal, bukan RAB"

    def spoken(self):
        """The headline for the page's status line: a screen reader hears each new total and class."""
        worst = self.worst() if self.priced else None
        return ". ".join([*self.headline(), *([f"Kelas {BELOW if worst == 'Kecil' else worst.lower()}"] if worst else [])])

    def price_note(self):
        R = self.D["rateInfo"]
        line = (f"Tarif Anda: {rp(self.rate)} per m²." if self.own_rate()
                else f"Tarif {R['region']} {R['year']}, tanpa PPN.")
        return (f'<p class="price-note"><span>{line}</span><button type="button" class="linkish" data-ui="price" '
                f'aria-haspopup="dialog">Dari mana harga ini?</button></p>')

    def surface_box(self):
        radios = "".join(f'<label><input type="radio" name="surf" value="{k}" data-k="surf-{k}" {"checked" if self.surface == k else ""}>'
                         f'<span>{v}</span></label>' for k, v in SURF.items())
        return f'<fieldset class="surface"><legend>Permukaan jalan</legend><div class="seg">{radios}</div></fieldset>'

    def table(self):
        s, rated = self.s, self.s["rated"]
        rows = []
        for h in s["holes"]:
            if h["far"]:
                rows.append(f'<tr data-n="{h["n"]}" class="far"><td></td><td><span class="n">{h["n"]}</span></td><td class="num">≈\u00a0{area(h["area"])}</td>'
                            f'<td colspan="3">terlalu jauh, {self.away(h["dist"])}</td></tr>')
                continue
            box = (f'<input type="checkbox" data-n="{h["n"]}" data-k="hole-{h["n"]}" {"checked" if self.counted(h) else ""} '
                   f'aria-label="Lubang {h["n"]} masuk total">')
            sev, deep = self.sev(h), self.deep(h)
            cls = ('<span class="sev none">di luar cakupan</span>' if not self.priced else "–" if sev is None
                   else '<span class="sev none">tanpa kelas</span>' if sev == "Kecil" else f'<span class="sev {sev}">{sev}</span>')
            value = "" if deep is None else nf(deep, 1)
            field = (f'<input class="deep" data-depth="{h["n"]}" data-k="depth-{h["n"]}" inputmode="decimal" autocomplete="off" maxlength="5" '
                     f'value="{value}" aria-label="Dalam lubang {h["n"]}, cm" aria-describedby="depth-hint depth-err">'
                     f'<span class="print-only">{value or "–"}</span>')
            c = self.cost(h)
            tail = (f'<td class="num">{field}</td><td>{cls}</td><td class="num">{"–" if c is None else rp(c)}</td>'
                    if rated else "")
            rows.append(f'<tr data-n="{h["n"]}" class="{"" if self.counted(h) else "out"}"><td>{box}</td><td><span class="n">{h["n"]}</span></td>'
                        f'<td class="num">{area(h["area"])}</td>{tail}</tr>')
        if rated:
            head = ('<th scope="col"><span class="sr">Masuk total</span></th><th scope="col">#</th><th scope="col" class="num">Luas</th>'
                    '<th scope="col" class="num">Dalam, cm</th><th scope="col">Kelas</th><th scope="col" class="num">Biaya</th>')
            foot = f'<tr><td></td><td colspan="4">Total, {len(self.shown())} lubang</td><td class="num">{rp(self.total()) if self.priced and self.shown() else "–"}</td></tr>'
        else:
            head = '<th scope="col"><span class="sr">Masuk total</span></th><th scope="col">#</th><th scope="col" class="num">Luas kasar</th>'
            foot = f'<tr><td></td><td>Total</td><td class="num">{self.rough_total()}</td></tr>'
        ask = (f'<p class="rate-err" id="depth-err" role="alert"></p>{self.depth_hint()}' if rated else "")
        return (f'<table class="holes" aria-label="Lubang di foto ini" data-cols="{6 if rated else 3}"><thead><tr>{head}</tr></thead>'
                f'<tbody>{"".join(rows)}</tbody>{f"<tfoot>{foot}</tfoot>" if len(s["holes"]) > 1 else ""}</table>{ask}')

    def depth_hint(self):
        """What to do with the depth column, or which number in it looks like millimetres."""
        odd = [h for h in self.s["holes"] if (self.deep(h) or 0) * 2 > h["dia"] / 10]
        if odd:
            return (f'<p class="hint warn screen-only" id="depth-hint">Lubang {odd[0]["n"]}: {cm(self.deep(odd[0]))} lebih dari setengah lebarnya. '
                    'Pastikan satuannya cm, bukan mm.</p>')
        if all(self.deep(h) for h in self.near()):
            return ""
        gives = "kelas dan volume" if self.priced else "volume"
        return (f'<p class="hint screen-only" id="depth-hint">Dalam tidak terbaca dari foto. Ukur titik terdalam dengan penggaris, lalu isi kolom Dalam '
                f'untuk mendapat {gives}.</p>')

    def rough_total(self):
        """In the rows' unit, and in the headline's when that one is m²."""
        total = sum(h["area"] for h in self.shown())
        rows, head = area(total, keep_cm2=True), area(total)
        return rows if rows == head else f"{rows} ({head})"

    def away(self, dist=None):
        """A distance in words, the photo's own by default; 1,52 m must not read as the 1,5 m limit itself."""
        dist, limit_m = dist or self.s["dist"], self.s["maxDist"]
        near, limit = nf(dist, 1), nf(limit_m, 1)
        return f"sedikit di atas {limit} m" if near == limit and dist > limit_m else f"sekitar {near} m"

    def far_note(self):
        """Which holes are past the limit in a photo whose sheet is within it."""
        ns = [str(h["n"]) for h in self.s["holes"] if h["far"]]
        if not ns:
            return ""
        names = " dan ".join([*([", ".join(ns[:-1])] if ns[1:] else []), ns[-1]])
        return (f'<p class="note warn"><b>Lubang {names} lebih dari {nf(self.s["maxDist"], 1)}\u00a0m dari kamera.</b> '
                'Hanya luas kasar, tidak masuk total. Foto ulang tiap lubang dari sekitar 1\u00a0m.</p>')

    def note(self):
        s = self.s
        if s["state"] == "none":
            return f'<p class="note">Kalau memang ada lubang: {AGAIN[0].lower()}{AGAIN[1:]}</p>'
        if s["state"] != "measured":
            if s.get("reasonCode") == "reference_cut":
                return ('<p class="note stop"><b>Kertas A4 terpotong tepi foto.</b> Ukurannya tidak bisa dipercaya, '
                        'jadi foto ini tidak diukur. Foto ulang dari sekitar 1\u00a0m dengan seluruh kertas masuk foto, '
                        'lalu pilih Foto lain.</p>')
            if s.get("dist") is None:
                return f'<p class="note stop"><b>Kertas A4 tidak ditemukan.</b> Tanpa itu ukuran tidak bisa dihitung. {AGAIN}</p>'
            return (f'<p class="note stop"><b>Foto dari {self.away()}, terlalu jauh.</b> '
                    f'Kemiringan jalan juga tidak terbaca, jadi foto ini tidak diukur. {AGAIN}</p>')
        if not s["rated"]:
            if not s.get("corners") and (s.get("dist") is None or s["dist"] <= s["maxDist"]):
                return ('<p class="note warn"><b>Kemiringan jalan tidak terbaca.</b> Luasnya hanya kasar, tanpa kelas dan biaya. '
                        'Foto ulang dari sekitar 1\u00a0m, agak miring ke bawah, dengan keempat sudut kertas terlihat jelas.</p>')
            return (f'<p class="note warn"><b>Foto dari {self.away()}.</b> Makin jauh, luasnya makin meleset, jadi lebih dari {nf(s["maxDist"], 1)}\u00a0m '
                    'tidak diberi kelas dan biaya. Foto ulang tiap lubang dari sekitar 1\u00a0m.</p>')
        return (self.far_note() + f'<p class="note">Luas dari foto biasanya meleset sekitar {nf(self.M["area"]["med"])}\u00a0%. <span class="screen-only">Hapus centang kalau tandanya bukan lubang.</span> '
                '<a href="#cara" data-ui="tab-cara">Seberapa tepat</a></p>')

    def result(self):
        s, measured = self.s, self.s["state"] == "measured"
        big, cap = self.headline()
        chips = []
        worst, several = self.worst(), len(self.shown()) > 1
        if self.priced and worst:
            chips.append(f'<span class="sev none">{BELOW.capitalize()}</span>' if worst == "Kecil"
                         else f'<span class="sev {worst}">Kelas {"terberat " if several else ""}{worst.lower()}</span>')
        # Unmeasured photos have nothing to detail or download; the header's Foto lain is their next step.
        actions = ('<div class="actions"><button type="button" class="btn" data-ui="drawer">Rincian</button>'
                   '<button type="button" class="btn primary" data-ui="menu" aria-haspopup="dialog">Unduh laporan</button></div>'
                   if measured else "")
        return f"""<div id="result">
          <p class="eyebrow">{self.eyebrow()}</p>
          <div><h1 class="big" id="big" tabindex="-1">{big}</h1><p class="big-cap">{cap.replace(" lubang", NB + "lubang", 1)}</p>{self.price_note() if self.priced and self.shown() else ""}</div>
          <div class="chips"{"" if chips else " hidden"}>{"".join(chips)}</div>
          {f'<div class="part">{self.surface_box()}<p class="print-only">Permukaan jalan: {SURF[self.surface]}</p></div>' if s["rated"] else ""}{f'<div class="part">{self.table()}</div>' if measured else ""}{self.note()}
          {"" if measured else self.credit()}
          {f'<div class="print-only part"><h3>Dari mana harga ini?</h3>{self.price_body()}</div>' if self.priced and self.shown() else ""}
          {actions}</div>"""

    def eyebrow(self):
        s = self.s
        return f'Contoh: {e(s["name"])} · {e(s["source"]["file"])}' if s.get("source") else f'Foto: {e(s["name"])}'

    def file(self):
        return self.s["source"]["file"] if self.s.get("source") else self.s["name"]

    # ---- price source, details ------------------------------------------------
    def price_body(self):
        """Where the price comes from: the sum and each hole's share first, then the rate's
        source, what it does and does not include, and its limits. Every fact of the note the
        owner approved on 2026-12-17 stays; only the layout changed."""
        R, M = self.D["rateInfo"], self.M
        official = f'Standar Harga Satuan Pekerjaan Konstruksi (SHSPK) {R["region"]} {R["year"]} ({R["reg"]}), item {R["item"]} "{R["name"]}", {rp(self.D["rate"])} per m²'
        own = self.own_rate()
        src = (f"Tarif yang Anda isi, {rp(self.rate)} per m², mengikuti daftar harga Anda sendiri. Bawaannya {official}."
               if own else f"{official}.")
        covers = " (tarif bawaan Gresik)" if own else ""
        levelling = ("<li>Perataan (P6) dihitung dengan tarif penambalan, karena tarif perataan belum ada di sini.</li>"
                     if any(self.deep(h) and method_code(self.deep(h)) == "P6" for h in self.shown()) else "")
        calc = ""
        if self.priced and self.shown():
            tiles = "".join(self.stat(f'Tambalan {h["n"]}, {nf(h["m2"], 4)}\u00a0m²', rp(self.cost(h))) for h in self.shown())
            calc = (f'<div class="hole-box price-sum"><div class="verdict-wrap"><div class="verdict"><span class="verdict-method">Perkiraan biaya</span>'
                    f'<span class="verdict-cost">{rp(self.total())}</span></div>'
                    f'<p class="basis">Luas tambalan (persegi panjang penutup lubang) × {rp(self.rate)} per m², sebelum dibulatkan.</p></div>'
                    f'<dl class="stats three">{tiles}</dl></div>')
        return f"""<div class="price">{calc}
          <section class="drawer-part"><h3>Sumber tarif</h3><p>{src}</p></section>
          <div class="two-col"><section class="drawer-part"><h3>Sudah termasuk{covers}</h3><p>Penambalan lubang dan lapis atas AC-WC (overlay). Kalau hanya menambal, biaya nyata bisa lebih rendah.</p></section>
          <section class="drawer-part"><h3>Belum termasuk{covers}</h3><ul><li>PPN.</li><li>Tepi tambahan di sekeliling lubang: pedoman tidak menyebut lebarnya, tambalan nyata biasanya lebih lebar.</li>
          <li>Pekerjaan lain di luar item ini.</li></ul></section></div>
          <section class="drawer-part"><h3>Batasnya</h3><ul><li>Tarif satu kabupaten; tiap daerah punya daftar sendiri. <span class="screen-only">Ganti tarif di <button type="button" class="linkish" data-ui="rate">Rincian</button>.</span></li>
            {levelling}<li>Luas lubang di foto berkertas A4 meleset median {nf(M["area"]["med"], 1)}\u00a0% (9 dari 10 di bawah {M["area"]["p90"]}\u00a0%).
            Biaya ikut meleset; besarnya belum diuji.</li>
            <li>Hanya jalan aspal, untuk memilah lubang yang dicek dulu; bukan RAB atau HPS.</li></ul></section></div>"""

    def drawer(self):
        """Details, one hole at a time: the verdict first, then figures as tiles, then the
        rate and how the photo was measured. The ten-row table this replaced (owner,
        2026-12-17) gave every line the same weight and needed scrolling. A frame holds what
        belongs to the chosen hole; what holds for the whole photo sits below it, each part
        under a line (owner, 2026-12-19: without dividers it was unclear which part was which)."""
        s, hs = self.s, self.s["holes"]
        tabs = ""
        if len(hs) > 1:
            # "Lubang 7" fits six across; past that the number alone, with the name for screen readers.
            name, label = ("", ' aria-label="Lubang {0}"') if len(hs) > 6 else ("Lubang ", "")
            tabs = ('<div class="seg hole-tabs" role="group" aria-label="Pilih lubang">' + "".join(
                f'<button type="button" data-ui="hole" data-n="{h["n"]}" aria-pressed="{"true" if i == 0 else "false"}"'
                f'{label.format(h["n"])}>{name}{h["n"]}</button>' for i, h in enumerate(hs)) + "</div>")
        holes = "".join(self.hole_detail(h, hidden=i > 0) for i, h in enumerate(hs))
        shared = " untuk semua lubang" if len(hs) > 1 else ""
        rate = (f"""<section class="drawer-part"><h3>Tarif{shared}</h3><div class="rate"><label for="rate-in">Rp per m²</label>
          <input id="rate-in" data-k="rate" inputmode="numeric" value="{nf(self.rate)}" aria-describedby="rate-src rate-err">
          <p class="muted small" id="rate-src">{"Tarif Anda" if self.own_rate() else e(self.D["rateSource"])}. Biaya = luas tambalan × tarif.</p></div>
          <p class="rate-err" id="rate-err" role="alert"></p></section>"""
                if self.priced else "")
        area_from = ("Luas dihitung di bidang jalan, dibaca dari sudut kertas. " if s["corners"]
                     else "Luas dihitung dari jumlah piksel terhadap acuan. ")
        lens = "Lensa dari data foto." if s["exif"] else f'Foto tanpa data lensa, jadi dianggap {nf(s["focal"])}\u00a0mm.'
        how = (f'Kertas A4 (21 × 29,7 cm), foto dari {self.away()}. {area_from}{lens} '
               f'Diukur <span class="nw">{e(s.get("measured", self.D["measured"]))}</span>.')
        return f"""<div class="hole-box">{tabs}{holes}</div><!-- /hole-box -->{rate}<section class="drawer-part"><h3>Pengukuran foto</h3><p class="basis">{how}</p>
          {self.credit()}</section>"""

    @staticmethod
    def stat(label, value, wide=False):
        cls = ' class="wide"' if wide else ""
        return f"<div{cls}><dt>{label}</dt><dd>{value}</dd></div>"

    def hole_detail(self, h, hidden=False):
        s, deep, sev = self.s, self.deep(h), self.sev(h)
        which = f' {h["n"]}' if len(s["holes"]) > 1 else ""
        rated = s["rated"] and not h["far"]
        if not rated:
            verdict = (f'<p class="basis">Lubang ini terlalu jauh, {self.away(h["dist"])} dari kamera: tanpa kelas dan biaya.</p>' if h["far"] else "")
            figures = [("Luas kasar", area(h["area"])), ("Garis tengah", cm(h["dia"] / 10))]
        else:
            if self.priced:
                cost = h["m2"] * self.rate
                left_out = "" if self.counted(h) else '<span class="muted small">tidak masuk total</span>'
                below = sev == "Kecil"
                source = ("Isi dalamnya di tabel hasil untuk mendapat kelas, cara perbaikan dan volume." if sev is None
                          else "Tabel 3 mulai dari dalam 1,3\u00a0cm dan garis tengah 10\u00a0cm; perbaikan: Bina Marga 1992." if below
                          else f"Kelas menurut Pd 01-2016-B 9.15.2 b: lubang lebih dari 75\u00a0cm, dihitung sebagai {nf(self.equivalent(h), 1)} lubang; perbaikan: Bina Marga 1992." if h["dia"] > MAX_TABLE_DIAMETER_MM
                          else "Kelas dari titik terdalam dan garis tengah (Pd 01-2016-B Tabel 3); perbaikan: Bina Marga 1992.")
                verdict = (f'<div class="verdict-wrap"><div class="verdict"><span class="sev {"none" if below or sev is None else sev}">'
                           f'{"belum ada kelas" if sev is None else BELOW if below else sev}</span>'
                           f'<span class="verdict-method">{self.method(h) if deep else "Tambalan"}</span><span class="verdict-cost">{rp(cost)}</span>{left_out}</div>'
                           f'<p class="basis">{source}</p></div>')
            else:
                verdict = '<div class="verdict"><span class="sev none">di luar cakupan pedoman</span></div>'
            figures = [("Luas", area(h["area"])), ("Garis tengah", cm(h["dia"] / 10))]
            if deep:
                figures += [("Terdalam", cm(deep)), ("Volume", "≈\u00a0" + volume(volume_cm3(h["area"], deep)))]
        patch, what = "", ""
        if rated:
            if deep:
                what = (f'<p class="basis figures-note">Dalam dari penggaris Anda. Volume = luas × dalam × {nf(FILLED_SHARE, 2)}, '
                        'bagian yang umumnya terisi.</p>')
            items = [("Ukuran", f'{nf(h["len"], 1)} × {nf(h["wid"], 1)}\u00a0cm'), ("Luas", f'{nf(h["m2"], 4)}\u00a0m²')]
            if self.priced and deep:
                items.append(("Aspal dingin (tidak masuk biaya)", f'≈\u00a0{nf(cold_mix_kg(volume_cm3(h["area"], deep)), 1)}\u00a0kg'))
            patch = (f'<div><h3>Tambalan lubang{which}</h3><dl class="stats">'
                     f'{"".join(self.stat(k, v, wide=k != "Luas") for k, v in items)}</dl></div>')
        return (f'<section class="hole-detail" data-n="{h["n"]}"{" hidden" if hidden else ""}><h3 class="print-only">Lubang {h["n"]}</h3>{verdict}'
                f'<div><h3>Ukuran lubang{which}</h3><dl class="stats">{"".join(self.stat(k, v) for k, v in figures)}</dl>{what}</div>'
                f'{patch}</section>')

    def credit(self):
        """CC BY attribution of a sample photo: file, set, author, licence."""
        src = self.s.get("source")
        return (f'<p class="muted small">Foto contoh: {e(src["file"])}{", dipotong" if src.get("cropped") else ""}, set <a href="{e(src["url"])}">{e(src["project"])}</a> '
                f'oleh <span class="nw">{e(src["owner"])}</span>, CC BY 4.0.</p>') if src else ""

    # ---- report ---------------------------------------------------------------
    def csv(self):
        """Rows with __DATE__ and __LOC__ left for the browser: the date must be the user's local date."""
        s = self.s
        num = lambda x, d: "" if x is None else nf(x, d).replace(".", "")
        out = ["baris;foto;tanggal_unduh;lokasi;lubang;dalam_total;luas_cm2;terdalam_cm_penggaris;volume_liter;"
               "kelas;perbaikan;tambalan_m2;permukaan;tarif_rp_per_m2;biaya_rp;lubang_setara"]
        for h in s["holes"]:
            deep = self.deep(h)
            out.append(";".join(str(v) for v in ["lubang", cell(self.file()), "__DATE__", "__LOC__", h["n"], "ya" if self.counted(h) else "tidak",
                       num(h["area"], 0), num(deep, 1), "" if deep is None else num(volume_cm3(h["area"], deep) / 1000, 1), self.csv_class(h),
                       self.method(h) if self.priced and deep else "", num(h["m2"], 4) if s["rated"] and not h["far"] else "", SURF[self.surface],
                       self.rate if self.priced and not h["far"] else "", num(self.cost(h), 0), num(self.equivalent(h), 1)]))
        out.append(";".join(str(v) for v in ["total", cell(self.file()), "__DATE__", "__LOC__", "", len(self.shown()),
                   num(sum(h["area"] for h in self.shown()), 0), "", "", "", "", "", SURF[self.surface],
                   self.rate if self.priced else "", num(self.total(), 0) if self.priced and self.shown() else "", ""]))
        plain = "Indikatif untuk memilah lubang yang dicek dulu, bukan RAB atau HPS."
        if any(self.deep(h) for h in s["holes"]):
            plain += f" Dalam diukur pengguna; volume = luas x dalam x {nf(FILLED_SHARE, 2)}."
        if not self.priced:  # nothing here has a price to explain
            return "\n".join(out + ["", cell(plain)])
        src = ("diisi pengguna, cakupannya tidak diketahui; luas belum termasuk tepi tambahan di sekeliling lubang" if self.own_rate()
               else f'{self.D["rateSource"]}, item {self.D["rateInfo"]["item"]}; sudah termasuk overlay AC-WC; belum termasuk PPN, '
                    "tepi tambahan di sekeliling lubang, dan pekerjaan lain di luar item")
        out += ["", cell(f"{plain} Biaya = luas persegi panjang tambalan x tarif "
                         f"per m2, dihitung sebelum dibulatkan. Tarif: {src}. Hanya jalan aspal.")]
        return "\n".join(out)

    def csv_class(self, h):
        if not self.s["rated"]:
            return ""
        if h["far"]:
            return "terlalu jauh"
        return "di luar cakupan" if not self.priced else BELOW if self.sev(h) == "Kecil" else self.sev(h) or ""
