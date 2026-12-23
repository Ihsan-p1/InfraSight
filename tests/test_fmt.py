"""Verification test: numbers read the way the approved desktop mockup shows them.

Indonesian only: decimal comma, dot thousands, a no-break space before the unit. Areas
round to 10 cm² and switch to m² with two decimals from 10 000 cm². Rounding is half up,
as the mockup's JavaScript Math.round does; Python's round() would give Rp 72.642 for
72 642,5 where the page showed Rp 72.643.

Run: python tests/test_fmt.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from gradio_app import fmt  # noqa: E402

NB = " "
failures = []


def check(name, got, want):
    ok = got == want
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f": got {got!r}, want {want!r}"))
    if not ok:
        failures.append(name)


check("thousands take a dot", fmt.nf(1234567), "1.234.567")
check("decimals take a comma", fmt.nf(1234.5, 1), "1.234,5")
check("rupiah round half up", fmt.idr(72642.5), f"Rp{NB}72.643")
check("rupiah drop the fraction", fmt.idr(308831.4), f"Rp{NB}308.831")
check("small areas round to 10 cm²", fmt.area(884.6), f"880{NB}cm²")
check("areas round half up to 10 cm²", fmt.area(885), f"890{NB}cm²")
check("areas from 10 000 cm² read in m²", fmt.area(10234), f"1,02{NB}m²")
check("an area rounding up to 10 000 cm² reads in m²", fmt.area(9996), f"1,00{NB}m²")
check("just under that stays in cm²", fmt.area(9994), f"9.990{NB}cm²")
check("depth in cm with one decimal", fmt.depth(13.04), f"13,0{NB}cm")
check("volume in litres with one decimal", fmt.volume(10012), f"10,0{NB}liter")
check("distance in metres with one decimal", fmt.distance(5.85), f"5,9{NB}m")
check("a percentage keeps one decimal", fmt.pct(26.64), f"26,6{NB}%")

sys.exit(1 if failures else 0)
