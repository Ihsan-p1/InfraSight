"""Numbers as the approved desktop mockup shows them, in Indonesian.

Decimal comma, dot thousands and a no-break space before the unit, so "880 cm²" never
breaks across lines. Rounding is half up on the decimal digits as written: a float's
binary error would otherwise round 72 642,5 down, and Python's round() rounds half to
even.
"""
import re
from decimal import ROUND_HALF_UP, Decimal

NB = " "  # no-break space


def _half_up(x: float, places: int = 0) -> Decimal:
    return Decimal(str(x)).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)


def nf(x: float, places: int = 0) -> str:
    """1234567.5 -> "1.234.568"; nf(1234.5, 1) -> "1.234,5"."""
    text = f"{_half_up(x, places):,.{places}f}"
    return text.replace(",", "_").replace(".", ",").replace("_", ".")


def idr(amount: float) -> str:
    return f"Rp{NB}{nf(amount)}"


def area(cm2: float, keep_cm2: bool = False) -> str:
    """cm² rounded to 10 below 10 000 cm², m² with two decimals from there. The switch
    reads the rounded value, so 9 996 cm² shows as 1,00 m², not 10.000 cm². `keep_cm2`
    is for a total under rows in cm²."""
    rounded = _half_up(cm2 / 10) * 10
    if rounded >= 10000 and not keep_cm2:
        return f"{nf(cm2 / 10000, 2)}{NB}m²"
    return f"{nf(rounded)}{NB}cm²"


def depth(cm: float) -> str:
    return f"{nf(cm, 1)}{NB}cm"


def volume(cm3: float) -> str:
    return f"{nf(cm3 / 1000, 1)}{NB}liter"


def distance(m: float) -> str:
    return f"{nf(m, 1)}{NB}m"


def pct(value: float) -> str:
    return f"{nf(value, 1)}{NB}%"


def keep_units(text: str) -> str:
    """Join a number to its unit in free text ("4,1 m" -> "4,1 m") so they never break apart."""
    return re.sub(r"(?<=\d) (?=(m|cm|mm|%)\b)", NB, text)
