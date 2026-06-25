from __future__ import annotations

from dataclasses import dataclass
import sys


@dataclass(frozen=True)
class CurrencyConfig:
    usd_to_inr: float = 83.0
    use_compact_units: bool = True  # show Lakh/Crore when large


def _format_indian_grouping(n: int) -> str:
    s = str(abs(int(n)))
    if len(s) <= 3:
        out = s
    else:
        last3 = s[-3:]
        rest = s[:-3]
        parts: list[str] = []
        while len(rest) > 2:
            parts.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            parts.append(rest)
        out = ",".join(reversed(parts)) + "," + last3
    return f"-{out}" if n < 0 else out


def format_inr(amount: float, *, symbol: str = "₹", compact: bool = True) -> str:
    """
    Format INR with Indian grouping. If compact=True, show Lakh/Crore for large values.
    """
    # Some Windows terminals can't print ₹ (cp1252). Fall back for console output.
    try:
        (symbol).encode(sys.stdout.encoding or "utf-8")
    except Exception:
        symbol = "INR "

    x = float(amount)
    sign = "-" if x < 0 else ""
    x = abs(x)

    if compact:
        if x >= 1e7:  # crore
            return f"{sign}{symbol}{x/1e7:.2f} Cr"
        if x >= 1e5:  # lakh
            return f"{sign}{symbol}{x/1e5:.2f} L"

    return f"{sign}{symbol}{_format_indian_grouping(round(x))}"


def usd100k_to_inr(med_house_val_100k: float, usd_to_inr: float) -> float:
    # MedHouseVal is in $100k units in California Housing dataset
    return float(med_house_val_100k) * 100_000.0 * float(usd_to_inr)

