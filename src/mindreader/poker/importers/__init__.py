"""Hand-history importers. Every importer produces ``HandRecord`` objects; ``replay`` turns them into decisions."""
from .pehh import hand_to_pehh, iter_pehh, pehh_to_hand
from .phh import iter_hands as iter_phh_hands
from .phh import iter_phh_file, parse_phh_text, phh_to_hand
from .pokerstars import iter_pokerstars_hands, parse_pokerstars

__all__ = ["hand_to_pehh", "iter_pehh", "pehh_to_hand", "iter_phh_hands", "iter_phh_file", "parse_phh_text",
           "phh_to_hand", "iter_pokerstars_hands", "parse_pokerstars", "load_any"]


def load_any(path):
    """Load hands from a file by extension/content: .phh/.phhs, .json/.jsonl (pe-hh/1), otherwise PokerStars text."""
    from pathlib import Path
    p = Path(path)
    if p.suffix in (".phh", ".phhs"):
        return list(iter_phh_hands([p], source="phh"))
    if p.suffix in (".json", ".jsonl"):
        return list(iter_pehh(p))
    return list(iter_pokerstars_hands(p.read_text(encoding="utf-8")))
