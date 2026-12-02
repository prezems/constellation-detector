"""Decyzja, czy profil barwny pliku wolno przepuścić przez krzywą sRGB.

Obcy profil albo obraz już zapisany liniowo daje odmowę. Brak profilu
w JPEG-u, PNG i HEIF nie jest obcym profilem: takie pliki są traktowane jak sRGB.
"""

from model_a.types import ProfileVerdict

_ALLOWED_ICC = (
    ("display p3", "display_p3"),
    ("wide color sharing", "display_p3"),
    ("srgb", "srgb"),
    ("iec61966", "srgb"),
    ("iec 61966", "srgb"),
)


def _tag_text(payload: bytes) -> str:
    """Wyjmuje czytelną nazwę z jednego tagu profilu ICC.

    Tag typu `desc` ma po ośmiu bajtach nagłówka długość tekstu ASCII i sam tekst.
    Tag typu `mluc` ma od bajtu 8 liczbę nazw, a każda nazwa jest rekordem
    12-bajtowym: język, kraj, długość i położenie tekstu UTF-16 big-endian.
    Inny typ albo za krótki bufor daje pusty napis.
    """
    # SPOZA: układ typów ICC.1. Czytnik jest napisany do tej specyfikacji.
    # Nie pochodzi z Little CMS, Pillow ani sampleicc.
    if payload.startswith(b"desc") and len(payload) >= 12:
        count = int.from_bytes(payload[8:12], "big")
        return payload[12 : 12 + count].split(b"\x00", 1)[0].decode("latin1", "replace")
    if payload.startswith(b"mluc") and len(payload) >= 28:
        records = int.from_bytes(payload[8:12], "big")
        parts: list[str] = []
        for index in range(records):
            offset = 16 + index * 12
            if offset + 12 > len(payload):
                break
            length = int.from_bytes(payload[offset + 4 : offset + 8], "big")
            start = int.from_bytes(payload[offset + 8 : offset + 12], "big")
            raw = payload[start : start + length]
            parts.append(raw.decode("utf-16-be", "replace").strip("\x00"))
        return " ".join(parts)
    return ""


def icc_description(icc: bytes) -> str:
    """Skleja opisy ze wszystkich tagów `desc` w profilu ICC.

    Tablica tagów zaczyna się w bajcie 128: najpierw liczba tagów, potem
    rekordy po 12 bajtów (czterobajtowa sygnatura, położenie, rozmiar).
    Profil krótszy niż 132 bajty nie ma tej tablicy i daje pusty napis.
    """
    if len(icc) < 132:
        return ""
    # SPOZA: tablica tagów ICC.1. Przepisywane są tylko te offsety, nie cudzy parser.
    count = int.from_bytes(icc[128:132], "big")
    texts: list[str] = []
    for index in range(max(0, count)):
        offset = 132 + index * 12
        if offset + 12 > len(icc):
            break
        signature = icc[offset : offset + 4]
        start = int.from_bytes(icc[offset + 4 : offset + 8], "big")
        length = int.from_bytes(icc[offset + 8 : offset + 12], "big")
        if signature != b"desc":
            continue
        texts.append(_tag_text(icc[start : start + length]))
    return " ".join(texts).strip()


def assess_profile(
    *,
    icc: bytes | None,
    has_srgb_chunk: bool,
    gamma: float | None,
    file_format: str,
) -> ProfileVerdict:
    """Mówi, czy kanały wolno linearyzować krzywą sRGB.

    Zapisany profil Display P3, sRGB albo IEC 61966 przechodzi. Opis
    „Wide Color Sharing” też: tak iPhone nazywa Display P3 w pliku HEIC.
    Inny zapisany profil nie przechodzi. Sam znacznik sRGB w PNG, bez profilu
    ICC, też przechodzi. Gamma w okolicy 1,0, bez znacznika sRGB, oznacza
    obraz już liniowy i jest odmową: krzywa sRGB podniosłaby go do potęgi.
    JPEG, PNG, WebP, BMP i HEIF bez żadnego profilu są przyjęte jak sRGB.
    Inny format bez profilu jest odmową.
    """
    if icc:
        description = icc_description(icc).lower()
        for needle, name in _ALLOWED_ICC:
            if needle in description:
                return ProfileVerdict(name=name, allowed=True, linearization="srgb")
        if description:
            return ProfileVerdict(name=description.split()[0][:40], allowed=False, linearization="")
        return ProfileVerdict(name="icc", allowed=False, linearization="")

    if has_srgb_chunk:
        return ProfileVerdict(name="srgb", allowed=True, linearization="srgb")

    if gamma is not None and abs(float(gamma) - 1.0) <= 0.02:
        return ProfileVerdict(name="liniowy", allowed=False, linearization="")

    if file_format in {"jpeg", "png", "webp", "bmp", "heif"} or not file_format:
        return ProfileVerdict(name="brak", allowed=True, linearization="srgb")

    return ProfileVerdict(name=file_format or "nieznany", allowed=False, linearization="")
