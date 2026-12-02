"""Rysunek figur, których boki zgadzają się z katalogiem kresek.

Publiczne wejście wewnętrzne to `dopasuj_nakladke` i `dopasuj_z_kodem`.
Backend ich nie woła. Woła `rozpoznaj_zdjecie` z pakietu `modul_ml`.
"""

from rysunek import dopasuj_nakladke, dopasuj_z_kodem

__all__ = ["dopasuj_nakladke", "dopasuj_z_kodem"]
