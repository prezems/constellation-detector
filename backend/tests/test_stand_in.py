"""Trzy zakończenia podstawienia bez wołania sieci."""

from __future__ import annotations

import io

import pytest
from PIL import Image

from app.stand_in import recognize_stand_in


def _jpeg(width: int) -> bytes:
    """Mały JPEG o zadanej szerokości. Podstawienie patrzy tylko na ten wymiar."""

    buffer = io.BytesIO()
    Image.new("RGB", (width, 40), (1, 1, 1)).save(buffer, format="JPEG")
    return buffer.getvalue()


def test_stand_in_draws_orion_when_width_divides_by_three():
    """Szerokość podzielna przez 3 daje Oriona i niepustą nakładkę."""

    result = recognize_stand_in(_jpeg(90))
    assert result.nakladka_pusta is False
    assert result.figury[0].identyfikator == "CON western Ori"
    assert result.figury[0].punkty[1].wnioskowany is True
    assert result.figury[0].odcinki[0].przerywany is True


def test_stand_in_empty_overlay():
    """Reszta 1 kończy się kodem braku zgodności i bez figur."""

    result = recognize_stand_in(_jpeg(91))
    assert result.nakladka_pusta is True
    assert result.kod == "NO_POSE"
    assert result.figury == ()


def test_stand_in_failure_raises():
    """Reszta 2 nie zwraca wyniku. Kolejka zamienia to na niedokończoną analizę."""

    with pytest.raises(RuntimeError):
        recognize_stand_in(_jpeg(92))
