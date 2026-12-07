"""Jedno przejście sieci i złożenie list kandydatów.

Wejściem jest tekst grafu po triangulacji. Wyjściem są listy punktów, po
jednej na figurę, które późniejszy etap dopasowania płytki może próbować
przypisać do gwiazd tej figury. Ten moduł nie liczy obrotu, nie nadaje
numeru katalogowego i nie decyduje, którą figurę narysować.

Gdy triangulacja zapisała odmowę, sieć się nie uruchamia. Puste listy są
wtedy wynikiem braku grafu, a nie wynikiem funkcji logistycznej. Głowa
szumu i głowa gwiazdy pola zostają w wagach, bo trening ich używał.
Przy zdjęciu te dwie mapy nie są liczone. Listy biorą się z głowy figur
i z głowy obecności.
"""

import json
from dataclasses import dataclass

import torch

import rozpoznawanie.sciezki  # noqa: F401
from model_b.siec import FIGURE_COUNT, ModelB
from triangulacja.read import read_model_a

from rozpoznawanie.odczyt import GraphRecord, read_graph
from rozpoznawanie.sciezki import default_catalog_path
from rozpoznawanie.wagi import FrozenRules


@dataclass(frozen=True)
class CandidatePoint:
    """Jeden punkt listy figury.

    `index` jest pierwotnym numerem wiersza detekcji, tym sprzed cięcia
    do 80 najjaśniejszych. Sieć liczy na węźle po cięciu. To pole jest
    już przeliczone z powrotem, żeby solver trafił w pełny plik punktów.
    `logistic` jest wartością funkcji logistycznej tej figury na tym
    punkcie, po przejściu sieci. Kolejność na liście jest malejąca według
    tej wartości. Przy równych wartościach wcześniejszy jest mniejszy indeks.
    """

    index: int
    logistic: float


@dataclass(frozen=True)
class FigureList:
    """Lista kandydatów jednej figury albo informacja, że listy nie złożono.

    `admitted` jest prawdą, gdy wartość funkcji logistycznej obecności jest
    równa progowi tej figury albo od niego większa i zamówiona długość jest
    dodatnia. Wtedy `points` niesie co najwyżej tyle indeksów, ile mówi
    `list_length`. Poniżej progu lista jest pusta, a punkt zostaje tylko w
    zbiorze detekcji, poza tym plikiem. `presence` jest puste, gdy sieć w
    ogóle nie liczyła, bo graf ma odmowę.
    """

    identifier: str
    catalog_stars: int
    list_length: int
    presence: float | None
    threshold: float
    admitted: bool
    points: tuple[CandidatePoint, ...]


@dataclass(frozen=True)
class PoolResult:
    """Wynik jednego kadru: powód odmowy i 88 list.

    Pusty `refusal` znaczy, że sieć policzyła listy. Niepusty jest tekstem
    odmowy triangulacji, a wszystkie listy są puste. Kolejność `figures`
    jest kolejnością wyjść sieci.
    """

    refusal: str
    figures: tuple[FigureList, ...]


def recognize(graph_text: str, model: ModelB, rules: FrozenRules) -> PoolResult:
    """Liczy listy kandydatów z tekstu grafu, sieci i reguł wag.

    Funkcja przyjmuje tylko graf. Tekst weryfikacji, numer katalogowy i
    współrzędne piksela nie są jej argumentami, bo sieć ich nie używa, a
    podanie etykiety obok wag dawałoby możliwość wstawienia jej do wejścia.
    Przy niepustej odmowie grafu sieć nie jest wołana. Przy grafie z
    krawędziami jedno przejście daje wartości funkcji logistycznej punktu
    i obecności, a lista każdej figury jest ucinana długością z wag i
    progiem klasy tej figury.
    """

    graph = read_graph(graph_text)
    if graph.refusal:
        return _refused(graph.refusal, rules)
    return _scored(graph, model, rules)


def _refused(refusal: str, rules: FrozenRules) -> PoolResult:
    """Oddaje 88 pustych list i powód odmowy, bez uruchamiania sieci.

    Długość i próg zostają przepisane z wag, żeby plik wyniku nadal mówił,
    jaka reguła obowiązywała. Wartości funkcji logistycznej nie ma, bo jej
    nie liczono. Wstawienie zera udawałoby, że sieć oceniła figurę jako
    nieobecną.
    """

    figures = tuple(
        FigureList(
            identifier=rules.identifiers[index],
            catalog_stars=rules.star_counts[index],
            list_length=rules.star_counts[index],
            presence=None,
            threshold=0.0,
            admitted=False,
            points=(),
        )
        for index in range(FIGURE_COUNT)
    )
    return PoolResult(refusal, figures)


def _scored(graph: GraphRecord, model: ModelB, rules: FrozenRules) -> PoolResult:
    """Uruchamia sieć na jednym kadrze i składa listy przez ten sam ucinacz co trening.

    Cechy, źródła, cele i kąty idą na to urządzenie, na którym leżą wagi.
    Zapis z treningu jest na procesorze. Gradient jest wyłączony: ten etap
    nic nie poprawia. Przejście pomija głowę szumu i głowę gwiazdy pola.
    Z wyniku bierze się głowę figur i głowę obecności. Wartość funkcji
    logistycznej jest liczona tutaj, już poza grafem wag, tak jak przy
    pomiarze list po zamrożeniu.
    """

    device = next(model.parameters()).device
    features = torch.tensor(graph.features, dtype=torch.float32, device=device)
    source = torch.tensor([edge[0] for edge in graph.edges], dtype=torch.long, device=device)
    target = torch.tensor([edge[1] for edge in graph.edges], dtype=torch.long, device=device)
    angles = torch.tensor(graph.angles, dtype=torch.float32, device=device)
    model.eval()
    with torch.no_grad():
        logits = model(features, source, target, angles, auxiliary=False)
        figure_probability = torch.sigmoid(logits.figures).detach().cpu()
    if tuple(figure_probability.shape) != (len(graph.features), FIGURE_COUNT):
        raise ValueError(
            "Sieć oddała wartości figur o kształcie "
            f"{tuple(figure_probability.shape)}, a węzłów jest {len(graph.features)}."
        )
    order = torch.argsort(figure_probability, dim=0, descending=True, stable=True)
    figures = []
    for index in range(FIGURE_COUNT):
        length = rules.star_counts[index]
        take = min(length, int(figure_probability.shape[0]))
        points = tuple(
            CandidatePoint(graph.rows[int(node)], float(figure_probability[int(node), index]))
            for node in order[:take, index].tolist()
        )
        figures.append(
            FigureList(
                identifier=rules.identifiers[index],
                catalog_stars=length,
                list_length=length,
                presence=None,
                threshold=0.0,
                admitted=length > 0,
                points=points,
            )
        )
    return PoolResult("", tuple(figures))


@dataclass(frozen=True)
class PunktNakladki:
    """Jedna kropka na kadrze, bez numeru katalogowego gwiazdy."""

    x: float
    y: float
    hip: int
    wnioskowany: bool
    indeks: int | None


@dataclass(frozen=True)
class FiguraNakladki:
    """Figura z kropkami i pustą listą odcinków."""

    identyfikator: str
    nazwa: str
    punkty: tuple[PunktNakladki, ...]
    odcinki: tuple


def trzy_figury(punkty_text: str, result: PoolResult) -> tuple[FiguraNakladki, ...]:
    """Zostawia trzy figury o największej sumie i oddaje kropki bez odcinków."""

    if result.refusal:
        return ()
    frame = read_model_a(punkty_text)
    catalog = json.loads(default_catalog_path().read_text(encoding="utf-8"))
    names = {
        body["source_id"]: body.get("name") or key
        for key, body in catalog["constellations"].items()
    }
    ranked = sorted(
        result.figures,
        key=lambda figure: sum(point.logistic for point in figure.points),
        reverse=True,
    )
    figures = []
    for figure in ranked[:3]:
        points = []
        for point in figure.points:
            star = frame.points[point.index]
            points.append(
                PunktNakladki(
                    x=star.x,
                    y=star.y,
                    hip=0,
                    wnioskowany=False,
                    indeks=point.index,
                )
            )
        figures.append(
            FiguraNakladki(
                identyfikator=figure.identifier,
                nazwa=names[figure.identifier],
                punkty=tuple(points),
                odcinki=(),
            )
        )
    return tuple(figures)
