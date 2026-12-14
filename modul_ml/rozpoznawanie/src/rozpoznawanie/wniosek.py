"""Jedno przejście sieci i złożenie list kandydatów."""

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
    """Jeden punkt listy figury."""

    index: int
    logistic: float


@dataclass(frozen=True)
class FigureList:
    """Lista kandydatów jednej figury albo informacja, że listy nie złożono."""

    identifier: str
    catalog_stars: int
    list_length: int
    presence: float | None
    threshold: float
    admitted: bool
    points: tuple[CandidatePoint, ...]


@dataclass(frozen=True)
class PoolResult:
    """Wynik jednego kadru: powód odmowy i 88 list."""

    refusal: str
    figures: tuple[FigureList, ...]


def recognize(graph_text: str, model: ModelB, rules: FrozenRules) -> PoolResult:
    """Liczy listy kandydatów z tekstu grafu, sieci i reguł wag."""

    graph = read_graph(graph_text)
    if graph.refusal:
        return _refused(graph.refusal, rules)
    return _scored(graph, model, rules)


def _refused(refusal: str, rules: FrozenRules) -> PoolResult:
    """Oddaje 88 pustych list i powód odmowy, bez uruchamiania sieci."""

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
    """Uruchamia sieć na jednym kadrze i składa listy przez ten sam ucinacz co trening."""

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
