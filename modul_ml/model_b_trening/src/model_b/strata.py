"""Entropia binarna głowy figur.

Składnik głowy figur jest binarną entropią z logitów. Głowy figur wchodzą
jako macierz [N, 88]. Średnia węzłowa dzieli sumę przez liczbę węzłów,
a nie przez liczbę kadrów.
"""

import torch
from torch import Tensor
import torch.nn.functional as F

from model_b.loader import FrameSample
from model_b.siec import ModelB


def batch_loss(
    model: ModelB,
    frames: tuple[FrameSample, ...] | list[FrameSample],
    device: torch.device,
) -> tuple[Tensor, int]:
    """Zwraca stratę wsadu i liczbę węzłów.

    Strata jest skalarem z gradientem. Drugi element jest liczbą węzłów,
    żeby epoka mogła złożyć średnią węzłową po całym przejściu, a nie
    średnią ze średnich wsadów. Wsad pusty albo złożony z samych odmów nie
    powinien tu dojść. Funkcja i tak odmawia, gdy węzłów nie ma: dzielenie
    przez zero zamieniłoby brak danych w NaN i krok optymalizatora.

    Składnik głowy figur jest binarną entropią z logitów.
    Głowy figur wchodzą jako macierz [N, 88].
    """

    if not frames:
        raise ValueError("Wsad nie ma kadrów.")
    totals = torch.zeros((), dtype=torch.float32, device=device)
    nodes = 0
    for frame in frames:
        if frame.refusal:
            raise ValueError(
                f"Kadr {frame.name} nie należy do wsadu uczącego. "
                "Odmowa grafu zostaje poza entropią i poza krokiem Adama."
            )
        logits = model(
            frame.features.to(device),
            frame.source.to(device),
            frame.target.to(device),
            frame.angles.to(device),
        )
        # To jeszcze nie jest średnia. Dzielenie przez liczbę węzłów robi
        # ta funkcja, jednym mianownikiem dla całego wsadu. Sumowanie najpierw
        # po węzłach kadru, a uśrednianie osobno w każdym kadrze, wróciłoby do
        # głosu „jeden kadr, jeden głos”.
        figure_terms = F.binary_cross_entropy_with_logits(
            logits.figures,
            frame.figures.to(device),
            reduction="none",
        )
        totals = totals + figure_terms.sum()
        nodes += int(frame.features.shape[0])
    if nodes < 1:
        raise ValueError("Wsad nie ma węzłów.")
    return totals / nodes, nodes
