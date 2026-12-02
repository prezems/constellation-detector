"""Kształt sieci: trzy warstwy, szerokość 64, suma, reziduum od drugiej."""

import inspect

import torch

from model_b.siec import EDGE_FEATURES, NODE_FEATURES, WIDTH, MessageLayer, ModelB


def test_parameter_count_is_the_three_layer_contract():
    """27675 wag to trzy MLP, trzy głowy punktowe i jedna wspólna głowa obecności.

    Warstwa 1: Linear(6, 64) i Linear(64, 64). Warstwy 2 i 3: Linear(68, 64)
    i Linear(64, 64). Głowa figur to Linear(64, 88), szum i gwiazda pola
    to Linear(64, 1). Głowa obecności to jeszcze jedno Linear(64, 1),
    czyli 65 wag. Razem 27610 + 65. ReLU nie ma wag. Czwarta warstwa przekazu
    albo ukryta warstwa głowy zmieniłaby tę liczbę inaczej niż o te 65.
    """

    model = ModelB()
    assert sum(parameter.numel() for parameter in model.parameters()) == 27675
    assert model.message_1.mlp[0].in_features == NODE_FEATURES + EDGE_FEATURES
    assert model.message_2.mlp[0].in_features == WIDTH + EDGE_FEATURES
    assert model.message_3.mlp[0].in_features == WIDTH + EDGE_FEATURES
    assert model.message_1.mlp[0].out_features == WIDTH
    assert model.figure_head.out_features == 88
    assert model.noise_head.out_features == 1
    assert model.field_head.out_features == 1
    assert model.presence_head.in_features == WIDTH
    assert model.presence_head.out_features == 1
    assert model.message_1.residual is False
    assert model.message_2.residual is True
    assert model.message_3.residual is True


def test_aggregation_is_a_sum_of_messages():
    """Dwie wiadomości o wartości 1 dają 2, nie 1. To odcina średnią po stopniu.

    Wagi MLP są wyzerowane, a obciążenie drugiej mapy ustawione na 1.
    Każda krawędź niesie więc wektor jedynek, niezależnie od stanu sąsiada.
    Węzeł z dwiema krawędziami wchodzącymi ma stan 2. Węzeł z jedną ma 1.
    Węzeł bez krawędzi zostaje zerem. Średnia dałaby 1 przy dwóch krawędziach.
    """

    layer = MessageLayer(NODE_FEATURES, residual=False)
    with torch.no_grad():
        for parameter in layer.parameters():
            parameter.zero_()
        layer.mlp[2].bias.fill_(1.0)
    state = torch.zeros(3, NODE_FEATURES)
    source = torch.tensor([1, 2, 0])
    target = torch.tensor([0, 0, 1])
    angles = torch.zeros(3, EDGE_FEATURES)
    output = layer(state, source, target, angles)
    assert torch.allclose(output[0], torch.ones(WIDTH) * 2)
    assert torch.allclose(output[1], torch.ones(WIDTH))
    assert torch.allclose(output[2], torch.zeros(WIDTH))


def test_residual_starts_at_the_second_layer():
    """Pierwsza warstwa nie dodaje cechy o szerokości 2 do stanu o szerokości 64.

    Przy wyzerowanym MLP suma wiadomości jest zerem. Warstwa rezydualna
    oddaje stan bez zmiany. Warstwa pierwsza oddaje zero, a nie kopię cechy.
    Uczona projekcja cechy na 64 nie istnieje: procedura dodaje stan do
    sumy dopiero wtedy, gdy oba składniki mają tę samą szerokość.
    """

    residual = MessageLayer(WIDTH, residual=True)
    first = MessageLayer(NODE_FEATURES, residual=False)
    with torch.no_grad():
        for parameter in residual.parameters():
            parameter.zero_()
        for parameter in first.parameters():
            parameter.zero_()
    state = torch.ones(2, WIDTH)
    features = torch.ones(2, NODE_FEATURES)
    source = torch.tensor([0])
    target = torch.tensor([1])
    angles = torch.zeros(1, EDGE_FEATURES)
    assert torch.allclose(residual(state, source, target, angles), state)
    assert torch.allclose(first(features, source, target, angles), torch.zeros(2, WIDTH))


def test_forward_returns_logits_without_a_hip_argument():
    """Wyjście ma 88 figur i dwie głowy pomocnicze. HIP nie jest parametrem.

    Sigmoidu w tym wyniku nie ma: wartości mogą leżeć poza [0, 1], bo są
    logitami. Głowa szumu ma kształt [N], nie [N, 1], żeby strata widziała
    jeden logit na węzeł.
    """

    model = ModelB()
    features = torch.zeros(4, NODE_FEATURES)
    source = torch.tensor([0, 1, 2, 3])
    target = torch.tensor([1, 2, 3, 0])
    angles = torch.zeros(4, EDGE_FEATURES)
    logits = model(features, source, target, angles)
    assert logits.figures.shape == (4, 88)
    assert logits.noise.shape == (4,)
    assert logits.field.shape == (4,)
    assert logits.presence.shape == (88,)
    assert "hip" not in inspect.signature(ModelB.forward).parameters


def test_two_star_figure_averages_two_states_and_keeps_the_parameter_count():
    """Figura o dwóch gwiazdach uśrednia dwa stany. Liczba wag zostaje 27675.

    Bufor szerokości nie jest parametrem. Szczyt figury 0 to dwa najwyższe
    stany, więc logit obecności jest ich średnią na pierwszej współrzędnej.
    Figura o pięciu gwiazdach przy czterech punktach uśrednia wszystkie cztery,
    bo szerszego szczytu na kadrze nie ma.
    """

    model = ModelB()
    counts = [5] * 88
    counts[0] = 2
    model.assign_star_counts(counts)
    assert int(model.presence_width[0]) == 2
    assert int(model.presence_width[1]) == 5
    assert sum(parameter.numel() for parameter in model.parameters()) == 27675
    state = torch.zeros(4, WIDTH)
    state[:, 0] = torch.tensor([1.0, 2.0, 3.0, 10.0])
    figure_logits = torch.zeros(4, 88)
    figure_logits[:, 0] = torch.tensor([0.0, 5.0, 4.0, 1.0])
    with torch.no_grad():
        model.presence_head.weight.zero_()
        model.presence_head.bias.zero_()
        model.presence_head.weight[0, 0] = 1.0
        presence = model._presence_logits(state, figure_logits)
    assert abs(float(presence[0]) - 2.5) < 1e-5
    assert abs(float(presence[1]) - 4.0) < 1e-5
