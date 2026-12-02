"""Waga n0/n1 i redukcja entropii po węzłach, potem suma po głowach."""

import math

import torch

from model_b.loader import FrameSample
from model_b.podzial import training_frames
from model_b.siec import FIGURE_COUNT, ModelB
from model_b.strata import PositiveWeights, batch_loss, list_penalty, positive_weights


def _ids():
    """Zwraca 88 sztucznych identyfikatorów figur, w kolejności głów sieci."""
    return tuple(f"CON western {index:02d}" for index in range(FIGURE_COUNT))


def _frame(number, figures, noise, field, refusal=""):
    """Kadr o pustych krawędziach. Do straty z wyzerowaną siecią krawędzie nie są potrzebne."""

    nodes = figures.shape[0]
    return FrameSample(
        number=number,
        name=f"{number:04d}",
        seed=2,
        refusal=refusal,
        features=torch.zeros(nodes, 2),
        source=torch.zeros(0, dtype=torch.long),
        target=torch.zeros(0, dtype=torch.long),
        angles=torch.zeros(0, 4),
        figures=figures,
        noise=noise,
        field=field,
        figure_ids=_ids(),
    )


def test_positive_weight_is_capped_and_raw_ratio_stays():
    """Każda głowa figur ma jedną jedynkę i 89 zer, więc surowy stosunek wynosi 89.

    Sufit 50 obcina wagę, która idzie do entropii. Surowy stosunek zostaje
    obok, żeby było widać obcięcie. Dziewięćdziesiąt węzłów: przekątna
    jedynek na 88 figurach, potem jeden szum i jedna gwiazda pola. Kadr 10
    jest progiem obecności i nie może zmienić stosunku. Kadr 1 wybiera
    epokę i też nie wchodzi. Kadr z odmową wypada. Zostaje kadr 2.
    Szum i gwiazda pola sufitu nie dostają, więc zostają przy 89.
    Na tym kadrze żadna figura nie ma pięciu wierzchołków, więc waga
    obecności jeszcze nie istnieje. Pętla pełnego zestawu takiego braku
    nie puszcza. Ten test sprawdza sam stosunek węzłowy.
    """

    nodes = 90
    figures = torch.zeros(nodes, FIGURE_COUNT)
    for column in range(FIGURE_COUNT):
        figures[column, column] = 1
    noise = torch.zeros(nodes)
    field = torch.zeros(nodes)
    noise[88] = 1
    field[89] = 1
    training = _frame(2, figures, noise, field)
    threshold = _frame(10, torch.ones(1, FIGURE_COUNT), torch.zeros(1), torch.zeros(1))
    epoch = _frame(1, figures, noise, field)
    refused = _frame(3, figures, noise, field, refusal="zdegenerowany")
    kept = training_frames((training, threshold, epoch, refused))
    assert kept == (training,)
    weights = positive_weights(kept)
    assert weights.nodes == 90
    assert torch.allclose(weights.raw_figures, torch.full((FIGURE_COUNT,), 89.0))
    assert torch.allclose(weights.figures, torch.full((FIGURE_COUNT,), 50.0))
    assert float(weights.noise) == 89.0
    assert float(weights.field) == 89.0
    assert int(weights.one_figures[0]) == 1
    assert int(weights.zero_figures[0]) == 89
    assert weights.presence_weight is None
    assert weights.presence_ones == 0


def test_head_without_a_one_is_refused():
    """Brak jedynki na drugiej figurze jest nazwany w błędzie i nie dostaje stałej."""

    import pytest

    figures = torch.zeros(3, FIGURE_COUNT)
    figures[0, 0] = 1
    for column in range(2, FIGURE_COUNT):
        figures[0, column] = 1
    noise = torch.tensor([0.0, 1.0, 0.0])
    field = torch.tensor([0.0, 0.0, 1.0])
    frame = _frame(2, figures, noise, field)
    with pytest.raises(ValueError, match="nie istnieje"):
        positive_weights((frame,))


def test_zero_logits_match_the_weighted_binary_entropy():
    """Przy logiecie 0 człon jedynki z wagą 3 i człon zera dają razem 2 ln 2 na tę głowę.

    Sieć jest wyzerowana, więc każdy logit jest zerem, niezależnie od kątów.
    Dwa węzły: wierzchołek pierwszej figury oraz szum. Pozostałe głowy figur
    i głowa pola widzą same zera. Głowa szumu widzi zero i jedynkę z wagą 1.
    Suma średnich po 90 głowach wynosi 91 ln 2. Test zamyka i wagę dodatnią,
    i dodawanie głów, i dzielenie przez liczbę węzłów.
    """

    figures = torch.zeros(2, FIGURE_COUNT)
    figures[0, 0] = 1
    frame = _frame(2, figures, torch.tensor([0.0, 1.0]), torch.zeros(2))
    weights = PositiveWeights(
        figures=torch.ones(FIGURE_COUNT),
        noise=torch.tensor(1.0),
        field=torch.tensor(1.0),
        zero_figures=torch.ones(FIGURE_COUNT),
        one_figures=torch.ones(FIGURE_COUNT),
        zero_noise=1,
        one_noise=1,
        zero_field=1,
        one_field=1,
        nodes=2,
    )
    with torch.no_grad():
        weights.figures[0] = 3
    model = ModelB()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    loss, nodes, extra = batch_loss(model, (frame,), weights, torch.device("cpu"))
    assert nodes == 2
    # 91 ln 2 to suma średnich 90 głów węzłowych. Obecność na tym kadrze
    # ma same zera i logit zero, więc dokłada jeszcze jedno ln 2. Kary
    # listy nie ma, bo punktów jest mniej niż trzy.
    assert torch.allclose(extra, torch.tensor(math.log(2)))
    assert torch.allclose(loss, torch.tensor(92 * math.log(2)))


def test_threshold_frame_is_refused_by_the_weight_function():
    """Podanie kadru 10 wprost jest błędem, nie cichym pominięciem tej dziesiątki."""

    import pytest

    figures = torch.zeros(2, FIGURE_COUNT)
    figures[0, :] = 1
    frame = _frame(10, figures, torch.tensor([0.0, 1.0]), torch.zeros(2))
    with pytest.raises(ValueError, match="nie uczy wag"):
        positive_weights((frame,))


def test_list_penalty_is_near_zero_when_the_third_true_logit_clears_the_twelfth():
    """Trzeci prawdziwy logit wysoko nad dwunastym daje karę bliską zera.

    Pięć pierwszych punktów figury ma logit 5. Reszta kolumny ma logit -4.
    Dwunasty logit to -4. Zapas 1 jest spełniony z dużą nawiązką, więc
    softplus schodzi prawie do zera. Figura bez jedynek ma trzeci logit -4
    i jej kara też jest mała. Suma obu średnich zostaje mała.
    """

    logits = torch.full((12, FIGURE_COUNT), -4.0)
    labels = torch.zeros(12, FIGURE_COUNT)
    labels[:5, 0] = 1
    logits[:5, 0] = 5.0
    penalty = list_penalty(logits, labels)
    assert float(penalty) < 0.05


def test_list_penalty_grows_when_true_vertices_lose_to_the_twelfth():
    """Prawdziwe wierzchołki pod dwunastką dają karę wyraźnie dodatnią.

    Dwanaście najwyższych logitów to same zera na obcych punktach. Pięć
    prawdziwych wierzchołków stoi na końcu, z logitem -2, więc do dwunastki
    nie wchodzą. Trzeci prawdziwy nie wystaje nad dwunasty. Softplus tego
    niedoboru plus zapas 1 jest większy niż 1.
    """

    logits = torch.zeros(17, FIGURE_COUNT)
    labels = torch.zeros(17, FIGURE_COUNT)
    labels[:5, 0] = 1
    logits[:5, 0] = -2.0
    penalty = list_penalty(logits, labels)
    assert float(penalty) > 1.0


def test_absent_figure_is_penalized_when_the_third_logit_is_high():
    """Figura bez jedynki z wysokim trzecim logitem dokłada dodatnią karę.

    Wszystkie 88 kolumn mają trzeci logit równy 2, więc średnia po figurach
    bez jedynki nie rozcieńcza się jedną cichą kolumną. Softplus z 2 jest
    większy niż 1. Figura z jedynkami od 1 do 4 do tej średniej nie wchodzi,
    a na tym kadrze takich figur nie ma.
    """

    logits = torch.full((4, FIGURE_COUNT), 2.0)
    labels = torch.zeros(4, FIGURE_COUNT)
    penalty = list_penalty(logits, labels)
    assert float(penalty) > 1.0


def test_two_star_list_penalty_uses_the_second_true_logit_and_the_fourth_place():
    """Dwie gwiazdy mają wystawać nad czwarty logit, a nie nad dwunasty.

    Dwa prawdziwe logity są zerami, cztery obce są piątkami. Czwarty logit
    kolumny to 5. Softplus niedoboru jest duży. Pozostałe figury, liczone
    jak pięciogwiazdowe, mają trzeci logit głęboko ujemny i nie zagłuszają
    tej jednej klasy.
    """

    logits = torch.full((6, FIGURE_COUNT), -8.0)
    labels = torch.zeros(6, FIGURE_COUNT)
    labels[:2, 0] = 1
    logits[:2, 0] = 0.0
    logits[2:, 0] = 5.0
    counts = [5] * FIGURE_COUNT
    counts[0] = 2
    penalty = list_penalty(logits, labels, counts)
    assert float(penalty) > 1.0


def test_absent_pair_is_penalized_on_the_second_logit():
    """Figura o dwóch gwiazdach bez jedynki jest karana drugim logitem.

    Drugi logit tej kolumny wynosi 2. Trzeci logit figur od pięciu gwiazd
    leży nisko, więc średnia klasy dwóch gwiazd nie rozpuszcza się w nich.
    """

    logits = torch.full((4, FIGURE_COUNT), -8.0)
    logits[:, 0] = 2.0
    labels = torch.zeros(4, FIGURE_COUNT)
    counts = [5] * FIGURE_COUNT
    counts[0] = 2
    penalty = list_penalty(logits, labels, counts)
    assert float(penalty) > 1.0


def test_presence_class_weights_follow_two_three_four_and_five():
    """Jedynka obecności zależy od klasy, a waga jest liczona osobno w klasie.

    Dwie gwiazdy chcą obu wierzchołków, trzy wszystkich trzech, cztery co
    najmniej trzech, a od pięciu co najmniej pięciu. Drugi kadr gasi te
    cztery kolumny, więc każda klasa ma i jedynkę, i zero. Wagi się nie
    mieszają: klasa dwóch gwiazd nie dostaje wagi klasy od pięciu.
    """

    nodes = 90
    counts = [2, 3, 4] + [5] * (FIGURE_COUNT - 3)

    def base():
        """Buduje etykietę, w której każdy węzeł należy do jednej kolumny figur.

        Dzięki temu każda głowa ma i trafienie, i puste miejsca."""
        figures = torch.zeros(nodes, FIGURE_COUNT)
        for column in range(FIGURE_COUNT):
            figures[column, column] = 1
        return figures

    present = base()
    present[50, 0] = 1
    present[80, 1] = 1
    present[81, 1] = 1
    present[82, 2] = 1
    present[83, 2] = 1
    present[70, 3] = 1
    present[71, 3] = 1
    present[72, 3] = 1
    present[73, 3] = 1
    noise = torch.zeros(nodes)
    field = torch.zeros(nodes)
    noise[88] = 1
    field[89] = 1
    absent = base()
    absent[:, 0] = 0
    absent[:, 1] = 0
    absent[:, 2] = 0
    absent[:, 3] = 0
    absent[0, 4] = 1
    absent[1, 5] = 1
    absent[2, 6] = 1
    absent[3, 7] = 1
    weights = positive_weights(
        (
            _frame(2, present, noise, field),
            _frame(3, absent, noise, field),
        ),
        counts=counts,
    )
    by_class = {key: (ones, zeros, weight) for key, ones, zeros, weight in weights.presence_classes}
    assert weights.presence_ready is True
    assert by_class[2] == (1, 1, 1.0)
    assert by_class[3] == (1, 1, 1.0)
    assert by_class[4] == (1, 1, 1.0)
    assert by_class[5][0] == 1
    assert float(weights.presence_weight[0]) == 1.0
    assert float(weights.presence_weight[3]) == by_class[5][2]
