"""Podział numerów kadrów na wagi, wybór epoki i próg obecności.

Zdanie w `konfiguracja_uczenia.json` opisuje trzy role numeru. Ten moduł
nie parsuje tego zdania. Liczba 10 i reszta 1 są zapisane tutaj jako ta
sama reguła. Gdyby pętla czytała polski opis i ktoś zmienił w nim jedno
słowo, podział zmieniłby się bez zmiany architektury. Test sprawdza, że
zdanie w pliku nadal zawiera tę dziesiątkę i resztę 1, oraz że funkcje
poniżej tną właśnie po nich.

Jeden zbiór nie wybiera i epoki, i progu. Numer podzielny przez 10 zostaje
na próg obecności i na pomiar długości listy. Numer dający resztę 1 jest
wyborem epoki. Reszta numerów uczy wagi. Adam nie widzi dwóch pierwszych
grup, a próg nie jest liczony na grupie, która wybrała epokę.

Zbiór odbioru, 500 kadrów ziarna 1, do tego podziału nie wchodzi. Reguła
dotyczy numerów wewnątrz zestawu uczącego. Pętla osobno odmawia czytania
katalogu `wyniki`.
"""


def _require_positive(number: int) -> None:
    """Odmawia numeru, który nie jest kadrem generatora.

    Generator liczy od 1. Zero wrzucone do którejkolwiek roli ukryłoby
    zły plik: wyglądałoby jak kadr progowy, bo zero dzieli się przez 10.
    """

    if number < 1:
        raise ValueError(f"Numer kadru musi być dodatni, a jest {number}.")


def is_threshold_frame(number: int) -> bool:
    """Mówi, czy kadr służy do progu obecności i do długości listy.

    Numer jest liczbą ze rdzenia nazwy pliku: `0010.txt` ma numer 10.
    Zera z przodu nie tworzą osobnej numeracji. Kadr 10, 20, 30 i tak
    dalej nie wchodzi do entropii, nie wchodzi do licznika wag i nie
    wybiera epoki. Wchodzi do progu obecności dopiero po zamrożeniu wag
    oraz do pomiaru długości listy na tych samych, już zamrożonych wagach.
    """

    _require_positive(number)
    return number % 10 == 0


def is_epoch_selection(number: int) -> bool:
    """Mówi, czy kadr służy do wyboru epoki.

    Reszta 1 to kadry 1, 11, 21 i tak dalej. Po każdej epoce liczone są
    na nich dwa procenty: odzysk trzech prawdziwych wierzchołków w
    dwunastce oraz udział figur bez jedynki, które złożyłyby trójkę przy
    sigmoidzie 0,5. Te kadry nie wchodzą do Adama. Nie ustawiają też
    progu obecności: próg dopasowany do próbki, która wybrała epokę,
    przestałby być sprawdzeniem.
    """

    _require_positive(number)
    return number % 10 == 1


def is_weight_training(number: int) -> bool:
    """Mówi, czy kadr uczy wagi.

    Zostają numery, które nie są podzielne przez 10 i nie dają reszty 1.
    Przykłady: 2, 3, 4, 5, 6, 7, 8, 9, 12. Odmowa grafu i tak wyrzuca
    kadr z entropii, nawet gdy numer należy do tej grupy. Ta funkcja
    patrzy tylko na numer.
    """

    _require_positive(number)
    return not is_threshold_frame(number) and not is_epoch_selection(number)


def training_frames(frames):
    """Zostawia kadry, na których liczy się stratę i wagę klas.

    Wypadają trzy grupy. Numer podzielny przez 10 jest progiem obecności
    i nie może przesunąć wagi, bo potem próg byłby dobierany na przykładach,
    które już wpłynęły na koszt pomyłki. Numer z resztą 1 wybiera epokę
    i z tego samego powodu zostaje poza Adamem. Kadr z odmową grafu nie ma
    wiadomości, więc model na nim nie startuje. Jego węzły nie są
    przykładami straty i nie wolno ich doliczać do stosunku zer do jedynek:
    waga ma opisywać węzły, które naprawdę dają składnik entropii.
    """

    return tuple(
        frame
        for frame in frames
        if not frame.refusal and is_weight_training(frame.number)
    )


def epoch_frames(frames):
    """Zostawia kadry o reszcie 1, także te z odmową.

    Odmowa zostaje na liście, żeby procenty epoki mogły ją pominąć jawnie
    i nie wziąć pustego sigmoidu za przewidziany brak sygnału. Sieć na
    odmowie nie liczy logitów.
    """

    return tuple(frame for frame in frames if is_epoch_selection(frame.number))


def threshold_frames(frames):
    """Zostawia kadry o numerze podzielnym przez 10, także te z odmową.

    Odmowa zostaje na liście, żeby wybór progu mógł ją policzyć osobno
    i nie wziąć jej za dowód, że próg uciął trójkę. Sieć na odmowie
    nie liczy sigmoidu. Pusta pula na takim kadrze jest skutkiem braku
    grafu, nie skutkiem progu.
    """

    return tuple(frame for frame in frames if is_threshold_frame(frame.number))
