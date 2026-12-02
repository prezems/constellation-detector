"""Trzy warstwy przekazu wiadomości i liniowe głowy modelu B.

Procedura, sekcja 4.2, ustala kształt, którego nie wolno tu poszerzyć:
trzy warstwy, stan 64, MLP wiadomości o wyjściu 64, agregacja sumą,
połączenie rezydualne od drugiej warstwy. Mediana skoków na zbiorze
odbioru wynosi 2, więc grafu się nie skraca i czwartej warstwy się nie
dokłada. Brak pliku pomiaru zatrzymuje pętlę uczącą, nie ten moduł:
sam obiekt sieci da się zbudować w teście, a wagi z takiego obiektu
nie są odbiorem, dopóki pętla nie zapisze obok nich mediany.

Wiadomość skleja stan sąsiada z czterema kątami krawędzi i puszcza to
przez MLP. Nie jest to GATv2: tam kąt wchodzi tylko do wagi uwagi,
a do klasyfikatora jedzie sama jasność sąsiada. Geometria ma być treścią
wiadomości, nie skalarem przy sklejaniu jasności.

Warstwa nie dziedziczy po bibliotece grafowej. Operacja to sklejenie,
dwie mapy liniowe i suma na indeksach. Osobna zależność zasłoniłaby
właśnie ten wzór, a przy 27675 wagach nic by nie przyspieszyła.

Czwarta głowa, obecność figury, jest jedną wspólną mapą liniową z 64
wejściami i jednym wyjściem. Nie jest czwartą warstwą przekazu. Czyta
stan po trzeciej warstwie i nie wysyła nic z powrotem do grafu.
"""

from dataclasses import dataclass

import torch
from torch import Tensor, nn


# Szerokości są częścią kontraktu REQ-CD-B-FUN-01, FUN-03 i FUN-07.
# Zmiana którejkolwiek z nich daje inne wagi niż ta wersja specyfikacji.
NODE_FEATURES = 2
EDGE_FEATURES = 4
WIDTH = 64
LAYER_COUNT = 3
FIGURE_COUNT = 88
# Sufit szerokości szczytu. Figura o pięciu i więcej gwiazdach uśrednia pięć stanów.
# Figura o dwóch, trzech albo czterech gwiazdach uśrednia tyle stanów, ile ma gwiazd.
# Bufor `presence_width` niesie tę szerokość na każdą z 88 figur. Bez katalogu stoi tu piątka.
PRESENCE_TOP = 5


@dataclass(frozen=True)
class HeadLogits:
    """Logity jednego kadru, jeszcze przed sigmoidem.

    `figures` ma kształt [N, 88], w kolejności `figury_western`. `noise`
    i `field` mają kształt [N]. `presence` ma kształt [88]: jeden logit
    na figurę, nie na punkt. Sigmoid jest w stracie (w postaci stabilnej,
    razem z logarytmem) i drugi raz przy puli trójek. Trzymanie go w tym
    obiekcie dawałoby podwójne nasycenie: logit bliski zera albo jedynce
    traci gradient, zanim entropia zdąży go użyć.

    Głowa szumu i głowa gwiazdy pola nie wracają do grafu. Następna warstwa
    czyta stan sprzed głów, nie ich logit. Na wnioskowaniu pula też ich
    nie czyta. Są w tym obiekcie, bo strata treningowa ich potrzebuje,
    a nie dlatego, że filtrują figurę.

    Logit obecności też nie wraca do grafu. Mówi tylko, czy szczyt listy
    tej figury jest na tyle zwarty, żeby w ogóle składać z niej trójki.
    """

    figures: Tensor
    noise: Tensor
    field: Tensor
    presence: Tensor


class MessageLayer(nn.Module):
    """Jedna warstwa: MLP na (stan sąsiada, kąty), potem suma na celu.

    `state_width` jest szerokością stanu, który warstwa dostaje. Pierwsza
    warstwa dostaje 2, bo stanem wejściowym jest cecha (m − m10, bit).
    Druga i trzecia dostają 64, bo stanem jest wyjście poprzedniej warstwy.
    Wektor kątów ma zawsze 4 liczby i między warstwami się nie przelicza.

    MLP to dwie mapy liniowe z ReLU między nimi. Jedna mapa liniowa nie
    jest MLP. ReLU na wyjściu wiadomości procedura pomija: po nim każda
    ujemna współrzędna znikłaby przed sumą, a suma ma nieść także znak.
    ReLU w środku jest po to, żeby dwie mapy nie złożyły się w jedną.

    `residual` jest fałszem tylko na pierwszej warstwie. Dodanie stanu
    o szerokości 2 do sumy o szerokości 64 nie jest określone. Uczona
    projekcja, która by to umożliwiła, byłaby dodatkową mapą poza wzorem
    „stan sprzed warstwy plus zagregowane wiadomości”. Od drugiej warstwy
    oba składniki mają szerokość 64 i dodają się bez macierzy na skrócie.
    """

    def __init__(self, state_width: int, *, residual: bool) -> None:
        """Buduje dwie mapy liniowe wiadomości i zapamiętuje, czy stan się dodaje.

        `state_width` jest szerokością stanu wchodzącego do warstwy.
        `residual` jest prawdą od drugiej warstwy, gdy stan i suma wiadomości
        mają tę samą szerokość i wolno je dodać bez dodatkowej macierzy.
        """

        super().__init__()
        if state_width < 1:
            raise ValueError("Stan warstwy musi mieć dodatnią szerokość.")
        if residual and state_width != WIDTH:
            raise ValueError(
                "Połączenie rezydualne dodaje stan do sumy wiadomości. "
                "Oba składniki mają szerokość 64. Pierwsza warstwa startuje "
                "z cechy o szerokości 2 i tego dodawania nie ma."
            )
        self.state_width = state_width
        self.residual = residual
        self.mlp = nn.Sequential(
            nn.Linear(state_width + EDGE_FEATURES, WIDTH),
            nn.ReLU(),
            nn.Linear(WIDTH, WIDTH),
        )

    def forward(self, state: Tensor, source: Tensor, target: Tensor, angles: Tensor) -> Tensor:
        """Liczy nowy stan każdego węzła.

        `source` jest węzłem, od którego wiadomość wychodzi, `target`
        węzłem, który ją sumuje. Taka jest kolejność w grafie triangulacji:
        pierwsza liczba pary to źródło wiadomości, druga to cel. Stan
        sklejany z kątami jest stanem źródła, czyli sąsiada z punktu
        widzenia celu. Stan celu na tej warstwie do wiadomości nie wchodzi.

        Przy pustej liście krawędzi suma zostaje zerem. Na pierwszej
        warstwie cały stan jest wtedy zerem. Na kolejnej zero dodaje się
        do stanu dotychczasowego, więc węzeł bez sąsiada trzyma to, co
        już zebrał. Triangulacja przy co najmniej trzech punktach daje
        krawędzie w obie strony. Pusta lista zdarza się na kadrze, którego
        pętla i tak nie uczy, bo graf został odmówiony.
        """

        if state.ndim != 2 or state.shape[1] != self.state_width:
            raise ValueError(
                f"Stan ma mieć kształt [N, {self.state_width}], "
                f"a ma {tuple(state.shape)}."
            )
        if source.shape != target.shape or source.ndim != 1:
            raise ValueError("Źródło i cel wiadomości mają być dwiema listami tej samej długości.")
        if angles.ndim != 2 or angles.shape[1] != EDGE_FEATURES or angles.shape[0] != source.shape[0]:
            raise ValueError("Kąty mają mieć kształt [E, 4], zgodny z liczbą krawędzi.")
        if source.device != state.device or target.device != state.device or angles.device != state.device:
            raise ValueError("Stan, krawędzie i kąty muszą leżeć na tym samym urządzeniu.")
        if source.numel() and (
            int(source.min()) < 0
            or int(target.min()) < 0
            or int(source.max()) >= state.shape[0]
            or int(target.max()) >= state.shape[0]
        ):
            raise ValueError("Indeks krawędzi leży poza listą węzłów.")

        # SPOZA: wiadomość = MLP(stan sąsiada sklejony z [A1, B1, A2, B2]), sekcja 4.2.
        incoming = self.mlp(torch.cat((state[source], angles), dim=1))
        # Suma, nie średnia. Średnia dzieli rzadki sygnał wierzchołka przez
        # stopień węzła. W triangulacji ten stopień jest rzędu sześciu,
        # więc średnia gasi właśnie tę wiadomość, którą warstwa ma przenieść.
        aggregated = state.new_zeros((state.shape[0], WIDTH))
        if source.numel():
            aggregated.index_add_(0, target, incoming)
        if self.residual:
            # SPOZA: od drugiej warstwy stan := stan + suma wiadomości, sekcja 4.2.
            return state + aggregated
        return aggregated


class ModelB(nn.Module):
    """Sieć kadru: trzy przekazy, trzy głowy punktowe i jedna głowa obecności.

    Kolejność warstw jest związana z szerokością. `message_1` czyta cechę
    [N, 2] i oddaje stan [N, 64] bez zejścia rezydualnego. `message_2`
    i `message_3` czytają ten stan, dodają do niego sumę swoich wiadomości
    i nie zmieniają szerokości. Te dwie warstwy nie dzielą wag. Wspólne
    wagi byłyby jedną funkcją stosowaną dwa razy, a procedura mówi o trzech
    warstwach, nie o jednej warstwie w pętli.

    Po trzeciej warstwie stan idzie na trzy osobne mapy liniowe: 88 figur,
    szum, gwiazda pola. Osobna mapa, a nie jeden rząd 90 logitów zapisany
    bez nazwy, zostawia w pliku wag trzy głowy, których wymaga odbiór.
    Matematycznie jest to ten sam rodzaj przekształcenia. Nie ma tu drugiego
    MLP. Kolejna nieliniowość byłaby czwartą głębokością, a pomiar skoków
    dopuścił trzy warstwy przekazu, nie trzy warstwy plus klasyfikator
    o własnej głębokości.     Mapa liniowa jest najmniejszym sposobem, żeby
    ze stanu zrobić logit. Sama skoku po grafie nie dodaje.

    Czwarta mapa, obecność, też jest liniowa i też nie dokłada skoku po grafie.
    Wejściem nie jest stan jednego punktu, tylko średnia szczytu listy danej
    figury. Szerokość szczytu jest liczbą gwiazd figury w katalogu, nie więcej
    niż pięć. Jedna mapa obsługuje wszystkie 88 figur, bo pytanie przy każdej
    jest to samo: czy szczyt o jej własnej szerokości jest zwarty.

    Własna jasność węzła nie wchodzi do jego stanu na pierwszej warstwie.
    Wchodzi do wiadomości, którą ten węzeł wysyła sąsiadom. Krawędź jest
    zapisana w obie strony, więc na drugiej warstwie sąsiad odsyła stan
    złożony już z tej wiadomości. Od trzeciej warstwy logit węzła zależy
    i od własnej cechy, i od kątów na ścieżce. Tak działa przekaz bez
    dodatkowej mapy „ja do siebie”, której procedura nie wymienia.

    Wartownik kąta −1 jest zwykłą współrzędną wejścia. Zero byłoby legalnym
    kątem trójkąta zdegenerowanego, więc otoczka dostała inną liczbę.
    Zamiana −1 na uczony znacznik byłaby drugim kanałem obok tego, który
    już jest w pliku grafu.
    """

    def __init__(self) -> None:
        """Składa trzy warstwy przekazu oraz głowy figur, szumu, pola i obecności.

        Szerokości są stałe: cecha wejściowa ma 2 liczby, stan ma 64,
        głów figur jest 88. Bufor szerokości szczytu obecności nie jest wagą.
        """

        super().__init__()
        self.message_1 = MessageLayer(NODE_FEATURES, residual=False)
        self.message_2 = MessageLayer(WIDTH, residual=True)
        self.message_3 = MessageLayer(WIDTH, residual=True)
        self.figure_head = nn.Linear(WIDTH, FIGURE_COUNT)
        self.noise_head = nn.Linear(WIDTH, 1)
        self.field_head = nn.Linear(WIDTH, 1)
        # Jedna mapa na wszystkie figury. Pytanie jest to samo przy każdej:
        # czy szczyt o szerokości tej figury, ustawiony logitem tej figury,
        # tworzy zwarty szczyt. Osiemdziesiąt osiem osobnych map uczyłoby
        # osiemdziesiąt osiem odpowiedzi na to samo pytanie i dodałoby wagi,
        # których pomiar skoków nie uzasadnia. 64 wagi i jedno obciążenie
        # to cała ta głowa. Bufor szerokości nie jest wagą.
        self.presence_head = nn.Linear(WIDTH, 1)
        self.register_buffer(
            "presence_width",
            torch.full((FIGURE_COUNT,), PRESENCE_TOP, dtype=torch.long),
        )

    def assign_star_counts(self, counts: tuple[int, ...] | list[int]) -> None:
        """Ustawia szerokość szczytu obecności z liczby gwiazd w katalogu.

        Figura o dwóch gwiazdach uśrednia dwa stany, o trzech trzy, o czterech
        cztery. Od pięciu gwiazd wzwyż zostaje pięć, czyli dotychczasowy szczyt.
        Bufor jedzie w pliku wag, więc wczytana sieć pamięta szerokości bez
        ponownego czytania katalogu. Wywołanie bez katalogu zostawia same piątki.
        """

        if len(counts) != FIGURE_COUNT:
            raise ValueError(
                f"Szerokości obecności mają mieć {FIGURE_COUNT} pozycji, a mają {len(counts)}."
            )
        widths = []
        for count in counts:
            stars = int(count)
            if stars < 2:
                raise ValueError(
                    "Figura w katalogu ma mniej niż dwie gwiazdy. "
                    "Szerokości szczytu obecności nie ma z czego ustawić."
                )
            widths.append(min(stars, PRESENCE_TOP))
        device = self.presence_width.device
        self.presence_width.copy_(torch.tensor(widths, dtype=torch.long, device=device))

    def forward(
        self,
        features: Tensor,
        source: Tensor,
        target: Tensor,
        angles: Tensor,
        *,
        auxiliary: bool = True,
    ) -> HeadLogits:
        """Przepuszcza jeden kadr i zwraca logity.

        `features` ma kształt [N, 2], `source` i `target` kształt [E],
        `angles` kształt [E, 4]. N jest liczbą punktów pliku Modelu A.
        Funkcja nie przyjmuje numeru HIP, piksela ani macierzy K. Tożsamość
        gwiazdy i skala kadru nie są cechą tej sieci. K zostało zużyte
        przy budowie kierunków, zanim powstały kąty.

        Wynik to logity. Próg obecności nie jest w tej funkcji. Pula trójek
        nakłada go później, na sigmoidzie obecności, i robi to poza grafem wag.

        `auxiliary` równe False pomija mnożenie przez głowę szumu i głowę
        gwiazdy pola. Rozpoznanie zdjęcia tych liczb nie czyta. Uczenie
        zostawia wartość domyślną, więc strata nadal dostaje oba logity.
        Przy False w obiekcie wyniku stoją zera o kształcie [N]. Nie są
        logitem i nie wolno ich czytać jak odpowiedzi sieci.
        """

        if features.ndim != 2 or features.shape[1] != NODE_FEATURES:
            raise ValueError(
                f"Cechy węzła mają mieć kształt [N, 2], a mają {tuple(features.shape)}."
            )
        state = self.message_1(features, source, target, angles)
        state = self.message_2(state, source, target, angles)
        state = self.message_3(state, source, target, angles)
        figure_logits = self.figure_head(state)
        if auxiliary:
            noise = self.noise_head(state).squeeze(-1)
            field = self.field_head(state).squeeze(-1)
        else:
            noise = state.new_zeros(state.shape[0])
            field = state.new_zeros(state.shape[0])
        return HeadLogits(
            figures=figure_logits,
            noise=noise,
            field=field,
            presence=self._presence_logits(state, figure_logits),
        )

    def _presence_logits(self, state: Tensor, figure_logits: Tensor) -> Tensor:
        """Zamienia stan po trzeciej warstwie na 88 logitów obecności.

        Dla każdej figury punkty są ustawiane malejąco po logice tej figury.
        Branych jest tyle najwyższych stanów, ile mówi bufor szerokości tej
        figury. Gdy punktów na kadrze jest mniej, średnia bierze wszystkie.
        Średnia tych stanów ma z powrotem szerokość 64. Wspólna warstwa
        liniowa zamienia tę średnią na jeden logit.

        Sortowanie wybiera, które stany wchodzą do średniej, i ten wybór
        nie przenosi gradientu do logitu użytego jako klucz sortowania.
        Gradient idzie przez same stany, które zostały wybrane, oraz przez
        wagi wspólnej warstwy. Który punkt jest wierzchołkiem, uczy entropia
        węzłowa i kara listy. Ta głowa uczy się, czy tak wybrany szczyt
        wygląda jak figura obecna na kadrze.

        Pusty kadr nie ma stanu do uśrednienia. Pętla i tak nie woła sieci
        na odmowie grafu. Wywołanie z zerem punktów jest błędem wołającego,
        a nie cichym logitem zero.
        """

        if state.ndim != 2 or state.shape[1] != WIDTH:
            raise ValueError(
                f"Stan głowy obecności ma mieć kształt [N, {WIDTH}], a ma {tuple(state.shape)}."
            )
        if figure_logits.shape != (state.shape[0], FIGURE_COUNT):
            raise ValueError(
                "Logity figur przy głowie obecności mają mieć kształt "
                f"[N, {FIGURE_COUNT}], zgodny z liczbą punktów stanu."
            )
        if state.shape[0] < 1:
            raise ValueError("Głowa obecności dostała kadr bez punktów.")
        if tuple(self.presence_width.shape) != (FIGURE_COUNT,):
            raise ValueError("Bufor szerokości obecności ma mieć 88 pozycji.")
        # Stabilne sortowanie: przy równym logice wygrywa mniejszy indeks punktu,
        # czyli kolejność pliku, a nie kolejność zależna od implementacji.
        # Indeks sortowania nie niesie gradientu. Gradient idzie przez stany,
        # które ten indeks wybrał, oraz przez wagi wspólnej warstwy.
        order = torch.argsort(figure_logits, dim=0, descending=True, stable=True)
        gathered = state[order]
        available = int(gathered.shape[0])
        width = self.presence_width.to(device=state.device)
        take = torch.minimum(width, torch.full_like(width, available)).clamp(min=1)
        # Suma pierwszych `take` stanów dzielona przez ich liczbę. Przy wspólnej
        # szerokości jest to zwykła średnia szczytu. Przy różnych szerokościach
        # każda figura bierze swój prefiks, bez osobnej mapy na klasę.
        cumsum = gathered.cumsum(dim=0)
        columns = torch.arange(FIGURE_COUNT, device=state.device)
        selected = cumsum[take - 1, columns]
        mean_state = selected / take.unsqueeze(1).to(dtype=state.dtype)
        return self.presence_head(mean_state).squeeze(-1)
