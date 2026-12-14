"""Trzy warstwy przekazu wiadomości i liniowe głowy modelu B."""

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
    """Logity jednego kadru, jeszcze przed sigmoidem."""

    figures: Tensor
    noise: Tensor
    field: Tensor
    presence: Tensor


class MessageLayer(nn.Module):
    """Jedna warstwa: MLP na (stan sąsiada, kąty), potem suma na celu."""

    def __init__(self, state_width: int, *, residual: bool) -> None:
        """Buduje dwie mapy liniowe wiadomości i zapamiętuje, czy stan się dodaje."""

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
        """Liczy nowy stan każdego węzła."""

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
    """Sieć kadru: trzy przekazy, trzy głowy punktowe i jedna głowa obecności."""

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
        """Ustawia szerokość szczytu obecności z liczby gwiazd w katalogu."""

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
        """Przepuszcza jeden kadr i zwraca logity."""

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
        """Zamienia stan po trzeciej warstwie na 88 logitów obecności."""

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
