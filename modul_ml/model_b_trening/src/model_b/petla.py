"""Pętla ucząca: epoki na kadrach z grafem, zapis ostatniej epoki."""

from dataclasses import dataclass
from pathlib import Path
import json
import random

import torch

from model_b.konfiguracja import TrainingConfig, load_training_config
from model_b.loader import FrameSample, figure_ids_from_catalog, load_directory
from model_b.siec import ModelB
from model_b.strata import batch_loss


# Format pliku wag. Stoi tutaj, a nie w sieci, bo sam obiekt ModelB da się
# zbudować bez zapisu. Zapis jest zdarzeniem pętli. Wersja 3 niesie głowę
# obecności z szerokością szczytu zależną od liczby gwiazd, cztery progi
# klas 2, 3, 4 i 5 oraz listy krótkich figur. Wersja 2 tego nie ma i do
# tej sieci nie pasuje.
WEIGHT_FORMAT = "model_b_wagi 3"


@dataclass(frozen=True)
class TrainResult:
    """Ścieżki zapisu i numer ostatniej epoki."""

    checkpoint: Path
    sidecar: Path
    epochs: int
    chosen_epoch: int


def train(config_path: Path | str) -> TrainResult:
    """Uczy wagi i zapisuje ostatnią epokę."""

    config = load_training_config(config_path)
    _require_device(config)
    if not config.frames_dir.is_dir():
        raise ValueError(
            f"Nie ma katalogu kadrów {config.frames_dir}. "
            "Zestaw uczący tworzy generator. Ten moduł kadrów nie generuje."
        )
    figure_ids = figure_ids_from_catalog(config.catalog)
    frames = load_directory(config.frames_dir, figure_ids)
    learn = tuple(frame for frame in frames if not frame.refusal)
    if not learn:
        raise ValueError("Nie został żaden kadr uczący z grafem.")
    device = torch.device(config.device)
    # Ziarno wag początkowych. Osobne od ziarna kolejności kadrów.
    torch.manual_seed(config.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config.seed)
    model = ModelB().to(device)
    # weight_decay=0 jest celowe. Domyślne zero biblioteki wyglądałoby jak
    # brak decyzji. Wygaszanie ciągnie logity do zera.
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.learning_rate, weight_decay=0.0
    )
    config.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = config.output_dir / "wagi.pt"
    sidecar = config.output_dir / "wagi.json"
    last_loss = 0.0
    for epoch in range(1, config.epochs + 1):
        last_loss = run_epoch(
            model,
            learn,
            optimizer,
            config.batch_size,
            device,
            config.seed + epoch,
        )
        print(
            f"epoka {epoch}/{config.epochs} strata {last_loss:.6f}",
            flush=True,
        )
        _dump(
            model,
            {"identyfikatory": list(figure_ids), "epoka": epoch},
            checkpoint,
            sidecar,
        )
    return TrainResult(
        checkpoint=checkpoint,
        sidecar=sidecar,
        epochs=config.epochs,
        chosen_epoch=config.epochs,
    )


def run_epoch(
    model: ModelB,
    frames: tuple[FrameSample, ...] | list[FrameSample],
    optimizer: torch.optim.Optimizer,
    batch_size: int,
    device: torch.device,
    seed: int,
) -> float:
    """Jedno przejście po kadrach uczących. Zwraca stratę złożoną po węzłach."""

    if batch_size < 1:
        raise ValueError("Rozmiar wsadu musi być dodatni.")
    pending = list(frames)
    if not pending:
        raise ValueError("Epoka nie ma kadrów uczących.")
    for frame in pending:
        if frame.refusal:
            raise ValueError(
                f"Kadr {frame.name} nie należy do epoki uczącej. "
                "Odmowa grafu zostaje poza krokiem Adama."
            )
    order = list(range(len(pending)))
    random.Random(seed).shuffle(order)
    model.train()
    total_node_terms = 0.0
    total_nodes = 0
    for start in range(0, len(order), batch_size):
        batch = [pending[index] for index in order[start : start + batch_size]]
        optimizer.zero_grad(set_to_none=True)
        loss, nodes = batch_loss(model, batch, device)
        if not bool(torch.isfinite(loss).all()):
            raise ValueError("Strata wsadu nie jest skończona. Krok optymalizatora nie został wykonany.")
        loss.backward()
        optimizer.step()
        total_node_terms += float(loss.detach()) * nodes
        total_nodes += nodes
    if total_nodes < 1:
        raise ValueError("Epoka nie policzyła żadnego węzła.")
    return total_node_terms / total_nodes


def load_checkpoint(path: Path | str, device: str = "cpu") -> tuple[ModelB, dict]:
    """Wczytuje wagi zapisane przez tę pętlę i zostawia sieć w trybie ewaluacji."""

    payload = torch.load(Path(path), map_location=device, weights_only=False)
    if not isinstance(payload, dict) or payload.get("format") != WEIGHT_FORMAT:
        raise ValueError(f"Plik wag nie jest w formacie {WEIGHT_FORMAT}.")
    model = ModelB()
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    return model, payload["opis"]


def _require_device(config: TrainingConfig) -> None:
    """Odmawia CUDA, gdy ta instalacja PyTorcha jej nie widzi."""

    if config.device == "cuda" and not torch.cuda.is_available():
        raise ValueError(
            "Konfiguracja żąda cuda, a ta instalacja PyTorcha nie widzi karty. "
            "Przebieg nie schodzi cicho na CPU."
        )


def _dump(model: ModelB, opis: dict, checkpoint: Path, sidecar: Path) -> tuple[Path, Path]:
    """Zapisuje ten sam opis do torch i do JSON."""

    torch.save(
        {
            "format": WEIGHT_FORMAT,
            "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "opis": opis,
        },
        checkpoint,
    )
    sidecar.write_text(
        json.dumps(opis, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return checkpoint, sidecar
