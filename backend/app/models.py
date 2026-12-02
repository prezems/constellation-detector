"""Tabele stanu ucznia: konto, sesja, zadanie, odkrycie i quiz.

Każda klasa jest jedną tabelą. Kolumna po kolumnie jest opisana w
`baza/model_danych.md`. Bajty zdjęcia nie są kolumną. Leżą na dysku
pod ścieżką z `Task.logical_path`.
"""

from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Wspólna metadana, z której `create_all` tworzy tabele przy starcie."""


class Account(Base):
    """Jedno konto ucznia.

    `name` jest napisem wpisanym przy rejestracji. `normalized_name`
    jest tym samym napisem po `casefold` i służy do unikalności bez względu
    na wielkość liter. `password_hash` jest skrótem bcrypt, nigdy hasłem.
    `account_purpose_confirmed` jest prawdą tylko wtedy, gdy rejestracja
    przysłała potwierdzenie zapoznania się z zasadami.
    """

    __tablename__ = "account"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True)
    name: Mapped[str] = mapped_column(String(32), nullable=False)
    normalized_name: Mapped[str] = mapped_column(String(32), nullable=False, unique=True)
    password_hash: Mapped[str] = mapped_column(Text, nullable=False)
    account_purpose_confirmed: Mapped[bool] = mapped_column(Boolean, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    sessions: Mapped[list[UserSession]] = relationship(
        back_populates="account", cascade="all, delete-orphan"
    )
    tasks: Mapped[list[Task]] = relationship(back_populates="account", cascade="all, delete-orphan")
    discoveries: Mapped[list[Discovery]] = relationship(
        back_populates="account", cascade="all, delete-orphan"
    )
    quizzes: Mapped[list[Quiz]] = relationship(back_populates="account", cascade="all, delete-orphan")


class UserSession(Base):
    """Jedno wejście na konto.

    Identyfikator wiersza jest wartością ciasteczka `cd_sesja`. Nie jest
    hasłem ani jego skrótem. `idle_expires_at` przesuwa się przy każdym
    żądaniu. `absolute_expires_at` jest liczone od `created_at` i nie przesuwa się.
    """

    __tablename__ = "user_session"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True)
    account_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("account.id", ondelete="CASCADE"), nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    last_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    idle_expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    absolute_expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    account: Mapped[Account] = relationship(back_populates="sessions")


class Task(Base):
    """Jedno przyjęte zdjęcie i jego analiza.

    `state` jest jednym z: W_KOLEJCE, W_TOKU, ZAKONCZONE, NIEPOWODZENIE.
    Pusta nakładka jest stanem ZAKONCZONE, a powód leży w `code`.
    `correlation_id` jest identyfikatorem od przeglądarki i nie jest nazwą pliku.
    `logical_path` ma postać users/{id konta}/zdjecie/{nazwa pliku}.
    `has_image` jest prawdą, gdy na dysku leży kadr JPEG do rysowania.
    `attempt_count` liczy wejścia w W_TOKU. `started_at` jest czasem ostatniego wejścia.
    """

    __tablename__ = "task"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True)
    account_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("account.id", ondelete="CASCADE"), nullable=False
    )
    state: Mapped[str] = mapped_column(String(16), nullable=False)
    code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    correlation_id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    logical_path: Mapped[str] = mapped_column(Text, nullable=False)
    width: Mapped[int | None] = mapped_column(Integer, nullable=True)
    height: Mapped[int | None] = mapped_column(Integer, nullable=True)
    overlay_empty: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    has_image: Mapped[bool] = mapped_column(Boolean, nullable=False)
    attempt_count: Mapped[int] = mapped_column(Integer, nullable=False)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    account: Mapped[Account] = relationship(back_populates="tasks")
    guess: Mapped[Guess | None] = relationship(
        back_populates="task", cascade="all, delete-orphan", uselist=False
    )
    figures: Mapped[list[ResultFigure]] = relationship(
        back_populates="task",
        cascade="all, delete-orphan",
        order_by="ResultFigure.position",
    )


class Guess(Base):
    """Jednorazowy wybór figur złożony przed pokazaniem linii.

    `explicitly_empty` jest prawdą, gdy uczeń wybrał brak rozpoznania.
    Wtedy tabela `guess_figure` nie ma wierszy tego zadania.
    Drugi zapis nie powstaje: trasa odmawia, zamiast podmieniać wiersz.
    """

    __tablename__ = "guess"

    task_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("task.id", ondelete="CASCADE"), primary_key=True
    )
    explicitly_empty: Mapped[bool] = mapped_column(Boolean, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    task: Mapped[Task] = relationship(back_populates="guess")
    figures: Mapped[list[GuessFigure]] = relationship(
        back_populates="guess", cascade="all, delete-orphan"
    )


class GuessFigure(Base):
    """Jedna figura wskazana w przypuszczeniu. Para z zadaniem jest unikalna."""

    __tablename__ = "guess_figure"

    task_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("guess.task_id", ondelete="CASCADE"),
        primary_key=True,
    )
    figure_id: Mapped[str] = mapped_column(Text, primary_key=True)

    guess: Mapped[Guess] = relationship(back_populates="figures")


class ResultFigure(Base):
    """Jedna figura narysowana na zadaniu.

    `identifier` ma postać `CON western Ori`. `name` jest podpisem
    z katalogu, na przykład Orion. `position` jest kolejnością, w której
    moduł rozpoznawania oddał figury, licząc od zera.
    """

    __tablename__ = "result_figure"
    __table_args__ = (UniqueConstraint("task_id", "position"),)

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True)
    task_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("task.id", ondelete="CASCADE"), nullable=False
    )
    identifier: Mapped[str] = mapped_column(Text, nullable=False)
    name: Mapped[str] = mapped_column(Text, nullable=False)
    position: Mapped[int] = mapped_column(Integer, nullable=False)

    task: Mapped[Task] = relationship(back_populates="figures")
    points: Mapped[list[ResultPoint]] = relationship(
        back_populates="figure",
        cascade="all, delete-orphan",
        order_by="ResultPoint.position",
    )
    segments: Mapped[list[ResultSegment]] = relationship(
        back_populates="figure", cascade="all, delete-orphan"
    )


class ResultPoint(Base):
    """Jeden wierzchołek figury w pikselach kadru do rysowania.

    `x` rośnie w prawo, `y` w dół, początek jest w lewym górnym rogu.
    `hip` jest numerem gwiazdy w katalogu Hipparcosa. `inferred` jest
    prawdą, gdy piksel pochodzi z katalogu, a nie z detekcji na zdjęciu.
    `detection_index` jest numerem wiersza detekcji albo pusty, gdy punkt
    jest wnioskowany. Ten numer nie jest wysyłany do przeglądarki.
    """

    __tablename__ = "result_point"
    __table_args__ = (UniqueConstraint("figure_id", "position"),)

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True)
    figure_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("result_figure.id", ondelete="CASCADE"), nullable=False
    )
    position: Mapped[int] = mapped_column(Integer, nullable=False)
    x: Mapped[float] = mapped_column(Float, nullable=False)
    y: Mapped[float] = mapped_column(Float, nullable=False)
    hip: Mapped[int] = mapped_column(Integer, nullable=False)
    inferred: Mapped[bool] = mapped_column(Boolean, nullable=False)
    detection_index: Mapped[int | None] = mapped_column(Integer, nullable=True)

    figure: Mapped[ResultFigure] = relationship(back_populates="points")


class ResultSegment(Base):
    """Jeden odcinek łamanej.

    `index_a` i `index_b` są pozycjami w punktach tej samej figury, od zera.
    Nie są numerami Hipparcosa. `dashed` jest prawdą, gdy choć jeden
    koniec jest punktem wnioskowanym.
    """

    __tablename__ = "result_segment"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True)
    figure_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("result_figure.id", ondelete="CASCADE"), nullable=False
    )
    index_a: Mapped[int] = mapped_column(Integer, nullable=False)
    index_b: Mapped[int] = mapped_column(Integer, nullable=False)
    dashed: Mapped[bool] = mapped_column(Boolean, nullable=False)

    figure: Mapped[ResultFigure] = relationship(back_populates="segments")


class Discovery(Base):
    """Figura trafiona przypuszczeniem i narysowana na zdjęciu tego konta.

    Klucz jest parą konta i figury, więc druga trafiona analiza nie dodaje
    drugiego wiersza i nie cofa pierwszego. `task_id` wskazuje analizę,
    która odkryła figurę. Po usunięciu zdjęcia pole jest puste, a
    `task_deleted` jest prawdą. Usunięcie konta kasuje wiersz razem z kontem.
    """

    __tablename__ = "discovery"

    account_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("account.id", ondelete="CASCADE"), primary_key=True
    )
    figure_id: Mapped[str] = mapped_column(Text, primary_key=True)
    task_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("task.id", ondelete="SET NULL"), nullable=True
    )
    task_deleted: Mapped[bool] = mapped_column(Boolean, nullable=False)
    occurred_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    account: Mapped[Account] = relationship(back_populates="discoveries")


class Quiz(Base):
    """Jedno podejście do quizu katalogowego.

    `kind` w tej wersji ma wartość `katalogowy`. `finished_at` i `correct_count`
    są puste, dopóki uczeń nie wyśle odpowiedzi. Quiz nie tworzy wierszy
    w `discovery`.
    """

    __tablename__ = "quiz"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True)
    account_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("account.id", ondelete="CASCADE"), nullable=False
    )
    kind: Mapped[str] = mapped_column(String(32), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    correct_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    question_count: Mapped[int] = mapped_column(Integer, nullable=False)

    account: Mapped[Account] = relationship(back_populates="quizzes")
    questions: Mapped[list[QuizQuestion]] = relationship(
        back_populates="quiz",
        cascade="all, delete-orphan",
        order_by="QuizQuestion.position",
    )


class QuizQuestion(Base):
    """Jedno pytanie quizu. Poprawny identyfikator zostaje w bazie.

    `choices_json` jest listą czterech obiektów z polami `id` i `nazwa`.
    `diagram_json` jest obiektem z polami `punkty` i `odcinki`. Żadne z tych
    pól nie nazywa poprawnej odpowiedzi. `correct_figure_id` nie wchodzi
    do odpowiedzi rozpoczęcia quizu.
    """

    __tablename__ = "quiz_question"
    __table_args__ = (UniqueConstraint("quiz_id", "position"),)

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True)
    quiz_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("quiz.id", ondelete="CASCADE"), nullable=False
    )
    position: Mapped[int] = mapped_column(Integer, nullable=False)
    correct_figure_id: Mapped[str] = mapped_column(Text, nullable=False)
    choices_json: Mapped[str] = mapped_column(Text, nullable=False)
    diagram_json: Mapped[str] = mapped_column(Text, nullable=False)

    quiz: Mapped[Quiz] = relationship(back_populates="questions")
