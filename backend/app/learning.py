"""Glosariusz, samouczek, quiz katalogowy i historia nauki.

Quiz nie tworzy odkryć. Samouczek nie woła rozpoznawania. Glosariusz
nie trzyma 88 wierszy na puste konto: przy odczycie składa nazwy z katalogu
i odkrycia z bazy.
"""

from __future__ import annotations

import json
import random
import uuid
from urllib.parse import unquote

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.catalog import ATTRIBUTION, figure_by_id, figure_diagram, figures, tutorial_steps
from app.clock import now, time_json
from app.constants import QUIZ_KIND_CATALOG, QUIZ_LENGTH
from app.files import reject
from app.models import Account, Discovery, Quiz, QuizQuestion
from app.security import new_id


def glossary(db: Session, account: Account) -> dict:
    """Zwraca 88 figur, znacznik odkrycia i schemat do narysowania.

    Kolejność jest kolejnością katalogu, nie alfabetem. Strona układa
    odkryte przed nieodkrytymi. Nowe konto ma same fałsze przy `odkryta`.
    Nazwa jest widoczna także wtedy, gdy figura nie jest odkryta.

    `schemat` jest tym samym rzutem co pytanie quizu: `punkty` mają `x` i `y`
    w kwadracie od 0 do 1, `odcinki` są parami pozycji na tej liście.
    Nie ma numeru HIP ani znacznika linii przerywanej. Schemat nie pochodzi
    ze zdjęcia ucznia.
    """

    discovered = set(
        db.scalars(select(Discovery.figure_id).where(Discovery.account_id == account.id))
    )
    return {
        "figury": [
            {
                "id": figure.identifier,
                "nazwa": figure.name,
                "odkryta": figure.identifier in discovered,
                "schemat": figure_diagram(figure),
            }
            for figure in figures()
        ],
        "atrybucja": ATTRIBUTION,
    }


def tutorial(identifier: str) -> dict:
    """Zwraca kroki jednej figury albo stan „w przygotowaniu”.

    Nieznany identyfikator daje `NOT_FOUND`. Pusta lista kroków nie jest
    błędem zdjęcia: `w_przygotowaniu` jest prawdą, a `kroki` są puste.
    Samouczek figury nieodkrytej jest zwracany tak samo jak odkrytej.
    """

    key = unquote(identifier)
    figure = figure_by_id(key)
    if figure is None:
        raise reject(404, "NOT_FOUND")
    steps = tutorial_steps(key)
    return {
        "id": figure.identifier,
        "nazwa": figure.name,
        "w_przygotowaniu": len(steps) == 0,
        "kroki": list(steps),
        "atrybucja": ATTRIBUTION,
    }


def _four_names(correct_id: str, generator: random.Random) -> list[dict]:
    """Losuje poprawną nazwę i trzy inne, potem miesza kolejność.

    Każdy element ma `id` i `nazwa`. Z samego układu listy nie wynika,
    która pozycja jest poprawna. Identyfikator poprawnej figury jest
    jednym z czterech, bo uczeń musi go odesłać jako swoją odpowiedź.
    """

    others = [figure for figure in figures() if figure.identifier != correct_id]
    picked = generator.sample(others, 3)
    correct = figure_by_id(correct_id)
    assert correct is not None
    choices = [
        {"id": correct.identifier, "nazwa": correct.name},
        *[{"id": figure.identifier, "nazwa": figure.name} for figure in picked],
    ]
    generator.shuffle(choices)
    return choices


def start_quiz(db: Session, account: Account, generator: random.Random | None = None) -> dict:
    """Tworzy quiz o pięciu schematach i zwraca pytania bez pola poprawnej odpowiedzi.

    Schemat jest rzutem wierzchołków. Cztery nazwy są pomieszane. W bazie
    zostaje `correct_figure_id`, którego w tej odpowiedzi nie ma. Quiz nie
    zmienia odkryć.
    """

    picker = generator or random.SystemRandom()
    chosen = picker.sample(list(figures()), QUIZ_LENGTH)
    quiz = Quiz(
        id=new_id(),
        account_id=account.id,
        kind=QUIZ_KIND_CATALOG,
        created_at=now(),
        finished_at=None,
        correct_count=None,
        question_count=QUIZ_LENGTH,
    )
    db.add(quiz)
    questions_json = []
    for position, figure in enumerate(chosen):
        choices = _four_names(figure.identifier, picker)
        diagram = figure_diagram(figure)
        question = QuizQuestion(
            id=new_id(),
            quiz_id=quiz.id,
            position=position,
            correct_figure_id=figure.identifier,
            choices_json=json.dumps(choices, ensure_ascii=False),
            diagram_json=json.dumps(diagram, ensure_ascii=False),
        )
        db.add(question)
        questions_json.append(
            {"pytanie_id": str(question.id), "schemat": diagram, "nazwy": choices}
        )
    db.commit()
    return {
        "quiz_id": str(quiz.id),
        "rodzaj": quiz.kind,
        "pytania": questions_json,
        "atrybucja": ATTRIBUTION,
    }


def grade_quiz(db: Session, account: Account, quiz_id: uuid.UUID, answers: list[dict]) -> dict:
    """Liczy punkty i zamyka quiz. Nie zmienia odkryć.

    Trzeba przysłać dokładnie jedną odpowiedź na każde pytanie tego quizu.
    Identyfikator spoza czterech nazw pytania jest odmową. Drugie wysłanie
    dostaje `QUIZ_ZAKONCZONY`. Cudzy albo nieznany quiz dostaje `NOT_FOUND`,
    bez treści pytań. Punkt jest przyznawany za wskazanie figury równej
    `correct_figure_id`.
    """

    quiz = db.get(Quiz, quiz_id)
    if quiz is None or quiz.account_id != account.id:
        raise reject(404, "NOT_FOUND")
    if quiz.finished_at is not None:
        raise reject(409, "QUIZ_ZAKONCZONY")
    expected = {question.id: question for question in quiz.questions}
    if len(answers) != len(expected):
        raise reject(400, "NIEPELNE_ODPOWIEDZI")
    seen: set[uuid.UUID] = set()
    correct_count = 0
    graded = []
    for answer in answers:
        try:
            question_id = uuid.UUID(str(answer.get("pytanie_id")))
        except (ValueError, AttributeError) as error:
            raise reject(400, "NIEPELNE_ODPOWIEDZI") from error
        if question_id in seen or question_id not in expected:
            raise reject(400, "NIEPELNE_ODPOWIEDZI")
        seen.add(question_id)
        question = expected[question_id]
        choices = json.loads(question.choices_json)
        allowed = {choice["id"] for choice in choices}
        selected = str(answer.get("id_figury", ""))
        if selected not in allowed:
            raise reject(400, "ODPOWIEDZ_POZA_PYTANIEM")
        hit = selected == question.correct_figure_id
        if hit:
            correct_count += 1
        figure = figure_by_id(question.correct_figure_id)
        graded.append(
            {
                "pytanie_id": str(question.id),
                "trafione": hit,
                "poprawna_nazwa": figure.name if figure else "",
            }
        )
    quiz.correct_count = correct_count
    quiz.finished_at = now()
    db.commit()
    return {
        "quiz_id": str(quiz.id),
        "poprawne": correct_count,
        "liczba_pytan": quiz.question_count,
        "wyniki": graded,
    }


def learning_history(db: Session, account: Account) -> dict:
    """Zwraca odkrycia i zakończone quizy tego konta, od najnowszych.

    Odkrycie po usuniętym zdjęciu ma puste `zadanie_id` i `zadanie_usuniete`
    równe prawdzie. Quiz bez wysłanych odpowiedzi nie wchodzi na listę.
    Czytanie tej listy nie zmienia odkryć.
    """

    discoveries = list(
        db.scalars(
            select(Discovery).where(Discovery.account_id == account.id).order_by(Discovery.occurred_at.desc())
        )
    )
    quizzes = list(
        db.scalars(
            select(Quiz)
            .where(Quiz.account_id == account.id, Quiz.finished_at.is_not(None))
            .order_by(Quiz.finished_at.desc())
        )
    )
    return {
        "odkrycia": [
            {
                "id_figury": row.figure_id,
                "nazwa": figure_by_id(row.figure_id).name if figure_by_id(row.figure_id) else row.figure_id,
                "czas": time_json(row.occurred_at),
                "zadanie_id": str(row.task_id) if row.task_id else None,
                "zadanie_usuniete": row.task_deleted,
            }
            for row in discoveries
        ],
        "quizy": [
            {
                "quiz_id": str(row.id),
                "rodzaj": row.kind,
                "czas": time_json(row.finished_at),
                "poprawne": row.correct_count,
                "liczba_pytan": row.question_count,
            }
            for row in quizzes
        ],
    }
