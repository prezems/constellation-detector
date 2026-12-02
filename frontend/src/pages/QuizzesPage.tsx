/**
 * Zakończone quizy tego konta i start nowego.
 *
 * „Zacznij quiz” otwiera `/quiz`. Lista niżej pokazuje tylko quizy,
 * które już mają wynik. Czytanie nie zmienia odkryć i nie otwiera pytań ponownie.
 */

import { useEffect, useState } from "react";
import { Link } from "react-router-dom";

import { ApiError, learningHistory } from "../api";
import type { LearningHistory } from "../types";

/**Pokazuje start quizu oraz trafienia i czas albo zdanie, że quizu jeszcze nie było.*/
export function QuizzesPage() {
  const [rows, setRows] = useState<LearningHistory["quizy"] | null>(null);
  const [message, setMessage] = useState("");

  useEffect(() => {
    void learningHistory()
      .then((history) => setRows(history.quizy))
      .catch((error: unknown) => {
        setMessage(error instanceof ApiError ? error.message : "Quizów nie odczytano.");
      });
  }, []);

  return (
    <>
      <h1>Quizy</h1>
      <Link className="primary link" to="/quiz">
        Zacznij quiz
      </Link>
      {rows && rows.length === 0 ? <p>Nie ma zakończonego quizu.</p> : null}
      <ul className="rows">
        {(rows ?? []).map((row) => (
          <li key={row.quiz_id}>
            <span>
              {row.poprawne} z {row.liczba_pytan}
            </span>
            <time dateTime={row.czas}>{row.czas.slice(0, 16).replace("T", " ")}</time>
          </li>
        ))}
      </ul>
      {message ? <p className="note">{message}</p> : null}
    </>
  );
}

