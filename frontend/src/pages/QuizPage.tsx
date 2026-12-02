/**
 * Quiz pięciu schematów.
 *
 * Poprawnej nazwy nie ma w odpowiedzi startu. Wszystkie odpowiedzi idą
 * jednym żądaniem. Quiz nie odkrywa figur.
 */

import { useState } from "react";
import { Link } from "react-router-dom";

import { ApiError, gradeQuiz, startQuiz } from "../api";
import type { QuizGrade, QuizStart } from "../types";

/**Prowadzi przez pięć pytań i pokazuje liczbę trafień.*/
export function QuizPage() {
  const [quiz, setQuiz] = useState<QuizStart | null>(null);
  const [index, setIndex] = useState(0);
  const [answers, setAnswers] = useState<Record<string, string>>({});
  const [grade, setGrade] = useState<QuizGrade | null>(null);
  const [message, setMessage] = useState("");
  const [pending, setPending] = useState(false);

  async function begin() {
    setPending(true);
    setMessage("");
    setGrade(null);
    try {
      const started = await startQuiz();
      setQuiz(started);
      setIndex(0);
      setAnswers({});
    } catch (error) {
      setMessage(error instanceof ApiError ? error.message : "Quizu nie udało się rozpocząć.");
    } finally {
      setPending(false);
    }
  }

  async function finish(nextAnswers: Record<string, string>) {
    if (!quiz) {
      return;
    }
    setPending(true);
    try {
      const payload = quiz.pytania.map((question) => ({
        pytanie_id: question.pytanie_id,
        id_figury: nextAnswers[question.pytanie_id] ?? "",
      }));
      setGrade(await gradeQuiz(quiz.quiz_id, payload));
    } catch (error) {
      setMessage(error instanceof ApiError ? error.message : "Odpowiedzi nie zapisano.");
    } finally {
      setPending(false);
    }
  }

  function choose(questionId: string, figureId: string) {
    const next = { ...answers, [questionId]: figureId };
    setAnswers(next);
    if (!quiz) {
      return;
    }
    if (index < quiz.pytania.length - 1) {
      setIndex(index + 1);
      return;
    }
    void finish(next);
  }

  const question = quiz?.pytania[index];

  return (
    <>
      <p>
        <Link to="/quizy">Wróć do quizów</Link>
      </p>
      <h1>Quiz</h1>
      {!quiz && !grade ? (
        <>
          <p className="lead">Pięć schematów. Przy każdym są cztery nazwy. Wynik nie odkrywa figury.</p>
          <button className="primary" type="button" disabled={pending} onClick={() => void begin()}>
            Zacznij
          </button>
        </>
      ) : null}
      {question && !grade ? (
        <>
          <p className="hint">
            Pytanie {index + 1} z {quiz?.pytania.length}
          </p>
          <Diagram points={question.schemat.punkty} segments={question.schemat.odcinki} />
          <div className="stack">
            {question.nazwy.map((choice) => (
              <button
                key={choice.id}
                className="quiet"
                type="button"
                disabled={pending}
                onClick={() => choose(question.pytanie_id, choice.id)}
              >
                {choice.nazwa}
              </button>
            ))}
          </div>
        </>
      ) : null}
      {grade ? (
        <>
          <p className="lead">
            Trafione {grade.poprawne} z {grade.liczba_pytan}.
          </p>
          <ul className="rows">
            {grade.wyniki.map((row) => (
              <li key={row.pytanie_id}>
                <span>{row.trafione ? "Trafione" : "Inna figura"}</span>
                <span>{row.poprawna_nazwa}</span>
              </li>
            ))}
          </ul>
          <button className="primary" type="button" onClick={() => void begin()}>
            Jeszcze raz
          </button>
        </>
      ) : null}
      {message ? <p className="note">{message}</p> : null}
    </>
  );
}

/**Rysuje schemat pytania w kwadracie od 0 do 1, bez numerów i bez nazwy.*/
function Diagram({ points, segments }: { points: { x: number; y: number }[]; segments: number[][] }) {
  return (
    <svg className="diagram" viewBox="0 0 1 1" role="img" aria-label="Schemat figury">
      {segments.map((segment, index) => {
        const start = points[segment[0] ?? -1];
        const end = points[segment[1] ?? -1];
        if (!start || !end) {
          return null;
        }
        return <line key={index} x1={start.x} y1={start.y} x2={end.x} y2={end.y} />;
      })}
      {points.map((point, index) => (
        <circle key={index} cx={point.x} cy={point.y} r={0.018} />
      ))}
    </svg>
  );
}
