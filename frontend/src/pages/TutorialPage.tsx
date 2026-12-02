/**Samouczek jednej figury. Brak kroków jest stanem w przygotowaniu, nie błędem zdjęcia.*/

import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";

import { ApiError, tutorial } from "../api";
import type { Tutorial } from "../types";

/**Czyta kroki figury wskazanej w adresie.*/
export function TutorialPage() {
  const { figureId = "" } = useParams();
  const [page, setPage] = useState<Tutorial | null>(null);
  const [message, setMessage] = useState("");

  useEffect(() => {
    void tutorial(decodeURIComponent(figureId))
      .then(setPage)
      .catch((error: unknown) => {
        setMessage(error instanceof ApiError ? error.message : "Nie ma tej figury.");
      });
  }, [figureId]);

  return (
    <>
      <p>
        <Link to="/odkrycia">Wróć do odkryć</Link>
      </p>
      <h1>{page?.nazwa ?? "Samouczek"}</h1>
      {page?.w_przygotowaniu ? <p className="lead">Ten samouczek jest w przygotowaniu.</p> : null}
      {page && !page.w_przygotowaniu ? (
        <ol className="steps">
          {page.kroki.map((step) => (
            <li key={step}>{step}</li>
          ))}
        </ol>
      ) : null}
      {message ? <p className="note">{message}</p> : null}
    </>
  );
}
