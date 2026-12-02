/**
 * Wszystkie figury katalogu, ze schematem i nazwą.
 *
 * Odkryte stoją przed nieodkrytymi. W każdej grupie nazwy są alfabetycznie
 * po polsku. Stuknięcie otwiera samouczek. Czytanie nie zmienia odkryć
 * i nie prowadzi do zdjęcia. Zdjęcia zostają w galerii na Niebo.
 */

import { useEffect, useState } from "react";
import { Link } from "react-router-dom";

import { ApiError, glossary } from "../api";
import type { Glossary, GlossaryFigure } from "../types";

/**Pokazuje 88 figur albo zdanie, że glosariusza nie odczytano.*/
export function DiscoveriesPage() {
  const [page, setPage] = useState<Glossary | null>(null);
  const [message, setMessage] = useState("");

  useEffect(() => {
    void glossary()
      .then(setPage)
      .catch((error: unknown) => {
        setMessage(error instanceof ApiError ? error.message : "Figur nie odczytano.");
      });
  }, []);

  const figures = sortFigures(page?.figury ?? []);

  return (
    <>
      <h1>Odkrycia</h1>
      <p className="lead">Osiemdziesiąt osiem figur. Odkryte są jasne i stoją wyżej.</p>
      {!page && !message ? <p>Czytam figury.</p> : null}
      <ul className="catalog">
        {figures.map((figure) => (
          <li key={figure.id}>
            <Link to={`/odkrycia/${encodeURIComponent(figure.id)}`}>
              <Shape figure={figure} />
              <span className={figure.odkryta ? undefined : "dim-name"}>{figure.nazwa}</span>
            </Link>
          </li>
        ))}
      </ul>
      {message ? <p className="note">{message}</p> : null}
    </>
  );
}

/**Układa odkryte przed nieodkrytymi, a w grupie porównuje nazwy po polsku.*/
function sortFigures(figures: GlossaryFigure[]): GlossaryFigure[] {
  return [...figures].sort((left, right) => {
    if (left.odkryta !== right.odkryta) {
      return left.odkryta ? -1 : 1;
    }
    return left.nazwa.localeCompare(right.nazwa, "pl");
  });
}

/**Rysuje schemat w kwadracie od 0 do 1. Nieodkryta figura jest przygaszona.*/
function Shape({ figure }: { figure: GlossaryFigure }) {
  return (
    <svg
      className={figure.odkryta ? "diagram" : "diagram dim"}
      viewBox="0 0 1 1"
      aria-hidden="true"
    >
      {figure.schemat.odcinki.map((segment, index) => {
        const start = figure.schemat.punkty[segment[0] ?? -1];
        const end = figure.schemat.punkty[segment[1] ?? -1];
        if (!start || !end) {
          return null;
        }
        return <line key={`${figure.id}-line-${index}`} x1={start.x} y1={start.y} x2={end.x} y2={end.y} />;
      })}
      {figure.schemat.punkty.map((point, index) => (
        <circle key={`${figure.id}-point-${index}`} cx={point.x} cy={point.y} r={0.035} />
      ))}
    </svg>
  );
}
