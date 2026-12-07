/**
 * Rysunek figur na kadrze.
 *
 * Obraz i SVG mają ten sam prostokąt. Linia ma co najmniej 2 px CSS dzięki
 * `non-scaling-stroke`. Punkt zmierzony jest pełnym kołem. Punkt dorysowany
 * jest kwadratem bez wypełnienia. Numeru HIP na rysunku nie ma.
 *
 * Pole „Gwiazdy na zdjęciu” jest domyślnie włączone. Wyłączenie chowa
 * cały rysunek wszystkich figur: linie, linie przerywane, kwadraty i koła.
 * Włączenie przywraca figury według ich własnych pól. Wyłączenie gwiazd
 * tych pól nie kasuje. Własne pole figury, gdy gwiazdy są włączone, chowa
 * albo pokazuje tylko tę figurę w całości: linie, linię przerywaną, kwadraty
 * i koła zmierzone. Gwiazda zapisana w dwóch figurach znika tylko z tej,
 * której pole jest wyłączone.
 */

import type { OverlayFigure } from "../types";
import { PhotoFrame } from "./PhotoFrame";

const FIGURE_COLORS = ["var(--ink)", "#e2b657", "#7eb6d9"];

function colorFor(index: number): string {
  return FIGURE_COLORS[index] ?? "var(--ink)";
}

interface DrawingProps {
  imageUrl: string;
  width: number;
  height: number;
  figures: OverlayFigure[];
}

/**Rysuje kadr. Przy włączonych gwiazdach rysuje figury wybrane polami. Przy wyłączonych zostawia samo zdjęcie.*/
export function Drawing({ imageUrl, width, height, figures }: DrawingProps) {
  const mark = Math.max(Math.min(width, height) * 0.012, 4);

  return (
    <figure className="drawing">
      <PhotoFrame src={imageUrl} alt="Kadr nieba">
        <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Linie figur">
          {figures.map((figure, figureIndex) => (
            <g key={figure.id} style={{ color: colorFor(figureIndex) }}>
              {figure.punkty.map((point, index) => (
                <circle
                  key={`${figure.id}-point-${index}`}
                  cx={point.x}
                  cy={point.y}
                  r={mark}
                  fill="currentColor"
                />
              ))}
            </g>
          ))}
        </svg>
      </PhotoFrame>
      {figures.length > 0 ? (
        <ul className="rows">
          {figures.map((figure, figureIndex) => (
            <li key={figure.id} style={{ color: colorFor(figureIndex) }}>
              {figure.nazwa}
            </li>
          ))}
        </ul>
      ) : null}
    </figure>
  );
}
