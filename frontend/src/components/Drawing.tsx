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

import { useState } from "react";

import type { OverlayFigure } from "../types";
import { PhotoFrame } from "./PhotoFrame";

interface DrawingProps {
  imageUrl: string;
  width: number;
  height: number;
  figures: OverlayFigure[];
}

/**Rysuje kadr. Przy włączonych gwiazdach rysuje figury wybrane polami. Przy wyłączonych zostawia samo zdjęcie.*/
export function Drawing({ imageUrl, width, height, figures }: DrawingProps) {
  const [hidden, setHidden] = useState<string[]>([]);
  const [showStars, setShowStars] = useState(true);
  const mark = Math.max(Math.min(width, height) * 0.012, 4);

  function toggleFigure(id: string, visible: boolean) {
    setHidden((current) => (visible ? current.filter((item) => item !== id) : [...current, id]));
  }

  return (
    <figure className="drawing">
      <PhotoFrame src={imageUrl} alt="Kadr nieba">
        <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Linie figur">
          {showStars
            ? figures.map((figure) => {
                const shown = !hidden.includes(figure.id);
                if (!shown) {
                  return null;
                }
                return (
                  <g key={figure.id}>
                    {figure.odcinki.map((segment, index) => {
                      const start = figure.punkty[segment.indeks_a];
                      const end = figure.punkty[segment.indeks_b];
                      if (!start || !end) {
                        return null;
                      }
                      return (
                        <line
                          key={`${figure.id}-line-${index}`}
                          x1={start.x}
                          y1={start.y}
                          x2={end.x}
                          y2={end.y}
                          strokeDasharray={segment.przerywany ? "7 5" : undefined}
                        />
                      );
                    })}
                    {figure.punkty.map((point, index) => {
                      if (point.wnioskowany) {
                        return (
                          <rect
                            key={`${figure.id}-point-${index}`}
                            x={point.x - mark}
                            y={point.y - mark}
                            width={mark * 2}
                            height={mark * 2}
                          />
                        );
                      }
                      return <circle key={`${figure.id}-point-${index}`} cx={point.x} cy={point.y} r={mark} />;
                    })}
                  </g>
                );
              })
            : null}
        </svg>
      </PhotoFrame>
      {figures.length > 0 ? (
        <ul className="rows choices">
          {figures.map((figure) => (
            <li key={figure.id}>
              <label className="check">
                <input
                  type="checkbox"
                  checked={!hidden.includes(figure.id)}
                  onChange={(event) => toggleFigure(figure.id, event.target.checked)}
                />
                {figure.nazwa}
              </label>
            </li>
          ))}
        </ul>
      ) : null}
      <label className="check">
        <input type="checkbox" checked={showStars} onChange={(event) => setShowStars(event.target.checked)} />
        Gwiazdy na zdjęciu
      </label>
      <div className="legend">
        <p>
          <span className="swatch circle" aria-hidden="true" />
          punkt zmierzony na zdjęciu
        </p>
        <p>
          <span className="swatch square" aria-hidden="true" />
          punkt dorysowany z katalogu
        </p>
      </div>
    </figure>
  );
}
