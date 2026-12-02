/**
 * Kadr na prawie całą szerokość ekranu.
 *
 * Wychodzi z wąskiej kolumny. `wave` kładzie jeden jasny pas, gdy analiza
 * jeszcze trwa. Pas zaczyna w całości na lewo od zdjęcia, jedzie w prawo,
 * aż zniknie za prawą krawędzią, i dopiero wtedy wjeżdża znowu z lewej.
 * Dzieci leżą na obrazie i służą liniom figur.
 */

import type { ReactNode } from "react";

interface PhotoFrameProps {
  src: string;
  alt: string;
  wave?: boolean;
  children?: ReactNode;
}

/**Rysuje obraz, opcjonalną falę i opcjonalną nakładkę w tym samym prostokącie.*/
export function PhotoFrame({ src, alt, wave = false, children }: PhotoFrameProps) {
  return (
    <div className="bleed">
      <div className={wave ? "frame analyzing" : "frame"}>
        <img src={src} alt={alt} />
        {children}
        {wave ? <div className="wave" aria-hidden="true" /> : null}
      </div>
    </div>
  );
}
