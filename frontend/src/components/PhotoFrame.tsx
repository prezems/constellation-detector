 * Kadr na prawie całą szerokość ekranu.

import type { ReactNode } from "react";

interface PhotoFrameProps {
  src: string;
  alt: string;
  children?: ReactNode;
}

/**Rysuje obraz, opcjonalną falę i opcjonalną nakładkę w tym samym prostokącie.*/
export function PhotoFrame({ src, alt, children }: PhotoFrameProps) {
  return (
    <div className="bleed">
      <div className="frame">
        <img src={src} alt={alt} />
        {children}
      </div>
    </div>
  );
}
