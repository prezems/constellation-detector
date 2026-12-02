/**
 * Szkło na dolnym pasku.
 *
 * Pod spodem jest zwykłe półprzezroczyste tło. Safari i Firefox nie pokazują
 * załamania z biblioteki, a układ nie może od tego zależeć. Szkło jest
 * tylko na pasku, nie na kadrze zdjęcia i nie na całym ekranie.
 */

import type { ReactNode } from "react";
import LiquidGlass from "liquid-glass-react";

/**Owija treść szkłem z małym przesunięciem, żeby napis dało się czytać.*/
export function Glass({
  children,
  className,
  cornerRadius = 0,
}: {
  children: ReactNode;
  className?: string;
  cornerRadius?: number;
}) {
  return (
    <div className={`glass ${className ?? ""}`}>
      <LiquidGlass
        displacementScale={24}
        blurAmount={0.06}
        saturation={120}
        aberrationIntensity={0.6}
        elasticity={0.08}
        cornerRadius={cornerRadius}
        padding="0"
        mode="standard"
      >
        {children}
      </LiquidGlass>
    </div>
  );
}
