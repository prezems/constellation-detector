/**Kształty odpowiedzi API. Nazwy pól są po polsku, bo taki jest kontrakt HTTP.*/

export interface TaskState {
  zadanie_id: string;
  stan: string;
  kod: string | null;
  komunikat: string;
  utworzono: string;
  szerokosc: number | null;
  wysokosc: number | null;
  nakladka_pusta: boolean | null;
}

export interface OverlayPoint {
  x: number;
  y: number;
}

export interface OverlayFigure {
  id: string;
  nazwa: string;
  punkty: OverlayPoint[];
}

export interface Overlay {
  zadanie_id: string;
  nakladka_pusta: boolean;
  kod: string | null;
  komunikat: string;
  figury: OverlayFigure[];
}
