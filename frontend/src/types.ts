/**Kształty odpowiedzi API. Nazwy pól są po polsku, bo taki jest kontrakt HTTP.*/

export interface Account {
  nazwa: string;
  liczba_odkryc: number;
  liczba_zadan: number;
}

export interface TaskSummary {
  zadanie_id: string;
  utworzono: string;
  stan: string;
  kod: string | null;
  komunikat: string;
  identyfikatory_figur: string[];
}

export interface TaskState {
  zadanie_id: string;
  stan: string;
  kod: string | null;
  komunikat: string;
  utworzono: string;
  szerokosc: number | null;
  wysokosc: number | null;
  przypuszczenie_zapisane: boolean;
  nakladka_pusta: boolean | null;
}

export interface OverlayPoint {
  x: number;
  y: number;
  hip: number;
  wnioskowany: boolean;
}

export interface OverlaySegment {
  indeks_a: number;
  indeks_b: number;
  przerywany: boolean;
}

export interface OverlayFigure {
  id: string;
  nazwa: string;
  punkty: OverlayPoint[];
  odcinki: OverlaySegment[];
}

export interface Attribution {
  autorzy: string;
  kultura: string;
  licencja: string;
  opis_licencji: string;
  zrodlo: string;
}

export interface Overlay {
  zadanie_id: string;
  nakladka_pusta: boolean;
  kod: string | null;
  komunikat: string;
  figury: OverlayFigure[];
}

export interface FigureDiagram {
  punkty: DiagramPoint[];
  odcinki: number[][];
}

export interface GlossaryFigure {
  id: string;
  nazwa: string;
  odkryta: boolean;
  schemat: FigureDiagram;
}

export interface Glossary {
  figury: GlossaryFigure[];
  atrybucja: Attribution;
}

export interface Tutorial {
  id: string;
  nazwa: string;
  w_przygotowaniu: boolean;
  kroki: string[];
  atrybucja: Attribution;
}

export interface DiagramPoint {
  x: number;
  y: number;
}

export interface QuizQuestion {
  pytanie_id: string;
  schemat: { punkty: DiagramPoint[]; odcinki: number[][] };
  nazwy: { id: string; nazwa: string }[];
}

export interface QuizStart {
  quiz_id: string;
  rodzaj: string;
  pytania: QuizQuestion[];
  atrybucja: Attribution;
}

export interface QuizGrade {
  quiz_id: string;
  poprawne: number;
  liczba_pytan: number;
  wyniki: { pytanie_id: string; trafione: boolean; poprawna_nazwa: string }[];
}

export interface LearningHistory {
  odkrycia: {
    id_figury: string;
    nazwa: string;
    czas: string;
    zadanie_id: string | null;
    zadanie_usuniete: boolean;
  }[];
  quizy: {
    quiz_id: string;
    rodzaj: string;
    czas: string;
    poprawne: number;
    liczba_pytan: number;
  }[];
}
