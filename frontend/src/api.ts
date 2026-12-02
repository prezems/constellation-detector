/**
 * Rozmowa przeglądarki z API pod tym samym adresem.
 *
 * Ciasteczko sesji jest HttpOnly, więc ten moduł go nie czyta i nie wstawia.
 * Przeglądarka dokleja je sama, bo `credentials` ma wartość `include`.
 */

import piexif from "piexifjs";

import type {
  Account,
  Glossary,
  LearningHistory,
  Overlay,
  QuizGrade,
  QuizStart,
  TaskState,
  TaskSummary,
  Tutorial,
} from "./types";

export class ApiError extends Error {
  /**Kod HTTP i kod z ciała `kod`, oraz zdanie, które wolno pokazać uczniowi.*/

  readonly status: number;
  readonly code: string;

  constructor(status: number, code: string, message: string) {
    super(message);
    this.status = status;
    this.code = code;
  }
}

/**
 * Wysyła żądanie pod `/cd/v1` i zwraca JSON albo pustą wartość przy 204.
 *
 * Błąd HTTP staje się `ApiError` ze zdaniem z pola `komunikat`. Brak JSON
 * w błędzie dostaje ogólne zdanie, bez treści stosu. Hasło, jeśli jest
 * w treści żądania, nie jest dopisywane do wyjątku.
 */
async function send<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`/cd/v1${path}`, { ...init, credentials: "include" });
  if (response.status === 204) {
    return undefined as T;
  }
  const text = await response.text();
  let body: { kod?: string; komunikat?: string } = {};
  if (text) {
    try {
      body = JSON.parse(text) as { kod?: string; komunikat?: string };
    } catch {
      body = {};
    }
  }
  if (!response.ok) {
    throw new ApiError(response.status, body.kod ?? "INTERNAL", body.komunikat ?? "Nie udało się wykonać tej czynności.");
  }
  return body as T;
}

/**
 * Zakłada konto. Nie otwiera sesji.
 *
 * `purposeConfirmed` musi być prawdą. W przeciwnym razie serwer odmawia
 * kodem `POTWIERDZENIE_WYMAGANE` i konto nie powstaje.
 */
export function registerAccount(name: string, password: string, purposeConfirmed: boolean): Promise<{ nazwa: string }> {
  return send("/konta", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ nazwa: name, haslo: password, potwierdzenie_celu: purposeConfirmed }),
  });
}

/**
 * Otwiera sesję. Przeglądarka zapisuje ciasteczko z odpowiedzi.
 *
 * Zła nazwa i złe hasło dają to samo zdanie. Ta funkcja nie mówi,
 * którego z nich brakuje.
 */
export function openSession(name: string, password: string): Promise<{ nazwa: string }> {
  return send("/sesje", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ nazwa: name, haslo: password, potwierdzenie_celu: false }),
  });
}

/**Unieważnia bieżącą sesję i każe przeglądarce skasować ciasteczko.*/
export function closeSession(): Promise<void> {
  return send("/sesje/biezaca", { method: "DELETE" });
}

/**Zwraca nazwę i liczby odkryć oraz zdjęć.*/
export function currentAccount(): Promise<Account> {
  return send("/konta/biezace");
}

/**Kasuje konto, sesje, zdjęcia, odkrycia i quizy. Operacji nie da się cofnąć przez stronę.*/
export function deleteAccount(): Promise<void> {
  return send("/konta/biezace", { method: "DELETE" });
}

/**Zwraca stronę historii zdjęć. `offset` jest liczbą pominiętych pozycji.*/
export function listTasks(offset = 0): Promise<{ zadania: TaskSummary[]; jest_dalsza_strona: boolean }> {
  return send(`/zadania?od=${offset}`);
}

/**Zwraca stan jednego zadania, bez odcinków.*/
export function taskState(taskId: string): Promise<TaskState> {
  return send(`/zadania/${taskId}`);
}

/**Skąd przyszedł plik. Aparat to przycisk „Zrób zdjęcie”, plik to wybór z galerii.*/
export type PhotoSource = "camera" | "file";

/**
 * Wysyła zdjęcie. Z JPEG schodzi blok GPS, zanim bajty wyjdą z przeglądarki.
 *
 * Plik nie jest rysowany ponownie na płótnie, bo to zgubiłoby ogniskową.
 * Na iPhonie aparat w przeglądarce tej ogniskowej nie oddaje. Wtedy, i tylko
 * wtedy, dopisywany jest ekwiwalent 25 mm. Nagłówek `X-Korelacja` jest UUID
 * wersji 4 i nie staje się nazwą pliku. `przyjetoOgniskowa` jest prawdą, gdy
 * ten ekwiwalent został dopisany.
 */
export async function uploadPhoto(
  file: File,
  source: PhotoSource,
): Promise<{ zadanie_id: string; stan: string; komunikat: string; przyjetoOgniskowa: boolean }> {
  const prepared = await stripGps(file, source === "camera" && isIphone());
  const form = new FormData();
  form.append("obraz", prepared.file, prepared.file.name);
  const accepted = await send<{ zadanie_id: string; stan: string; komunikat: string }>("/zadania", {
    method: "POST",
    headers: { "X-Korelacja": correlationId() },
    body: form,
  });
  return { ...accepted, przyjetoOgniskowa: prepared.assumedFocal };
}

/**
 * Mówi, czy przeglądarka jest na iPhonie.
 *
 * Safari wpisuje `iPhone` w `userAgent` i nie podaje modelu. iPad w trybie
 * biurka wygląda jak Mac, więc tu go nie ma. Android też nie.
 */
function isIphone(): boolean {
  return navigator.userAgent.includes("iPhone");
}

/**
 * Tworzy UUID wersji 4.
 *
 * `crypto.randomUUID` działa tylko na stronie uznanej za bezpieczną.
 * Adres w sieci lokalnej jest zwykłym HTTP, więc tamto wywołanie przerywa
 * wysyłkę, zanim plik wyjdzie z telefonu. `getRandomValues` działa także wtedy.
 */
function correlationId(): string {
  const bytes = new Uint8Array(16);
  crypto.getRandomValues(bytes);
  bytes[6] = (bytes[6] & 0x0f) | 0x40;
  bytes[8] = (bytes[8] & 0x3f) | 0x80;
  const hex = Array.from(bytes, (byte) => byte.toString(16).padStart(2, "0")).join("");
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
}

/**Ekwiwalent ogniskowej 35 mm. Numer znacznika EXIF FocalLengthIn35mmFilm.*/
const FOCAL_35_MM = 41989;

/**
 * Główny obiektyw iPhone’a od 11 wzwyż ma 24 mm albo 26 mm.
 * 25 mm mieści się w korekcie skali 0,94–1,06 dla obu tych wartości.
 */
const IPHONE_MAIN_LENS_MM = 25;

/**
 * Usuwa z JPEG blok GPS i zwraca nowy plik o tej samej nazwie.
 *
 * `assumeIphoneMainLens` dopisuje 25 mm, gdy znacznika 41989 nie ma albo
 * jest zerem. Istniejąca ogniskowa zostaje. Plik, który nie jest JPEG,
 * wraca bez zmian: serwer i tak go odrzuci. Błąd biblioteki metadanych
 * też zwraca plik wejściowy, bez zgadywania ogniskowej, bo serwer wycina
 * lokalizację drugi raz. Piksele nie są kodowane ponownie.
 */
export function stripGps(file: File, assumeIphoneMainLens = false): Promise<{ file: File; assumedFocal: boolean }> {
  const lower = file.name.toLowerCase();
  const isJpeg = file.type === "image/jpeg" || lower.endsWith(".jpg") || lower.endsWith(".jpeg");
  if (!isJpeg) {
    return Promise.resolve({ file, assumedFocal: false });
  }
  return readDataUrl(file).then((dataUrl) => {
    try {
      const exif = piexif.load(dataUrl);
      exif.GPS = {};
      const assumedFocal = writeMainLens(exif, assumeIphoneMainLens);
      const updated = piexif.insert(piexif.dump(exif), dataUrl);
      return { file: dataUrlToFile(updated, file.name), assumedFocal };
    } catch {
      return { file, assumedFocal: false };
    }
  });
}

/**
 * Wpisuje 25 mm, gdy wolno założyć główny obiektyw iPhone’a i znacznika nie ma.
 *
 * Zwraca prawdę tylko wtedy, gdy znacznik został dopisany. Zero jest traktowane
 * jak brak. Liczba już zapisana w pliku nie jest ruszana.
 */
function writeMainLens(exif: { Exif?: Record<number, unknown> }, assumeIphoneMainLens: boolean): boolean {
  if (!assumeIphoneMainLens) {
    return false;
  }
  const block = exifBlock(exif);
  const current = block[FOCAL_35_MM];
  if (current !== undefined && current !== null && current !== 0) {
    return false;
  }
  block[FOCAL_35_MM] = IPHONE_MAIN_LENS_MM;
  return true;
}

/**Zwraca blok Exif, a gdy go nie było, zakłada pusty.*/
function exifBlock(exif: { Exif?: Record<number, unknown> }): Record<number, unknown> {
  if (!exif.Exif) {
    const created: Record<number, unknown> = {};
    exif.Exif = created;
    return created;
  }
  return exif.Exif;
}

/**
 * Czyta plik jako data URL. Służy tylko bibliotece metadanych JPEG.
 *
 * Nie rysuje obrazu. Odrzucenie przez przeglądarkę staje się odmową obietnicy.
 */
function readDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(file);
  });
}

/**
 * Składa plik JPEG z data URL po wycięciu GPS.
 *
 * Nie zmienia pikseli. Woła ją tylko ścieżka JPEG.
 */
function dataUrlToFile(dataUrl: string, name: string): File {
  const parts = dataUrl.split(",");
  const payload = parts[1] ?? "";
  const binary = atob(payload);
  const bytes = new Uint8Array(binary.length);
  for (let index = 0; index < binary.length; index += 1) {
    bytes[index] = binary.charCodeAt(index);
  }
  return new File([bytes], name, { type: "image/jpeg" });
}

/**
 * Zapisuje przypuszczenie jeden raz.
 *
 * `figureIds` są identyfikatorami katalogu. `explicitlyEmpty` jest prawdą
 * tylko przy pustej liście. Drugi zapis dostaje `GUESS_LOCKED`.
 */
export function saveGuess(taskId: string, figureIds: string[], explicitlyEmpty: boolean): Promise<{ zadanie_id: string; zapisane: boolean }> {
  return send(`/zadania/${taskId}/przypuszczenie`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ figury: figureIds, brak_rozpoznania: explicitlyEmpty }),
  });
}

/**Zwraca geometrię do narysowania. Przed przypuszczeniem serwer odmawia i nie daje odcinków.*/
export function overlay(taskId: string): Promise<Overlay> {
  return send(`/zadania/${taskId}/nakladka`);
}

/**
 * Pobiera kadr JPEG jako adres obiektu przeglądarki.
 *
 * Wołać dopiero, gdy stan jest zakończony i kadr jest gotowy. Adres trzeba
 * zwolnić przez `URL.revokeObjectURL`, gdy ekran znika.
 */
export async function imageObjectUrl(taskId: string): Promise<string> {
  const response = await fetch(`/cd/v1/zadania/${taskId}/obraz`, { credentials: "include" });
  if (!response.ok) {
    const text = await response.text();
    const body = text ? (JSON.parse(text) as { kod?: string; komunikat?: string }) : {};
    throw new ApiError(response.status, body.kod ?? "INTERNAL", body.komunikat ?? "Nie ma kadru do narysowania.");
  }
  const blob = await response.blob();
  return URL.createObjectURL(blob);
}

/**Kasuje zdjęcie, wynik i przypuszczenie. Odkrycie zostaje na serwerze.*/
export function deleteTask(taskId: string): Promise<void> {
  return send(`/zadania/${taskId}`, { method: "DELETE" });
}

/**Zwraca 88 nazw i znacznik odkrycia przy każdej.*/
export function glossary(): Promise<Glossary> {
  return send("/glosariusz");
}

/**Zwraca kroki samouczka albo stan w przygotowaniu. Odkrycie nie jest wymagane.*/
export function tutorial(figureId: string): Promise<Tutorial> {
  return send(`/samouczki/${encodeURIComponent(figureId)}`);
}

/**Losuje quiz pięciu schematów. W odpowiedzi nie ma pola poprawnej figury.*/
export function startQuiz(): Promise<QuizStart> {
  return send("/quizy", { method: "POST" });
}

/**
 * Wysyła wszystkie odpowiedzi jednego quizu i zwraca liczbę trafień.
 *
 * Nie zmienia listy odkryć. Drugie wysłanie dostaje `QUIZ_ZAKONCZONY`.
 */
export function gradeQuiz(quizId: string, answers: { pytanie_id: string; id_figury: string }[]): Promise<QuizGrade> {
  return send(`/quizy/${quizId}/odpowiedzi`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ odpowiedzi: answers }),
  });
}

/**Zwraca odkrycia i zakończone quizy tego konta.*/
export function learningHistory(): Promise<LearningHistory> {
  return send("/historia-nauki");
}
