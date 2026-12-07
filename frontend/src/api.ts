/**
 * Rozmowa przeglądarki z API pod tym samym adresem.
 *
 * Ciasteczko sesji jest HttpOnly, więc ten moduł go nie czyta i nie wstawia.
 * Przeglądarka dokleja je sama, bo `credentials` ma wartość `include`.
 */

import piexif from "piexifjs";

import type { Overlay, TaskState } from "./types";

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
