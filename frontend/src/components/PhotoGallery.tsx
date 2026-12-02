/**
 * Siatka zdjęć konta, trzy kolumny, jak galeria telefonu.
 *
 * Kafelek skończonej analizy prosi o kadr pod adresem obrazu. Ciasteczko
 * sesji idzie samo, bo to ten sam adres. Analiza w toku i niepowodzenie
 * nie mają jeszcze kadru do linii, więc kafelek jest ciemny i niesie zdanie stanu.
 */

import { useState } from "react";
import { Link } from "react-router-dom";

import type { TaskSummary } from "../types";

/**Rysuje siatkę. Pusta lista nie rysuje kafelków. Wołający pisze wtedy własne zdanie.*/
export function PhotoGallery({ tasks }: { tasks: TaskSummary[] }) {
  return (
    <ul className="gallery">
      {tasks.map((task) => (
        <li key={task.zadanie_id}>
          <Tile task={task} />
        </li>
      ))}
    </ul>
  );
}

/**Jeden kafelek. Błąd odczytu kadru zamienia obraz na zdanie stanu.*/
function Tile({ task }: { task: TaskSummary }) {
  const [broken, setBroken] = useState(false);
  const ready = task.stan === "ZAKONCZONE" && !broken;
  return (
    <Link to={`/zadania/${task.zadanie_id}`}>
      {ready ? (
        <img src={`/cd/v1/zadania/${task.zadanie_id}/obraz`} alt="" onError={() => setBroken(true)} />
      ) : (
        <span>{task.komunikat}</span>
      )}
    </Link>
  );
}
