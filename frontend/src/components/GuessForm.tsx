/**
 * Przypuszczenie przed liniami.
 *
 * Uczeń wybiera nazwy figur albo zaznacza, że nie rozpoznaje żadnej.
 * Zapis jest po stronie ekranu, który dostał wybrane identyfikatory.
 */

import { FormEvent, useState } from "react";

import type { GlossaryFigure } from "../types";

interface GuessFormProps {
  names: GlossaryFigure[];
  pending: boolean;
  onSubmit: (figureIds: string[], explicitlyEmpty: boolean) => Promise<void>;
}

/**Zbiera wybór i woła `onSubmit` z identyfikatorami albo z jawnym brakiem.*/
export function GuessForm({ names, pending, onSubmit }: GuessFormProps) {
  const [query, setQuery] = useState("");
  const [chosen, setChosen] = useState<string[]>([]);
  const [none, setNone] = useState(false);

  const visible = names.filter((figure) => figure.nazwa.toLocaleLowerCase("pl").includes(query.toLocaleLowerCase("pl")));

  function submit(event: FormEvent) {
    event.preventDefault();
    void onSubmit(none ? [] : chosen, none);
  }

  return (
    <form onSubmit={submit}>
      <h2>Co tu widzisz?</h2>
      <label className="check">
        <input
          type="checkbox"
          checked={none}
          onChange={(event) => {
            setNone(event.target.checked);
            if (event.target.checked) {
              setChosen([]);
            }
          }}
        />
        Nie rozpoznaję żadnej.
      </label>
      {none ? null : (
        <>
          <label>
            Szukaj nazwy
            <input value={query} onChange={(event) => setQuery(event.target.value)} />
          </label>
          <ul className="rows choices">
            {visible.map((figure) => (
              <li key={figure.id}>
                <label className="check">
                  <input
                    type="checkbox"
                    checked={chosen.includes(figure.id)}
                    onChange={(event) => {
                      setChosen((current) =>
                        event.target.checked ? [...current, figure.id] : current.filter((id) => id !== figure.id),
                      );
                    }}
                  />
                  {figure.nazwa}
                </label>
              </li>
            ))}
          </ul>
        </>
      )}
      <button className="primary" type="submit" disabled={pending || (!none && chosen.length === 0)}>
        Zapisz przypuszczenie
      </button>
    </form>
  );
}
