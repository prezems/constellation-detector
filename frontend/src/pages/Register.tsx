/**Założenie konta. Sesja powstaje dopiero na ekranie wejścia.*/

import { FormEvent, useState } from "react";
import { Link, useNavigate } from "react-router-dom";

import { ApiError, registerAccount } from "../api";
import { RULES } from "../copy";

/**Zbiera nazwę, hasło i potwierdzenie zapoznania się z zasadami.*/
export function Register() {
  const navigate = useNavigate();
  const [name, setName] = useState("");
  const [password, setPassword] = useState("");
  const [confirmed, setConfirmed] = useState(false);
  const [message, setMessage] = useState("");
  const [pending, setPending] = useState(false);

  async function submit(event: FormEvent) {
    event.preventDefault();
    setPending(true);
    setMessage("");
    try {
      await registerAccount(name, password, confirmed);
      setPassword("");
      navigate("/wejscie", { replace: true, state: { notice: "Konto jest gotowe. Wejdź." } });
    } catch (error) {
      setMessage(error instanceof ApiError ? error.message : "Nie udało się założyć konta.");
      setPassword("");
    } finally {
      setPending(false);
    }
  }

  return (
    <main className="column gate">
      <h1>Konto</h1>
      <p className="lead">Zanim założysz konto, przeczytaj zasady.</p>
      <ul className="rules">
        {RULES.map((rule) => (
          <li key={rule}>{rule}</li>
        ))}
      </ul>
      <form onSubmit={(event) => void submit(event)}>
        <label className="check">
          <input type="checkbox" checked={confirmed} onChange={(event) => setConfirmed(event.target.checked)} />
          Zapoznałem się z zasadami i je potwierdzam.
        </label>
        <label>
          Nazwa
          <input value={name} autoComplete="username" onChange={(event) => setName(event.target.value)} />
        </label>
        <label>
          Hasło
          <input
            type="password"
            value={password}
            autoComplete="new-password"
            onChange={(event) => setPassword(event.target.value)}
          />
        </label>
        <p className="hint">Co najmniej 10 znaków. Inne niż nazwa.</p>
        {message ? <p className="note">{message}</p> : null}
        <button className="primary" type="submit" disabled={pending || !confirmed}>
          Załóż konto
        </button>
      </form>
      <p>
        <Link to="/wejscie">Mam już konto</Link>
      </p>
    </main>
  );
}
