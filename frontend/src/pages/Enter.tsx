/**Wejście na istniejące konto. Nie zakłada konta.*/

import { FormEvent, useState } from "react";
import { Link, Navigate, useLocation } from "react-router-dom";

import { ApiError, currentAccount, openSession } from "../api";
import { useSession } from "../session";

/**Pyta o nazwę i hasło, a po sesji przenosi na niebo.*/
export function Enter() {
  const { account, ready, setAccount } = useSession();
  const location = useLocation();
  const notice = (location.state as { notice?: string } | null)?.notice ?? "";
  const [name, setName] = useState("");
  const [password, setPassword] = useState("");
  const [message, setMessage] = useState("");
  const [pending, setPending] = useState(false);

  if (ready && account) {
    return <Navigate to="/" replace />;
  }

  async function submit(event: FormEvent) {
    event.preventDefault();
    setPending(true);
    setMessage("");
    try {
      await openSession(name, password);
      setAccount(await currentAccount());
    } catch (error) {
      setMessage(error instanceof ApiError ? error.message : "Nie udało się wejść.");
    } finally {
      setPassword("");
      setPending(false);
    }
  }

  return (
    <main className="column gate">
      <h1>Niebo</h1>
      <p className="lead">Wpisz nazwę i hasło, żeby wrócić do swoich zdjęć i nauki.</p>
      <form onSubmit={(event) => void submit(event)}>
        <label>
          Nazwa
          <input value={name} autoComplete="username" onChange={(event) => setName(event.target.value)} />
        </label>
        <label>
          Hasło
          <input
            type="password"
            value={password}
            autoComplete="current-password"
            onChange={(event) => setPassword(event.target.value)}
          />
        </label>
        {message || notice ? <p className="note">{message || notice}</p> : null}
        <button className="primary" type="submit" disabled={pending}>
          Wejdź
        </button>
      </form>
      <p>
        <Link to="/rejestracja">Załóż konto</Link>
      </p>
    </main>
  );
}
