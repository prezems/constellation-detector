/**
 * Konto: nazwa, liczby, wyjście, usunięcie i atrybucja figur.
 *
 * Atrybucja jest na dole, pod czynnościami, i tylko tutaj: autorzy, kultura,
 * licencja i odnośnik. Tekst bierze z glosariusza. Odkrycia, samouczek
 * i quiz tego zdania nie pokazują.
 */

import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";

import { ApiError, closeSession, deleteAccount, glossary } from "../api";
import { Credit } from "../components/Credit";
import { useSession } from "../session";
import type { Attribution } from "../types";

/**Pokazuje konto, wyjście, usunięcie i na dole licencję figur.*/
export function AccountPage() {
  const { account, setAccount } = useSession();
  const navigate = useNavigate();
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [message, setMessage] = useState("");
  const [attribution, setAttribution] = useState<Attribution | null>(null);
  const [creditMessage, setCreditMessage] = useState("");

  useEffect(() => {
    void glossary()
      .then((page) => setAttribution(page.atrybucja))
      .catch((error: unknown) => {
        setCreditMessage(error instanceof ApiError ? error.message : "Atrybucji nie odczytano.");
      });
  }, []);

  async function leave() {
    try {
      await closeSession();
    } catch (error) {
      setMessage(error instanceof ApiError ? error.message : "Nie udało się wyjść.");
      return;
    }
    setAccount(null);
    navigate("/wejscie", { replace: true });
  }

  async function remove() {
    try {
      await deleteAccount();
    } catch (error) {
      setMessage(error instanceof ApiError ? error.message : "Konta nie usunięto.");
      return;
    }
    setAccount(null);
    navigate("/wejscie", { replace: true });
  }

  return (
    <>
      <h1>{account?.nazwa ?? "Konto"}</h1>
      <p className="lead">
        Odkryte figury: {account?.liczba_odkryc ?? 0}. Zdjęcia: {account?.liczba_zadan ?? 0}.
      </p>
      <button className="primary" type="button" onClick={() => void leave()}>
        Wyjdź
      </button>
      {confirmDelete ? (
        <div className="actions">
          <button className="quiet" type="button" onClick={() => void remove()}>
            Usuń konto i dane
          </button>
          <button className="quiet" type="button" onClick={() => setConfirmDelete(false)}>
            Zostaw konto
          </button>
        </div>
      ) : (
        <button className="quiet" type="button" onClick={() => setConfirmDelete(true)}>
          Usuń konto
        </button>
      )}
      <p className="hint">Usunięcie kasuje sesje, zdjęcia, odkrycia i quizy. Tej samej nazwy można użyć później jako pustego konta.</p>
      {message ? <p className="note">{message}</p> : null}
      <h2>Licencja figur</h2>
      {attribution ? <Credit attribution={attribution} /> : <p>{creditMessage || "Czytam."}</p>}
    </>
  );
}
