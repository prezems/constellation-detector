/**
 * Dolny pasek i kolumna treści.
 *
 * Bez sesji wraca do wejścia. Pasek ma cztery cele: Niebo, Odkrycia, Quizy
 * i Konto. Nauki na pasku nie ma. Atrybucja figur stoi na dole Konta.
 */

import { NavLink, Navigate, Outlet } from "react-router-dom";

import { Glass } from "./Glass";
import { useSession } from "../session";

/**Rysuje kolumnę strony i pasek, albo przenosi na wejście, gdy sesji nie ma.*/
export function Shell() {
  const { account, ready } = useSession();
  if (!ready) {
    return <p className="column status">Czytam sesję.</p>;
  }
  if (!account) {
    return <Navigate to="/wejscie" replace />;
  }
  return (
    <>
      <main className="column">
        <Outlet />
      </main>
      <Glass className="dock">
        <nav aria-label="Główne">
          <NavLink to="/" end>
            Niebo
          </NavLink>
          <NavLink to="/odkrycia">Odkrycia</NavLink>
          <NavLink to="/quizy">Quizy</NavLink>
          <NavLink to="/konto">Konto</NavLink>
        </nav>
      </Glass>
    </>
  );
}
