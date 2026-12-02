/**
 * Bieżące konto trzymane w pamięci strony.
 *
 * Źródłem prawdy jest ciasteczko na serwerze. Ten kontekst tylko pamięta
 * ostatnią odpowiedź `GET /konta/biezace`, żeby pasek i ekrany wiedziały,
 * czy jest sesja.
 */

import { createContext, useCallback, useContext, useEffect, useMemo, useState } from "react";

import { currentAccount } from "./api";
import type { Account } from "./types";

interface SessionValue {
  account: Account | null;
  ready: boolean;
  refresh: () => Promise<void>;
  setAccount: (account: Account | null) => void;
}

const SessionContext = createContext<SessionValue | null>(null);

/**Owija stronę i przy pierwszym rysowaniu pyta serwer, czy sesja jest ważna.*/
export function SessionProvider({ children }: { children: React.ReactNode }) {
  const [account, setAccount] = useState<Account | null>(null);
  const [ready, setReady] = useState(false);

  const refresh = useCallback(async () => {
    try {
      setAccount(await currentAccount());
    } catch {
      setAccount(null);
    } finally {
      setReady(true);
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const value = useMemo(() => ({ account, ready, refresh, setAccount }), [account, ready, refresh]);
  return <SessionContext.Provider value={value}>{children}</SessionContext.Provider>;
}

/**Zwraca kontekst sesji. Wołać tylko wewnątrz `SessionProvider`.*/
export function useSession(): SessionValue {
  const value = useContext(SessionContext);
  if (!value) {
    throw new Error("Session provider is missing.");
  }
  return value;
}
