/**
 * Niebo: przyjęcie zdjęcia, pytanie o figurę i galeria niżej.
 *
 * JPEG nie jest rysowany ponownie. Zasady czyta przy zakładaniu konta.
 * Podgląd pliku widać od razu. Linie wchodzą dopiero po przypuszczeniu
 * i po zakończonej analizie. Gdy analiza już się skończyła w czasie wyboru,
 * fali nie ma: od razu widać rysunek.
 */

import { useEffect, useRef, useState } from "react";

import { ApiError, glossary, imageObjectUrl, listTasks, overlay, saveGuess, taskState, uploadPhoto, type PhotoSource } from "../api";
import { Drawing } from "../components/Drawing";
import { GuessForm } from "../components/GuessForm";
import { PhotoFrame } from "../components/PhotoFrame";
import { PhotoGallery } from "../components/PhotoGallery";
import { useSession } from "../session";
import type { GlossaryFigure, Overlay, TaskState, TaskSummary } from "../types";

interface Stage {
  localUrl: string;
  taskId: string | null;
  task: TaskState | null;
  picture: Overlay | null;
  serverUrl: string;
  ask: boolean;
}

/**Przyjmuje plik, prowadzi przez przypuszczenie i pokazuje galerię konta.*/
export function Sky() {
  const { refresh } = useSession();
  const [tasks, setTasks] = useState<TaskSummary[]>([]);
  const [more, setMore] = useState(false);
  const [readyList, setReadyList] = useState(false);
  const [offset, setOffset] = useState(0);
  const [names, setNames] = useState<GlossaryFigure[]>([]);
  const [stage, setStage] = useState<Stage | null>(null);
  const [message, setMessage] = useState("");
  const [pending, setPending] = useState(false);
  const revealing = useRef(false);

  async function loadFirst() {
    const page = await listTasks(0);
    setTasks(page.zadania);
    setMore(page.jest_dalsza_strona);
    setOffset(page.zadania.length);
    setReadyList(true);
  }

  useEffect(() => {
    void loadFirst().catch((error: unknown) => {
      setMessage(error instanceof ApiError ? error.message : "Nie udało się odczytać zdjęć.");
    });
  }, []);

  useEffect(() => {
    const waiting =
      tasks.some((task) => task.stan === "W_KOLEJCE" || task.stan === "W_TOKU") ||
      stage?.task?.stan === "W_KOLEJCE" ||
      stage?.task?.stan === "W_TOKU";
    if (!waiting) {
      return;
    }
    const timer = window.setInterval(() => {
      void listTasks(0)
        .then((page) => {
          setTasks((current) => mergeFirstPage(current, page.zadania));
        })
        .catch(() => undefined);
    }, 2000);
    return () => window.clearInterval(timer);
  }, [tasks, stage?.task?.stan]);

  useEffect(() => {
    revealing.current = false;
  }, [stage?.taskId]);

  useEffect(() => {
    const taskId = stage?.taskId;
    if (!taskId) {
      return;
    }
    let stopped = false;
    let timer = 0;
    async function load() {
      try {
        const next = await taskState(taskId as string);
        if (stopped) {
          return;
        }
        setStage((current) => (current && current.taskId === taskId ? { ...current, task: next } : current));
        if (next.stan === "ZAKONCZONE" || next.stan === "NIEPOWODZENIE") {
          window.clearInterval(timer);
        }
      } catch (error) {
        if (!stopped) {
          setMessage(error instanceof ApiError ? error.message : "Nie ma tego zdjęcia.");
        }
      }
    }
    void load();
    timer = window.setInterval(() => {
      void load();
    }, 2000);
    return () => {
      stopped = true;
      window.clearInterval(timer);
    };
  }, [stage?.taskId]);

  useEffect(() => {
    if (!stage?.taskId || stage.ask || stage.picture) {
      return;
    }
    if (stage.task?.stan !== "ZAKONCZONE" || !stage.task.przypuszczenie_zapisane) {
      return;
    }
    void showResult(stage.taskId);
  }, [stage?.taskId, stage?.ask, stage?.picture, stage?.task?.stan, stage?.task?.przypuszczenie_zapisane]);

  useEffect(() => {
    return () => {
      if (stage?.localUrl) {
        URL.revokeObjectURL(stage.localUrl);
      }
      if (stage?.serverUrl) {
        URL.revokeObjectURL(stage.serverUrl);
      }
    };
  }, [stage?.localUrl, stage?.serverUrl]);

  async function showResult(taskId: string) {
    if (revealing.current) {
      return;
    }
    revealing.current = true;
    try {
      const picture = await overlay(taskId);
      let serverUrl = "";
      try {
        serverUrl = await imageObjectUrl(taskId);
      } catch {
        serverUrl = "";
      }
      setStage((current) => (current && current.taskId === taskId ? { ...current, picture, serverUrl, ask: false } : current));
    } catch (error) {
      revealing.current = false;
      setMessage(error instanceof ApiError ? error.message : "Rysunku nie da się otworzyć.");
    }
  }

  useEffect(() => {
    if (!stage?.ask || names.length > 0) {
      return;
    }
    void glossary()
      .then((page) => setNames(page.figury))
      .catch((error: unknown) => {
        setMessage(error instanceof ApiError ? error.message : "Listy figur nie odczytano.");
      });
  }, [stage?.ask, names.length]);

  async function take(file: File | undefined, source: PhotoSource) {
    if (!file) {
      return;
    }
    setMessage("");
    setPending(true);
    const localUrl = URL.createObjectURL(file);
    setStage({ localUrl, taskId: null, task: null, picture: null, serverUrl: "", ask: true });
    try {
      const created = await uploadPhoto(file, source);
      if (created.przyjetoOgniskowa) {
        setMessage("W pliku nie było ogniskowej. Przyjęto główny obiektyw iPhone’a, 25 mm.");
      }
      const next = await taskState(created.zadanie_id);
      setStage((current) =>
        current && current.localUrl === localUrl ? { ...current, taskId: created.zadanie_id, task: next } : current,
      );
      await refresh();
      const page = await listTasks(0);
      setTasks((current) => mergeFirstPage(current, page.zadania));
    } catch (error) {
      setStage((current) => (current && current.localUrl === localUrl ? null : current));
      setMessage(error instanceof ApiError ? error.message : "Zdjęcia nie przyjęto.");
    } finally {
      setPending(false);
    }
  }

  async function store(figureIds: string[], explicitlyEmpty: boolean) {
    const taskId = stage?.taskId;
    if (!taskId) {
      return;
    }
    setMessage("");
    try {
      await saveGuess(taskId, figureIds, explicitlyEmpty);
      const next = await taskState(taskId);
      setStage((current) => (current && current.taskId === taskId ? { ...current, task: next, ask: false } : current));
    } catch (error) {
      setMessage(error instanceof ApiError ? error.message : "Przypuszczenia nie zapisano.");
    }
  }

  async function loadMore() {
    const page = await listTasks(offset);
    setTasks((current) => [...current, ...page.zadania]);
    setMore(page.jest_dalsza_strona);
    setOffset((current) => current + page.zadania.length);
  }

  const waiting = stage?.task?.stan === "W_KOLEJCE" || stage?.task?.stan === "W_TOKU";
  const failed = stage?.task?.stan === "NIEPOWODZENIE";
  const showDrawing = Boolean(stage?.picture && stage.serverUrl && stage.task?.szerokosc && stage.task.wysokosc);

  return (
    <>
      <h1>Niebo</h1>
      <p className="lead">Dodaj zdjęcie fragmentu nieba. Najpierw wskażesz, co na nim widzisz.</p>
      <div className="actions">
        <label className={pending ? "primary disabled" : "primary"}>
          Zrób zdjęcie
          <input
            type="file"
            accept="image/jpeg"
            capture="environment"
            disabled={pending}
            onChange={(event) => {
              const file = event.target.files?.[0];
              event.target.value = "";
              void take(file, "camera");
            }}
          />
        </label>
        <label className="quiet">
          Wybierz plik
          <input
            type="file"
            accept="image/jpeg"
            disabled={pending}
            onChange={(event) => {
              const file = event.target.files?.[0];
              event.target.value = "";
              void take(file, "file");
            }}
          />
        </label>
      </div>
      {stage ? (
        <>
          {showDrawing && stage.picture && stage.task?.szerokosc && stage.task.wysokosc ? (
            <>
              <p className="lead">{stage.picture.komunikat}</p>
              <Drawing
                key={stage.taskId ?? stage.localUrl}
                imageUrl={stage.serverUrl}
                width={stage.task.szerokosc}
                height={stage.task.wysokosc}
                figures={stage.picture.figury}
              />
            </>
          ) : (
            <>
              <PhotoFrame src={stage.serverUrl || stage.localUrl} alt="Wybrane zdjęcie" wave={!stage.ask && waiting} />
              {!stage.ask && waiting ? <p>Zdjęcie jest analizowane.</p> : null}
              {failed ? <p>{stage.task?.komunikat}</p> : null}
            </>
          )}
        </>
      ) : null}
      {message ? <p className="note">{message}</p> : null}
      {stage?.ask ? (
        <div className="ask-back">
          <div className="ask-card">
            <GuessForm names={names} pending={pending || !stage.taskId} onSubmit={store} />
          </div>
        </div>
      ) : null}
      <h2>Zdjęcia</h2>
      {readyList ? (
        tasks.length === 0 ? (
          <p>Nie ma jeszcze zdjęcia.</p>
        ) : (
          <PhotoGallery tasks={tasks} />
        )
      ) : (
        <p>Czytam zdjęcia.</p>
      )}
      {more ? (
        <button className="quiet" type="button" onClick={() => void loadMore()}>
          Starsze zdjęcia
        </button>
      ) : null}
    </>
  );
}

/**Dokleja pierwszą stronę z przodu i zostawia starsze pozycje, których na niej nie ma.*/
function mergeFirstPage(current: TaskSummary[], incoming: TaskSummary[]): TaskSummary[] {
  const seen = new Set(incoming.map((task) => task.zadanie_id));
  return [...incoming, ...current.filter((task) => !seen.has(task.zadanie_id))];
}
