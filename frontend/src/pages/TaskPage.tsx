/**
 * Jedno zdjęcie otwarte z galerii.
 *
 * Skończona analiza z zapisanym przypuszczeniem od razu rysuje kadr.
 * Brak przypuszczenia kładzie to samo pytanie co Niebo. Usunięcie jest na dole
 * i wymaga drugiego kliknięcia. Po usunięciu wraca na niebo.
 */

import { useEffect, useRef, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";

import { ApiError, deleteTask, glossary, imageObjectUrl, overlay, saveGuess, taskState } from "../api";
import { Drawing } from "../components/Drawing";
import { GuessForm } from "../components/GuessForm";
import { PhotoFrame } from "../components/PhotoFrame";
import type { GlossaryFigure, Overlay, TaskState } from "../types";

/**Prowadzi od stanu zadania do przypuszczenia albo od razu do rysunku.*/
export function TaskPage() {
  const { taskId = "" } = useParams();
  const navigate = useNavigate();
  const [task, setTask] = useState<TaskState | null>(null);
  const [message, setMessage] = useState("");
  const [names, setNames] = useState<GlossaryFigure[]>([]);
  const [picture, setPicture] = useState<Overlay | null>(null);
  const [imageUrl, setImageUrl] = useState("");
  const [confirmDelete, setConfirmDelete] = useState(false);
  const shown = useRef(false);

  useEffect(() => {
    shown.current = false;
    setTask(null);
    setPicture(null);
    setImageUrl("");
    setConfirmDelete(false);
  }, [taskId]);

  useEffect(() => {
    let stopped = false;
    let timer = 0;
    async function load() {
      try {
        const next = await taskState(taskId);
        if (stopped) {
          return;
        }
        setTask(next);
        if (next.stan === "ZAKONCZONE" || next.stan === "NIEPOWODZENIE") {
          window.clearInterval(timer);
        }
      } catch (error) {
        if (!stopped) {
          setMessage(error instanceof ApiError ? error.message : "Nie ma tego zdjęcia.");
          window.clearInterval(timer);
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
  }, [taskId]);

  useEffect(() => {
    if (!task || task.stan === "W_KOLEJCE" || task.stan === "W_TOKU") {
      return;
    }
    let cancelled = false;
    let created = "";
    void imageObjectUrl(taskId)
      .then((url) => {
        if (cancelled) {
          URL.revokeObjectURL(url);
          return;
        }
        created = url;
        setImageUrl(url);
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
      if (created) {
        URL.revokeObjectURL(created);
      }
    };
  }, [task?.stan, taskId]);

  useEffect(() => {
    return () => {
      if (imageUrl) {
        URL.revokeObjectURL(imageUrl);
      }
    };
  }, [imageUrl]);

  useEffect(() => {
    if (!task || shown.current || picture) {
      return;
    }
    if (task.stan === "ZAKONCZONE" && task.przypuszczenie_zapisane) {
      shown.current = true;
      void reveal();
    }
  }, [task, picture]);

  useEffect(() => {
    if (task && task.stan !== "NIEPOWODZENIE" && !task.przypuszczenie_zapisane && names.length === 0) {
      void glossary()
        .then((page) => setNames(page.figury))
        .catch((error: unknown) => {
          setMessage(error instanceof ApiError ? error.message : "Listy figur nie odczytano.");
        });
    }
  }, [task, names.length]);

  async function reveal() {
    setMessage("");
    try {
      const geometry = await overlay(taskId);
      setPicture(geometry);
      if (!imageUrl) {
        try {
          setImageUrl(await imageObjectUrl(taskId));
        } catch {
          setImageUrl("");
        }
      }
    } catch (error) {
      shown.current = false;
      setMessage(error instanceof ApiError ? error.message : "Rysunku nie da się otworzyć.");
    }
  }

  async function store(figureIds: string[], explicitlyEmpty: boolean) {
    setMessage("");
    try {
      await saveGuess(taskId, figureIds, explicitlyEmpty);
      const next = await taskState(taskId);
      setTask(next);
      if (next.stan === "ZAKONCZONE") {
        shown.current = true;
        await reveal();
      }
    } catch (error) {
      setMessage(error instanceof ApiError ? error.message : "Przypuszczenia nie zapisano.");
    }
  }

  async function remove() {
    try {
      await deleteTask(taskId);
      navigate("/", { replace: true });
    } catch (error) {
      setMessage(error instanceof ApiError ? error.message : "Zdjęcia nie usunięto.");
    }
  }

  const waiting = task?.stan === "W_KOLEJCE" || task?.stan === "W_TOKU";
  const failed = task?.stan === "NIEPOWODZENIE";
  const ask = Boolean(task && !failed && !task.przypuszczenie_zapisane);
  const showDrawing = Boolean(picture && imageUrl && task?.szerokosc && task.wysokosc);

  return (
    <>
      <p>
        <Link to="/">Wróć do nieba</Link>
      </p>
      <h1>Zdjęcie</h1>
      {task ? <p className="lead">{picture?.komunikat ?? task.komunikat}</p> : <p>Czytam stan.</p>}
      {showDrawing && picture && task?.szerokosc && task.wysokosc ? (
        <Drawing key={taskId} imageUrl={imageUrl} width={task.szerokosc} height={task.wysokosc} figures={picture.figury} />
      ) : imageUrl ? (
        <PhotoFrame src={imageUrl} alt="Kadr nieba" wave={waiting && !ask} />
      ) : null}
      {waiting && !ask ? <p>Zdjęcie jest analizowane.</p> : null}
      {failed ? <p>Linii nie będzie, bo analizy nie dokończono.</p> : null}
      {message ? <p className="note">{message}</p> : null}
      {ask ? (
        <div className="ask-back">
          <div className="ask-card">
            <GuessForm names={names} pending={false} onSubmit={store} />
          </div>
        </div>
      ) : null}
      {confirmDelete ? (
        <div className="actions">
          <button className="primary" type="button" onClick={() => void remove()}>
            Usuń zdjęcie
          </button>
          <button className="quiet" type="button" onClick={() => setConfirmDelete(false)}>
            Zostaw
          </button>
        </div>
      ) : (
        <button className="quiet" type="button" onClick={() => setConfirmDelete(true)}>
          Usuń to zdjęcie
        </button>
      )}
    </>
  );
}
