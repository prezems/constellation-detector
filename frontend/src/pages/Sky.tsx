/**
 * Niebo: przyjęcie zdjęcia, pytanie o figurę i galeria niżej.
 *
 * JPEG nie jest rysowany ponownie. Zasady czyta przy zakładaniu konta.
 * Podgląd pliku widać od razu. Linie wchodzą dopiero po przypuszczeniu
 * i po zakończonej analizie. Gdy analiza już się skończyła w czasie wyboru,
 * fali nie ma: od razu widać rysunek.
 */

import { useEffect, useRef, useState } from "react";

import { ApiError, imageObjectUrl, overlay, taskState, uploadPhoto, type PhotoSource } from "../api";
import { Drawing } from "../components/Drawing";
import { PhotoFrame } from "../components/PhotoFrame";
import type { Overlay, TaskState } from "../types";

interface Stage {
  localUrl: string;
  taskId: string | null;
  task: TaskState | null;
  picture: Overlay | null;
  serverUrl: string;
}

/**Przyjmuje plik, prowadzi przez przypuszczenie i pokazuje galerię konta.*/
export function Sky() {
  const [stage, setStage] = useState<Stage | null>(null);
  const [message, setMessage] = useState("");
  const [pending, setPending] = useState(false);
  const revealing = useRef(false);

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
    if (!stage?.taskId || stage.picture) {
      return;
    }
    if (stage.task?.stan !== "ZAKONCZONE") {
      return;
    }
    void showResult(stage.taskId);
  }, [stage?.taskId, stage?.picture, stage?.task?.stan]);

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
      setStage((current) => (current && current.taskId === taskId ? { ...current, picture, serverUrl } : current));
    } catch (error) {
      revealing.current = false;
      setMessage(error instanceof ApiError ? error.message : "Rysunku nie da się otworzyć.");
    }
  }

  async function take(file: File | undefined, source: PhotoSource) {
    if (!file) {
      return;
    }
    setMessage("");
    setPending(true);
    const localUrl = URL.createObjectURL(file);
    setStage({ localUrl, taskId: null, task: null, picture: null, serverUrl: "" });
    try {
      const created = await uploadPhoto(file, source);
      if (created.przyjetoOgniskowa) {
        setMessage("W pliku nie było ogniskowej. Przyjęto główny obiektyw iPhone’a, 25 mm.");
      }
      const next = await taskState(created.zadanie_id);
      setStage((current) =>
        current && current.localUrl === localUrl ? { ...current, taskId: created.zadanie_id, task: next } : current,
      );
    } catch (error) {
      setStage((current) => (current && current.localUrl === localUrl ? null : current));
      setMessage(error instanceof ApiError ? error.message : "Zdjęcia nie przyjęto.");
    } finally {
      setPending(false);
    }
  }

  const waiting = stage?.task?.stan === "W_KOLEJCE" || stage?.task?.stan === "W_TOKU";
  const failed = stage?.task?.stan === "NIEPOWODZENIE";
  const showDrawing = Boolean(stage?.picture && stage.serverUrl && stage.task?.szerokosc && stage.task.wysokosc);

  return (
    <main className="column">
      <h1>Niebo</h1>
      <p className="lead">Dodaj zdjęcie fragmentu nieba.</p>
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
              <PhotoFrame src={stage.serverUrl || stage.localUrl} alt="Wybrane zdjęcie" />
              {waiting ? <p>Zdjęcie jest analizowane.</p> : null}
              {failed ? <p>{stage.task?.komunikat}</p> : null}
            </>
          )}
        </>
      ) : null}
      {message ? <p className="note">{message}</p> : null}
    </main>
  );
}
