/**Trasy strony. Wejście i rejestracja są poza paskiem. Reszta wymaga sesji.*/

import { Route, Routes } from "react-router-dom";

import { Shell } from "./components/Shell";
import { AccountPage } from "./pages/AccountPage";
import { DiscoveriesPage } from "./pages/DiscoveriesPage";
import { Enter } from "./pages/Enter";
import { QuizPage } from "./pages/QuizPage";
import { QuizzesPage } from "./pages/QuizzesPage";
import { Register } from "./pages/Register";
import { Sky } from "./pages/Sky";
import { TaskPage } from "./pages/TaskPage";
import { TutorialPage } from "./pages/TutorialPage";

/**Składa adresy strony.*/
export function App() {
  return (
    <Routes>
      <Route path="/wejscie" element={<Enter />} />
      <Route path="/rejestracja" element={<Register />} />
      <Route element={<Shell />}>
        <Route path="/" element={<Sky />} />
        <Route path="/zadania/:taskId" element={<TaskPage />} />
        <Route path="/odkrycia" element={<DiscoveriesPage />} />
        <Route path="/odkrycia/:figureId" element={<TutorialPage />} />
        <Route path="/quiz" element={<QuizPage />} />
        <Route path="/quizy" element={<QuizzesPage />} />
        <Route path="/konto" element={<AccountPage />} />
      </Route>
    </Routes>
  );
}
