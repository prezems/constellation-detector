/**Trasy strony. Wejście i rejestracja są poza paskiem. Reszta wymaga sesji.*/

import { Route, Routes } from "react-router-dom";

import { Sky } from "./pages/Sky";

/**Składa adresy strony.*/
export function App() {
  return (
    <Routes>
      <Route path="/" element={<Sky />} />
    </Routes>
  );
}
