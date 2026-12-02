/**Atrybucja katalogu kresek. Nie jest wmalowana w piksele zdjęcia.*/

import type { Attribution } from "../types";

/**Pokazuje autorów, kulturę, licencję i odnośnik do opisu licencji.*/
export function Credit({ attribution }: { attribution: Attribution }) {
  return (
    <p className="credit">
      {attribution.autorzy}, kultura {attribution.kultura}. {attribution.licencja}.{" "}
      <a href={attribution.opis_licencji}>Opis licencji</a>.
    </p>
  );
}
