import { sharedTexts } from "../../language/catalog/shared";
import { useTexts } from "../../language/context";
import type { SfxError } from "../../api/errors";
import type { Translation } from "../../language/catalog";
import { Banner } from "../../components/Banner";
import { Disclosure } from "../../components/Disclosure";
import { errorText } from "./serverCodes";

/** What the user can do, by UX section 6.11; the server message says what happened. */
function advice(error: SfxError, t: Translation<(typeof sharedTexts)["en"]>): string {
  if (error.status === 401 || error.code === "client.not_signed_in") {
    return t.adviceSignIn;
  }
  if (error.status === 403) {
    return t.adviceForbidden;
  }
  if (error.status === 409) {
    return t.adviceConflict;
  }
  if (error.status === 503 || error.code === "client.network") {
    return t.adviceUnavailable;
  }
  if (error.code === "sfx.value.no_estimate") {
    return t.adviceNoEstimate;
  }
  return t.adviceCorrect;
}

export function ErrorPanel({ error }: { error: SfxError }) {
  const t = useTexts(sharedTexts);
  const said = errorText(error.message);
  return (
    <Banner tone="danger">
      <p>
        <strong>{said}</strong>
      </p>
      <p>{advice(error, t)}</p>
      {error.status === 401 ? <a href="#sign-in-again">{t.toSignIn}</a> : null}
      <Disclosure summary={t.details}>
        <p>
          {t.code} <code>{error.code}</code>
          {error.pointer ? (
            <>
              , {t.field} <code>{error.pointer}</code>
            </>
          ) : null}
        </p>
        {said === error.message ? null : (
          <p>
            {t.serviceWrote} <code>{error.message}</code>
          </p>
        )}
      </Disclosure>
    </Banner>
  );
}
