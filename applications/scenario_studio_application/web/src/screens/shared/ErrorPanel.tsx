import { sharedTexts } from "../../language/catalog/shared";
import { useLanguage, useTexts } from "../../language/context";
import type { SfxError } from "../../api/errors";
import type { Translation } from "../../language/catalog";
import { Banner } from "../../components/Banner";
import { Disclosure } from "../../components/Disclosure";
import { SOURCE_LANGUAGE, type Language } from "../../language/language";
import { ScreenError } from "./screenError";
import { codesIn } from "./serverCodes";
import { ServiceSentence } from "./ServiceSentence";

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

/** The headline, and whether these screens worded it; then there is nothing of the service to quote. */
function headline(error: SfxError, language: Language): { said: string; own: boolean } {
  if (error instanceof ScreenError) {
    return { said: error.say(language), own: true };
  }
  const english: Readonly<Record<string, string>> = sharedTexts.en.client;
  const chosen: Readonly<Record<string, string>> = sharedTexts[language].client;
  const known = Object.hasOwn(english, error.code) && english[error.code] === error.message;
  return known
    ? { said: chosen[error.code] ?? error.message, own: true }
    : { said: codesIn(language).errorText(error.message), own: false };
}

export function ErrorPanel({ error }: { error: SfxError }) {
  const t = useTexts(sharedTexts);
  const { language } = useLanguage();
  const { said, own } = headline(error, language);
  return (
    <Banner tone="danger">
      <p>
        <strong>
          {own ? said : <ServiceSentence message={error.message} code={error.code} source={said} />}
        </strong>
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
        {own || language !== SOURCE_LANGUAGE || said === error.message ? null : (
          <p>
            {t.serviceWrote} <code lang={SOURCE_LANGUAGE}>{error.message}</code>
          </p>
        )}
      </Disclosure>
    </Banner>
  );
}
