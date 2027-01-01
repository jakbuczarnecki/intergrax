import type { SfxError } from "../../api/errors";
import { Banner } from "../../components/Banner";
import { Disclosure } from "../../components/Disclosure";
import { errorText } from "./serverCodes";

/** What the user can do, by UX section 6.11; the server message says what happened. */
function advice(error: SfxError): string {
  if (error.status === 401 || error.code === "client.not_signed_in") {
    return "Sign in again at the top of this page, then repeat what you did. What you typed stays.";
  }
  if (error.status === 403) {
    return "Your account may not do this. Ask a person who has the authority.";
  }
  if (error.status === 409) {
    return "The record changed elsewhere. Reload it before you change it.";
  }
  if (error.status === 503 || error.code === "client.network") {
    return "A needed service is not available. Try again later.";
  }
  if (error.code === "sfx.value.no_estimate") {
    return "An estimate needs a run whose business result is Passed and all five numbers with their source.";
  }
  return "Correct the input and try again.";
}

export function ErrorPanel({ error }: { error: SfxError }) {
  const said = errorText(error.message);
  return (
    <Banner tone="danger">
      <p>
        <strong>{said}</strong>
      </p>
      <p>{advice(error)}</p>
      {error.status === 401 ? <a href="#sign-in-again">Go to the sign-in</a> : null}
      <Disclosure summary="Details">
        <p>
          Code <code>{error.code}</code>
          {error.pointer ? (
            <>
              , field <code>{error.pointer}</code>
            </>
          ) : null}
        </p>
        {said === error.message ? null : (
          <p>
            The service wrote: <code>{error.message}</code>
          </p>
        )}
      </Disclosure>
    </Banner>
  );
}
