// What the server wrote in a string field, shown in words; a code without words stays in the technical detail.
import { Tech } from "./parts";
import { codeWords, looksLikeCode, serverText, UNKNOWN_CODE } from "./serverCodes";

export function ServerCode({ value, personMayWrite = false }: { value: string; personMayWrite?: boolean }) {
  const named = codeWords(value);
  if (named !== undefined) {
    return <>{named}</>;
  }
  if (!looksLikeCode(value)) {
    return <>{personMayWrite ? value : serverText(value)}</>;
  }
  return (
    <>
      {UNKNOWN_CODE}.
      <Tech>
        <code>{value}</code>
      </Tech>
    </>
  );
}
