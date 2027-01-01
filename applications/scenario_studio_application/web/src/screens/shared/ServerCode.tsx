// What the server wrote in a string field, shown in words; a code without words stays in the technical detail.
// Never for what a person wrote: a reason of one word, such as "scope", would read as a code.
import { Tech } from "./parts";
import { codeWords, looksLikeCode, serverText, UNKNOWN_CODE } from "./serverCodes";

export function ServerCode({ value }: { value: string }) {
  const named = codeWords(value);
  if (named !== undefined) {
    return <>{named}</>;
  }
  if (!looksLikeCode(value)) {
    return <>{serverText(value)}</>;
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
