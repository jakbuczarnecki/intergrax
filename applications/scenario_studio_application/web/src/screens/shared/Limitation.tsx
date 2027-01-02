// One known limitation: the service writes some lines, a person types the others.
import { isServiceLimitation, useCodes } from "./serverCodes";
import { ServiceSentence } from "./ServiceSentence";

export function Limitation({ line }: { line: string }) {
  const { limitationText } = useCodes();
  return isServiceLimitation(line) ? <ServiceSentence message={line} source={limitationText(line)} /> : <>{line}</>;
}
