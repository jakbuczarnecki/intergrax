import { partTexts } from "../../language/catalog/parts";
import { useTexts } from "../../language/context";

/** The question a screen answers and who has to act next, said before anything else. */
export function ScreenIntro({ question, next }: { question: string; next: string }) {
  const t = useTexts(partTexts);
  return (
    <div className="panel">
      <p>
        <span className="muted">{t.question}</span> <strong>{question}</strong>
      </p>
      <p>
        <span className="muted">{t.next}</span> {next}
      </p>
    </div>
  );
}
