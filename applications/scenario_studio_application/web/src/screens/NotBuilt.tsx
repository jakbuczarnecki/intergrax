import { shellTexts } from "../language/catalog/shell";
import { useTexts } from "../language/context";
import { Link } from "react-router";

/** A screen that does not exist yet says so; it shows no sample data. */
export function NotBuilt({ name }: { name: string }) {
  const t = useTexts(shellTexts);
  return (
    <section className="panel">
      <h1>{t.notBuilt(name)}</h1>
      <p>{t.noData}</p>
    </section>
  );
}

export function NotFound() {
  const t = useTexts(shellTexts);
  return (
    <section className="panel">
      <h1>{t.notFound}</h1>
      <p>
        <Link to="/">{t.toScenarios}</Link>
      </p>
    </section>
  );
}
