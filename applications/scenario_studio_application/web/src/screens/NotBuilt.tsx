import { Link } from "react-router";

/** A screen that does not exist yet says so; it shows no sample data. */
export function NotBuilt({ name }: { name: string }) {
  return (
    <section className="panel">
      <h1>{name} is not built yet</h1>
      <p>This screen shows no data. Use the command line or an IDE door for this step.</p>
    </section>
  );
}

export function NotFound() {
  return (
    <section className="panel">
      <h1>Page not found</h1>
      <p>
        <Link to="/">Go to the scenarios page</Link>
      </p>
    </section>
  );
}
