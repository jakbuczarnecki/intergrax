import { componentTexts } from "../language/catalog/components";
import { useTexts } from "../language/context";
import { useId, type ButtonHTMLAttributes, type MouseEvent } from "react";

export type Authority = "L0" | "L1" | "L2" | "L3";

type Props = Omit<ButtonHTMLAttributes<HTMLButtonElement>, "disabled"> & {
  /** The only way to disable a button: it must say why. The button stays focusable. */
  disabledReason?: string | undefined;
  /** Authority level of the service operation behind the button (UX DP-5). */
  authority?: Authority;
};

export function Button({ disabledReason, authority, onClick, children, type = "button", ...rest }: Props) {
  const t = useTexts(componentTexts);
  const reasonId = useId();
  const reason = authority === "L3" ? t.neverL3 : disabledReason;

  function click(event: MouseEvent<HTMLButtonElement>) {
    if (reason) {
      event.preventDefault();
      return;
    }
    onClick?.(event);
  }

  return (
    <span className="button-group">
      <button
        {...rest}
        type={type}
        className="button"
        aria-disabled={reason ? true : undefined}
        aria-describedby={reason ? reasonId : undefined}
        onClick={click}
      >
        {children}
        {authority ? <span className={`badge auth-${authority.toLowerCase()}`}> {authority}</span> : null}
      </button>
      {reason ? (
        <span id={reasonId} className="muted">
          {reason}
        </span>
      ) : null}
    </span>
  );
}
