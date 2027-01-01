import type { Option } from "./SelectField";

interface Props {
  legend: string;
  name: string;
  value: string;
  options: readonly Option[];
  onChange: (value: string) => void;
  className?: string;
}

export function RadioGroup({ legend, name, value, options, onChange, className }: Props) {
  return (
    <fieldset className={className}>
      <legend>{legend}</legend>
      {options.map(([key, text]) => (
        <label key={key} className="check">
          <input type="radio" name={name} checked={value === key} onChange={() => onChange(key)} />
          {text}
        </label>
      ))}
    </fieldset>
  );
}
