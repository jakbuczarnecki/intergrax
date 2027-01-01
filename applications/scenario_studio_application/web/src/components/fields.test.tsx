import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { Checkbox, FlagField } from "./Checkbox";
import { DescriptionList, Term } from "./DescriptionList";
import { Disclosure } from "./Disclosure";
import { FileField } from "./FileField";
import { RadioGroup } from "./RadioGroup";
import { SelectField } from "./SelectField";
import { TextArea } from "./TextArea";
import { TextField } from "./TextField";

afterEach(cleanup);

const described = (element: HTMLElement) =>
  (element.getAttribute("aria-describedby") ?? "")
    .split(" ")
    .map((id) => document.getElementById(id)?.textContent);

describe("form fields", () => {
  it("names the text input and ties its hint and error to it", () => {
    const onChange = vi.fn();
    render(<TextField label="Name" hint="No spaces." error={{ message: "Too long" }} value="a" onChange={onChange} />);
    const input = screen.getByRole("textbox", { name: "Name" });
    expect(described(input)).toEqual(["No spaces.", "Error: Too long"]);
    expect(input.getAttribute("aria-invalid")).toBe("true");
    fireEvent.change(input, { target: { value: "ab" } });
    expect(onChange).toHaveBeenCalledWith("ab");
  });

  it("names the text area and reports what is typed", () => {
    const onChange = vi.fn();
    render(<TextArea label="Reason" rows={4} value="" onChange={onChange} />);
    fireEvent.change(screen.getByRole("textbox", { name: "Reason" }), { target: { value: "x" } });
    expect(onChange).toHaveBeenCalledWith("x");
  });

  it("offers the choices of a select in their order", () => {
    const onChange = vi.fn();
    render(<SelectField label="Kind" value="" options={[["", "Choose"], ["a", "First"]]} onChange={onChange} />);
    expect(screen.getAllByRole("option").map((option) => option.textContent)).toEqual(["Choose", "First"]);
    fireEvent.change(screen.getByRole("combobox", { name: "Kind" }), { target: { value: "a" } });
    expect(onChange).toHaveBeenCalledWith("a");
  });

  it("gives the chosen file, or nothing", () => {
    const onFile = vi.fn();
    render(<FileField label="Document" accept=".json" onFile={onFile} />);
    const file = new File(["{}"], "a.json");
    fireEvent.change(screen.getByLabelText("Document"), { target: { files: [file] } });
    fireEvent.change(screen.getByLabelText("Document"), { target: { files: [] } });
    expect(onFile.mock.calls).toEqual([[file], [undefined]]);
  });

  it("names a box by its own label and by a field label", () => {
    const onChange = vi.fn();
    render(
      <>
        <Checkbox checked={false} onChange={onChange}>
          I agree
        </Checkbox>
        <FlagField label="Fixed" checked onChange={onChange} />
      </>,
    );
    fireEvent.click(screen.getByRole("checkbox", { name: "I agree" }));
    fireEvent.click(screen.getByRole("checkbox", { name: "Fixed" }));
    expect(onChange.mock.calls).toEqual([[true], [false]]);
  });

  it("groups radio buttons under the legend", () => {
    const onChange = vi.fn();
    render(<RadioGroup legend="View" name="view" value="a" options={[["a", "A"], ["b", "B"]]} onChange={onChange} />);
    expect(screen.getByRole("group", { name: "View" })).toBeTruthy();
    fireEvent.click(screen.getByRole("radio", { name: "B" }));
    expect(onChange).toHaveBeenCalledWith("b");
  });
});

describe("structure", () => {
  it("keeps content folded under its summary", () => {
    render(<Disclosure summary="More">inside</Disclosure>);
    expect(screen.getByText("More").closest("details")?.open).toBe(false);
  });

  it("pairs every term with its description", () => {
    render(
      <DescriptionList>
        <Term name="State">Draft</Term>
      </DescriptionList>,
    );
    expect(screen.getByRole("term").textContent).toBe("State");
    expect(screen.getByRole("definition").textContent).toBe("Draft");
  });
});
