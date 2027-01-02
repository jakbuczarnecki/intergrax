// A refusal that the screens word themselves, so that it can be said in the chosen language.
import { SfxError } from "../../api/errors";
import type { Language } from "../../language/language";

export class ScreenError extends SfxError {
  readonly say: (language: Language) => string;

  constructor(code: string, say: (language: Language) => string, status: number) {
    super(code, say("en"), status);
    this.say = say;
  }
}
