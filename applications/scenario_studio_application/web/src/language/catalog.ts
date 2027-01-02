import type { Language } from "./language";

/** What a translation must have: every key of the English source, with the same shape and parameters. */
export type Translation<T> = {
  [Key in keyof T]: T[Key] extends string
    ? string
    : T[Key] extends (...args: infer Args) => string
      ? (...args: Args) => string
      : Translation<T[Key]>;
};

export type Catalog<T> = Record<Language, Translation<T>>;

/** A missing or additional Polish key is a type error. */
export function defineCatalog<T>(en: T & Translation<T>, pl: Translation<NoInfer<T>>): Catalog<T> {
  return { en, pl };
}
