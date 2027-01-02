import { defineCatalog } from "../../catalog";
import { en1 } from "./en1";
import { en2 } from "./en2";
import { en3 } from "./en3";
import { pl1 } from "./pl1";
import { pl2 } from "./pl2";
import { pl3 } from "./pl3";

export const refusalTexts = defineCatalog({ ...en1, ...en2, ...en3 }, { ...pl1, ...pl2, ...pl3 });
