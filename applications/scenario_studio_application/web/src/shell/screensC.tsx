// Screens SCR-02 to SCR-06 by lifecycle step.
import type { ComponentType } from "react";
import { Configure } from "../screens/configure/Configure";
import { Describe } from "../screens/describe/Describe";
import { Design } from "../screens/design/Design";
import { Interview } from "../screens/discover/Interview";
import { Understand } from "../screens/understand/Understand";
import type { StepSlug } from "../screens/shared/steps";

export const SCREENS_C: Partial<Record<StepSlug, ComponentType>> = {
  describe: Describe,
  discover: Interview,
  understand: Understand,
  design: Design,
  configure: Configure,
};
