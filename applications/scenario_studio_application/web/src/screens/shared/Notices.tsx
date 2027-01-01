// Where the summary says less or something else than the interview answers. It informs; it blocks nothing.
import { Banner } from "../../components/Banner";
import { PART } from "./summaryParts";
import type { Notice } from "./types";
import { ServerCode } from "./ServerCode";
import { serverText } from "./serverCodes";

const FIELDS: Record<string, string> = {
  "sfx.spec.targets_not_set": PART.non_functional,
  "sfx.spec.targets_set_by_hand": PART.non_functional,
  "sfx.spec.goal_reworded": "Success check",
  "sfx.spec.measure_reworded": "How a success check is measured",
  "sfx.spec.answer_left_out": "An interview answer that this summary does not hold in these words",
};

export function Notices({ notices }: { notices: Notice[] | null }) {
  if (notices === null) {
    return (
      <Banner tone="warning">
        The interview record is not stored, so the service cannot compare the summary with the interview answers.
      </Banner>
    );
  }
  if (notices.length === 0) {
    return null;
  }
  return (
    <Banner tone="warning">
      <p>The summary differs from the interview answers, or cannot be compared with them. Check each point:</p>
      <ul aria-label="Differences from the interview answers">
        {notices.map((notice) => (
          <li key={`${notice.pointer} ${notice.code}`} className="user-text">
            {FIELDS[notice.code] ?? <ServerCode value={notice.code} />}: {serverText(notice.message)}{" "}
            <span className="muted">(at {notice.pointer || "the whole summary"})</span>
          </li>
        ))}
      </ul>
    </Banner>
  );
}
