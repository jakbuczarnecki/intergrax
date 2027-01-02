// Where the summary says less or something else than the interview answers. It informs; it blocks nothing.
import { Banner } from "../../components/Banner";
import { statementTexts } from "../../language/catalog/statements";
import { useTexts } from "../../language/context";
import { useParts } from "./summaryParts";
import type { Notice } from "./types";
import { ServerCode } from "./ServerCode";
import { ServiceSentence } from "./ServiceSentence";

export function Notices({ notices }: { notices: Notice[] | null }) {
  const t = useTexts(statementTexts);
  const { PART, SUCCESS_CHECK } = useParts();
  const fields: Record<string, string> = {
    "sfx.spec.targets_not_set": PART.non_functional,
    "sfx.spec.targets_set_by_hand": PART.non_functional,
    "sfx.spec.goal_reworded": SUCCESS_CHECK,
    "sfx.spec.measure_reworded": t.measureReworded,
    "sfx.spec.answer_left_out": t.answerLeftOut,
  };
  if (notices === null) {
    return (
      <Banner tone="warning">{t.noInterviewRecord}</Banner>
    );
  }
  if (notices.length === 0) {
    return null;
  }
  return (
    <Banner tone="warning">
      <p>{t.differs}</p>
      <ul aria-label={t.differences}>
        {notices.map((notice) => (
          <li key={`${notice.pointer} ${notice.code}`} className="user-text">
            {fields[notice.code] ?? <ServerCode value={notice.code} />}:{" "}
            <ServiceSentence message={notice.message} code={notice.code} source={notice.message} />{" "}
            <span className="muted">{t.at(notice.pointer || t.wholeSummary)}</span>
          </li>
        ))}
      </ul>
    </Banner>
  );
}
