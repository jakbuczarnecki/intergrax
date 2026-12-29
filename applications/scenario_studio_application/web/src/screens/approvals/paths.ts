export const approvalPath = (scenarioId: string, version: number) =>
  `/approvals/${encodeURIComponent(scenarioId)}/v/${version}`;
