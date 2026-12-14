# EDER second Operator package (AFS-W2-03-P28)

Specification: docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md (AFS-W2-03).

Status: PROPOSAL. Nothing here accepts risk, closes a row or changes a register value. Every row is listed in the jsonl next to this file with its route, evidence references (each marked resolves true or false at head) and proposals. Where evidence does not decide a value the value is UNDECIDED with the reason.

Open rows covered: 839 (INGESTED 502, TRIAGED 337).
Routes: R1 8, R2 125, R3 99, R4 87, R5 387, R6 133.

## C1: Supersessions (R3) (98 rows)

Ask: Declare each listed row superseded by the named survivor.
If yes: Each row becomes SUPERSEDED (an Operator-set state) and leaves the open count; its debt stays on the survivor.
If no: The rows stay open as duplicates and each needs its own closure.
Recommendation: Yes where the survivor is open and covers the same subject; the survivor of a row is in the row record.

Rows: D-0024, D-0025, D-0026, D-0028, D-0029, D-0030, D-0032, D-0033, D-0034, D-0181, D-0183, D-0263, D-0277, D-0278, D-0284, D-0288, D-0289, D-0290, D-0292, D-0294, D-0295, D-0297, D-0300, D-0301, D-0302, D-0304, D-0320, D-0321, D-0323, D-0329, D-0330, D-0331, D-0332, D-0336, D-0337, D-0342, D-0343, D-0345, D-0346, D-0347, D-0349, D-0351, D-0352, D-0353, D-0360, D-0363, D-0365, D-0366, D-0367, D-0369, D-0370, D-0379, D-0386, D-0388, D-0389, D-0391, D-0394, D-0396, D-0404, D-0406, D-0455, D-0456, D-0457, D-0458, D-0461, D-0464, D-0465, D-0469, D-0472, D-0475, D-0497, D-0506, D-0516, D-0519, D-0530, D-0533, D-0534, D-0540, D-0544, D-0548, D-0549, D-0550, D-0553, D-0554, D-0560, D-0561, D-0565, D-0566, D-0570, D-0575, D-0577, D-0678, D-0679, D-0680, D-0681, D-0699, F-0006, F-0230

## C2: Not a debt (R4) (81 rows)

Ask: Declare each listed row not a debt on the cited evidence.
If yes: Each row becomes WITHDRAWN (an Operator-set state); the evidence is the record.
If no: The rows stay open and each needs a non-implementer review to close.
Recommendation: Yes for rows whose evidence resolves at head; rows with unresolved evidence are listed as excluded.

Rows: D-0018, D-0182, D-0187, D-0195, D-0196, D-0197, D-0198, D-0199, D-0200, D-0230, D-0235, D-0241, D-0242, D-0243, D-0244, D-0245, D-0247, D-0250, D-0251, D-0252, D-0258, D-0261, D-0267, D-0272, D-0276, D-0283, D-0291, D-0299, D-0305, D-0306, D-0307, D-0308, D-0312, D-0313, D-0314, D-0315, D-0316, D-0317, D-0324, D-0333, D-0335, D-0338, D-0348, D-0355, D-0356, D-0357, D-0373, D-0377, D-0381, D-0382, D-0392, D-0400, D-0411, D-0414, D-0415, D-0416, D-0417, D-0420, D-0421, D-0422, D-0424, D-0425, D-0426, D-0433, D-0434, D-0437, D-0438, D-0439, D-0451, D-0462, D-0471, D-0511, D-0543, D-0547, D-0580, D-0581, D-0585, D-0586, D-0589, D-0590, D-0596

## C3: Accept as stated or limitation record (R6, accept groups) (12 rows)

Ask: Accept each listed row as a stated limitation (EXCEPTION_ACCEPTED) with a tracked record.
If yes: Each row becomes EXCEPTION_ACCEPTED; the risk is the Operator's.
If no: The rows stay open and the underlying work must be done.
Recommendation: Operator's judgement; the agent does not recommend risk acceptance beyond rows whose own text says the limitation is declared.

Rows: D-0062, D-0063, D-0064, D-0535, D-0562, D-0658, D-0672, D-0751, D-0757, F-0015, F-0043, F-0169

Excluded from this card (42): D-0641 (impact UNKNOWN: accepting or deciding needs a known impact class); D-0642 (impact UNKNOWN: accepting or deciding needs a known impact class); D-0646 (kept out: severity HIGH, impact UNKNOWN: five unknown_role tenant surf); X-0001 (impact UNKNOWN: accepting or deciding needs a known impact class); X-0002 (impact UNKNOWN: accepting or deciding needs a known impact class); X-0003 (impact UNKNOWN: accepting or deciding needs a known impact class); X-0004 (impact UNKNOWN: accepting or deciding needs a known impact class); X-0005 (impact UNKNOWN: accepting or deciding needs a known impact class); X-0006 (impact UNKNOWN: accepting or deciding needs a known impact class); X-0007 (impact UNKNOWN: accepting or deciding needs a known impact class); X-0008 (impact UNKNOWN: accepting or deciding needs a known impact class); X-0009 (impact UNKNOWN: accepting or deciding needs a known impact class); X-0010 (impact UNKNOWN: accepting or deciding needs a known impact class); X-0011 (impact UNKNOWN: accepting or deciding needs a known impact class); X-0012 (impact UNKNOWN: accepting or deciding needs a known impact class); X-0013 (impact UNKNOWN: accepting or deciding needs a known impact class); X-0014 (impact UNKNOWN: accepting or deciding needs a known impact class); X-0015 (impact UNKNOWN: accepting or deciding needs a known impact class); X-0016 (impact UNKNOWN: accepting or deciding needs a known impact class); X-0017 (impact UNKNOWN: accepting or deciding needs a known impact class); X-0018 (impact UNKNOWN: accepting or deciding needs a known impact class); X-0019 (impact UNKNOWN: accepting or deciding needs a known impact class); X-0020 (impact UNKNOWN: accepting or deciding needs a known impact class); X-0021 (impact UNKNOWN: accepting or deciding needs a known impact class); X-0022 (impact UNKNOWN: accepting or deciding needs a known impact class); X-0023 (impact UNKNOWN: accepting or deciding needs a known impact class); X-0024 (impact UNKNOWN: accepting or deciding needs a known impact class); X-0025 (impact UNKNOWN: accepting or deciding needs a known impact class); X-0026 (impact UNKNOWN: accepting or deciding needs a known impact class); X-0027 (impact UNKNOWN: accepting or deciding needs a known impact class); X-0028 (impact UNKNOWN: accepting or deciding needs a known impact class); X-0029 (impact UNKNOWN: accepting or deciding needs a known impact class); X-0030 (impact UNKNOWN: accepting or deciding needs a known impact class); X-0031 (impact UNKNOWN: accepting or deciding needs a known impact class); X-0032 (impact UNKNOWN: accepting or deciding needs a known impact class); X-0033 (impact UNKNOWN: accepting or deciding needs a known impact class); X-0034 (impact UNKNOWN: accepting or deciding needs a known impact class); X-0035 (impact UNKNOWN: accepting or deciding needs a known impact class); X-0036 (impact UNKNOWN: accepting or deciding needs a known impact class); X-0037 (impact UNKNOWN: accepting or deciding needs a known impact class); X-0038 (impact UNKNOWN: accepting or deciding needs a known impact class); X-0039 (impact UNKNOWN: accepting or deciding needs a known impact class)

## C4: Decisions needed (R6, decision groups) (29 rows)

Ask: Record the missing Operator or ARCH-FREEZE-owner decision for each listed row.
If yes: Rows get a tracked decision and can move to closing review or planned work.
If no: Rows stay open and block nothing new, but cannot progress.
Recommendation: Decide per group; see the row group names.

Rows: D-0016, D-0065, D-0083, D-0104, D-0109, D-0125, D-0157, D-0163, D-0166, D-0660, F-0005, F-0026, F-0052, F-0063, F-0066, F-0071, F-0087, F-0117, F-0152, F-0162, F-0165, F-0175, F-0193, F-0194, F-0196, F-0197, F-0204, F-0215, F-0219

Excluded from this card (50): D-0021 (severity HIGH (or possibly HIGH): Operator list); D-0041 (impact UNKNOWN: accepting or deciding needs a known impact class); D-0046 (severity HIGH (or possibly HIGH): Operator list); D-0051 (severity HIGH (or possibly HIGH): Operator list); D-0076 (impact UNKNOWN: accepting or deciding needs a known impact class); D-0078 (impact UNKNOWN: accepting or deciding needs a known impact class); D-0079 (impact UNKNOWN: accepting or deciding needs a known impact class); D-0105 (impact UNKNOWN: accepting or deciding needs a known impact class); D-0167 (BLOCKS is set by the ARCH-FREEZE owner and Operator); D-0168 (BLOCKS is set by the ARCH-FREEZE owner and Operator); D-0169 (BLOCKS is set by the ARCH-FREEZE owner and Operator); D-0170 (BLOCKS is set by the ARCH-FREEZE owner and Operator); D-0172 (BLOCKS is set by the ARCH-FREEZE owner and Operator); D-0173 (BLOCKS is set by the ARCH-FREEZE owner and Operator); D-0296 (severity HIGH (or possibly HIGH): Operator list); D-0325 (impact UNKNOWN: accepting or deciding needs a known impact class); D-0327 (impact UNKNOWN: accepting or deciding needs a known impact class); D-0339 (impact UNKNOWN: accepting or deciding needs a known impact class); D-0340 (impact UNKNOWN: accepting or deciding needs a known impact class); D-0341 (impact UNKNOWN: accepting or deciding needs a known impact class); D-0380 (impact UNKNOWN: accepting or deciding needs a known impact class); D-0395 (severity HIGH (or possibly HIGH): Operator list); D-0412 (impact UNKNOWN: accepting or deciding needs a known impact class); D-0423 (impact UNKNOWN: accepting or deciding needs a known impact class); F-0019 (BLOCKS is set by the ARCH-FREEZE owner and Operator); F-0024 (BLOCKS is set by the ARCH-FREEZE owner and Operator); F-0034 (severity HIGH (or possibly HIGH): Operator list); F-0079 (BLOCKS is set by the ARCH-FREEZE owner and Operator); F-0090 (BLOCKS is set by the ARCH-FREEZE owner and Operator); F-0102 (BLOCKS is set by the ARCH-FREEZE owner and Operator); F-0105 (BLOCKS is set by the ARCH-FREEZE owner and Operator); F-0116 (kept out: Q4 security decision: code guard on the dynamic loader, not ); F-0122 (BLOCKS is set by the ARCH-FREEZE owner and Operator); F-0125 (BLOCKS is set by the ARCH-FREEZE owner and Operator); F-0129 (BLOCKS is set by the ARCH-FREEZE owner and Operator); F-0133 (BLOCKS is set by the ARCH-FREEZE owner and Operator); F-0149 (BLOCKS is set by the ARCH-FREEZE owner and Operator); F-0163 (severity HIGH (or possibly HIGH): Operator list); F-0184 (BLOCKS is set by the ARCH-FREEZE owner and Operator); F-0187 (impact UNKNOWN: accepting or deciding needs a known impact class); F-0189 (impact UNKNOWN: accepting or deciding needs a known impact class); F-0198 (BLOCKS is set by the ARCH-FREEZE owner and Operator); F-0202 (BLOCKS is set by the ARCH-FREEZE owner and Operator); F-0206 (BLOCKS is set by the ARCH-FREEZE owner and Operator); F-0208 (BLOCKS is set by the ARCH-FREEZE owner and Operator); F-0212 (BLOCKS is set by the ARCH-FREEZE owner and Operator); F-0233 (BLOCKS is set by the ARCH-FREEZE owner and Operator); F-0237 (impact UNKNOWN: accepting or deciding needs a known impact class); F-0238 (BLOCKS is set by the ARCH-FREEZE owner and Operator); X-0044 (impact UNKNOWN: accepting or deciding needs a known impact class)

## C5: Triage values (INGESTED rows) (87 rows)

Ask: Confirm the proposed impact, closure condition and audit need for each listed row so it can reach TRIAGED.
If yes: The owner enters the values; the gate then moves the row to TRIAGED.
If no: Rows stay INGESTED.
Recommendation: Yes where every blocker has a proposal; values marked UNDECIDED are not asked here.

Rows: D-0077, D-0081, D-0174, D-0180, D-0184, D-0188, D-0189, D-0206, D-0210, D-0216, D-0217, D-0222, D-0233, D-0234, D-0236, D-0237, D-0240, D-0248, D-0257, D-0259, D-0280, D-0322, D-0376, D-0390, D-0402, D-0403, D-0408, D-0413, D-0435, D-0446, D-0459, D-0463, D-0466, D-0467, D-0468, D-0509, D-0514, D-0515, D-0517, D-0521, D-0523, D-0524, D-0528, D-0532, D-0551, D-0597, D-0598, D-0599, D-0600, D-0601, D-0602, D-0603, D-0604, D-0605, D-0606, D-0607, D-0608, D-0609, D-0610, D-0611, D-0612, D-0613, D-0614, D-0615, D-0616, D-0617, D-0618, D-0619, D-0620, D-0621, D-0622, D-0623, D-0624, D-0625, D-0626, D-0627, D-0628, D-0629, D-0630, D-0631, F-0037, F-0050, F-0051, F-0061, F-0103, F-0111, F-0220

## C6: Severity ratings (UNRATED rows) (15 rows)

Ask: Confirm the proposed severity for each listed row (LOW, MEDIUM, INFO only).
If yes: The owner records OWNER_RATED in the severity log.
If no: Rows stay UNRATED and cannot reach TRIAGED.
Recommendation: Yes; each proposal states its basis. HIGH-leaning rows are excluded and listed separately.

Rows: D-0047, D-0048, D-0049, D-0057, D-0059, D-0079, D-0178, D-0179, D-0185, D-0190, D-0191, D-0192, D-0206, D-0236, D-0459

Rows on this card whose impact stays UNDECIDED: 7 (listed in the jsonl; no impact is asked here).

## C7: Owner gaps (62 rows)

Ask: Name an owning task for each listed real-work row (R5) that has none.
If yes: The row has a finishing owner and its closure condition can be written.
If no: The row stays open with nobody to finish it.
Recommendation: Yes; the owner task is the spec task that already covers the subject, chosen by the ARCH-FREEZE owner.

Rows: D-0019, D-0038, D-0040, D-0042, D-0047, D-0048, D-0049, D-0057, D-0059, D-0073, D-0082, D-0111, D-0112, D-0135, D-0154, D-0162, D-0164, D-0165, D-0185, D-0190, D-0191, D-0192, D-0194, D-0213, D-0215, D-0249, D-0274, D-0275, D-0350, D-0407, D-0419, D-0447, D-0470, D-0477, D-0481, D-0486, D-0488, D-0491, D-0492, D-0494, D-0496, D-0499, D-0500, D-0501, D-0558, D-0559, D-0588, D-0659, D-0736, D-0769, F-0020, F-0111, F-0118, F-0178, F-0179, F-0228, N-0003, N-0004, X-0040, X-0041, X-0042, X-0043

Rows on this card whose impact stays UNDECIDED: 25 (listed in the jsonl; no impact is asked here).

Excluded from this card (20): D-0371 (kept out: impact UNKNOWN, severity UNRATED, no owner; P25 question Q2 ); D-0740 (kept out: live defect D-0742: the STATE-X suite does not collect (P27 ); D-0742 (kept out: live defect: the STATE-X suite does not collect (P27 LEFT_OU); F-0058 (BLOCKS is set by the ARCH-FREEZE owner and Operator); F-0112 (severity HIGH (or possibly HIGH): Operator list); F-0113 (severity HIGH (or possibly HIGH): Operator list); F-0114 (BLOCKS is set by the ARCH-FREEZE owner and Operator); F-0115 (BLOCKS is set by the ARCH-FREEZE owner and Operator); F-0126 (BLOCKS is set by the ARCH-FREEZE owner and Operator); F-0127 (BLOCKS is set by the ARCH-FREEZE owner and Operator); F-0128 (BLOCKS is set by the ARCH-FREEZE owner and Operator); F-0136 (BLOCKS is set by the ARCH-FREEZE owner and Operator); F-0140 (BLOCKS is set by the ARCH-FREEZE owner and Operator); F-0141 (BLOCKS is set by the ARCH-FREEZE owner and Operator); F-0144 (BLOCKS is set by the ARCH-FREEZE owner and Operator); F-0145 (BLOCKS is set by the ARCH-FREEZE owner and Operator); F-0157 (BLOCKS is set by the ARCH-FREEZE owner and Operator); F-0188 (BLOCKS is set by the ARCH-FREEZE owner and Operator); F-0207 (BLOCKS is set by the ARCH-FREEZE owner and Operator); F-0210 (BLOCKS is set by the ARCH-FREEZE owner and Operator)

## Rows kept out of every group card

- D-0740: state TRIAGED, severity LOW, impact CONDITIONS; live defect D-0742: the STATE-X suite does not collect (P27 LEFT_OUT).
- D-0364: state INGESTED, severity UNRATED, impact UNKNOWN; impact UNKNOWN, severity UNRATED, no owner; P25 question Q2 (Decision 03).
- D-0371: state INGESTED, severity UNRATED, impact UNKNOWN; impact UNKNOWN, severity UNRATED, no owner; P25 question Q2 (Decision 03).
- F-0116: state TRIAGED, severity LOW, impact BLOCKS; Q4 security decision: code guard on the dynamic loader, not an exception (P27).
- D-0646: state INGESTED, severity HIGH, impact UNKNOWN; severity HIGH, impact UNKNOWN: five unknown_role tenant surfaces.
- D-0742: state TRIAGED, severity LOW, impact CONDITIONS; live defect: the STATE-X suite does not collect (P27 LEFT_OUT).

## Open rows by route

- R1: 8
- R2: 125
- R3: 99
- R4: 87
- R5: 387
- R6: 133

## R5 rows by what finishes them

### later run (159)

D-0001:AFS-W7-10, D-0003:AFS-W7-10, D-0007:AFS-W7-10, D-0008:AFS-W7-10, D-0010:AFS-W7-04, D-0031:AFS-W7-12, D-0035:AFS-W7-05, D-0036:AFS-W7-05, D-0037:AFS-W7-05, D-0038:no owner task, D-0047:no owner task, D-0048:no owner task, D-0049:no owner task, D-0057:no owner task, D-0059:no owner task, D-0069:AFS-W7-15, D-0071:AFS-W7-16, D-0073:no owner task, D-0080:AFS-W6-07, D-0091:AFS-W6-05, D-0092:AFS-W6-05, D-0094:AFS-W6-03, D-0095:AFS-W6-13, D-0097:AFS-W6-07; AFS-W7-16, D-0107:AFS-W6-06, D-0110:AFS-W6-06, D-0156:AFS-W6-03, D-0165:no owner task, D-0175:AFS-W7-22, D-0176:AFS-W6-08, D-0177:AFS-W7-04, D-0186:AFS-W7-07, D-0193:AFS-W7-07, D-0201:AFS-W6-03, D-0202:AFS-W6-03, D-0203:AFS-W6-03, D-0207:AFS-W7-21, D-0208:AFS-W6-04, D-0209:AFS-W7-15, D-0218:AFS-W7-04, D-0220:AFS-W7-21, D-0221:AFS-W7-21, D-0223:AFS-W7-21, D-0224:AFS-W7-04, D-0226:AFS-W6-13, D-0227:AFS-W7-05, D-0228:AFS-W7-21, D-0231:AFS-W7-05, D-0232:AFS-W6-13, D-0239:AFS-W7-20, D-0253:AFS-W6-06, D-0256:AFS-W7-21, D-0260:AFS-W7-21, D-0264:AFS-W6-13, D-0265:AFS-W7-02, D-0266:AFS-W6-13, D-0271:AFS-W7-15, D-0273:AFS-W6-06, D-0279:AFS-W6-06, D-0281:AFS-W6-06, D-0282:AFS-W7-15; AFS-W6-06, D-0285:AFS-W7-21, D-0286:AFS-W6-06, D-0287:AFS-W7-15, D-0293:AFS-W7-15, D-0298:AFS-W6-06, D-0303:AFS-W7-21, D-0311:AFS-W6-06, D-0326:AFS-W6-06, D-0334:AFS-W6-06, D-0350:no owner, D-0358:AFS-W6-06, D-0359:AFS-W6-06, D-0361:AFS-W7-21, D-0362:AFS-W7-15, D-0368:AFS-W6-06, D-0372:AFS-W7-15, D-0374:AFS-W7-21, D-0375:AFS-W6-06, D-0378:AFS-W6-06, D-0383:AFS-W7-19, D-0384:AFS-W6-06, D-0387:AFS-W7-19, D-0393:AFS-W7-17, D-0397:AFS-W7-16, D-0399:AFS-W6-07; AFS-W6-08, D-0401:AFS-W6-13, D-0405:AFS-W6-13, D-0409:AFS-W7-21, D-0410:AFS-W6-04, D-0427:AFS-W6-13, D-0428:AFS-W6-13, D-0429:AFS-W6-13, D-0430:AFS-W6-13, D-0431:AFS-W7-21, D-0432:AFS-W7-15, D-0436:AFS-W7-04, D-0442:AFS-W6-03, D-0443:AFS-W6-03, D-0444:AFS-W6-03, D-0445:AFS-W6-03, D-0449:AFS-W6-05, D-0450:AFS-W6-05, D-0452:AFS-W6-05, D-0453:AFS-W6-05, D-0454:AFS-W6-05, D-0476:AFS-W7-02, D-0479:AFS-W7-09, D-0495:AFS-W7-09, D-0498:AFS-W7-05, D-0505:AFS-W7-17, D-0507:AFS-W7-17, D-0508:AFS-W7-05, D-0510:AFS-W7-05, D-0513:AFS-W7-05, D-0525:AFS-W7-05, D-0526:AFS-W7-05, D-0527:AFS-W7-05, D-0529:AFS-W7-05, D-0531:AFS-W7-05, D-0536:AFS-W6-05, D-0541:AFS-W6-06, D-0545:AFS-W6-06, D-0546:AFS-W6-06, D-0555:AFS-W6-03, D-0556:AFS-W6-03, D-0557:AFS-W6-03, D-0564:AFS-W6-04, D-0567:AFS-W6-11, D-0569:AFS-W6-11, D-0571:AFS-W6-11, D-0572:AFS-W6-06, D-0573:AFS-W6-06, D-0592:AFS-W6-13, D-0593:AFS-W7-02, D-0594:AFS-W7-02, D-0595:AFS-W6-13, D-0736:no owner task, D-0740:no owner task, D-0742:no owner task, F-0020:no owner task, F-0025:AFS-W6-03, F-0033:AFS-W6-03, F-0049:AFS-W6-05, F-0059:AFS-W6-04; AFS-W6-11, F-0064:AFS-W6-06, F-0081:AFS-W7-05, F-0084:AFS-W6-08, F-0092:AFS-W7-06, F-0093:AFS-W7-06, F-0101:AFS-W7-12, F-0110:AFS-W7-05; AFS-W6-08, F-0136:no owner task, F-0140:no owner task, F-0168:AFS-W6-05, F-0188:no owner task, F-0199:AFS-W6-05, F-0207:no owner task, F-0210:no owner task

### docs/records now (185)

D-0002:AFS-W2-03, D-0015:AFS-W5-07, D-0019:no owner, D-0023:no owner, D-0040:no owner task, D-0042:no owner task, D-0066:no owner, D-0098:AFS-W5-04, D-0099:no owner, D-0111:no owner task, D-0112:no owner, D-0113:AFS-W3-13, D-0114:AFS-W3-13, D-0115:AFS-W3-13; AFS-W3-14, D-0116:AFS-W3-14, D-0117:AFS-W3-14, D-0118:AFS-W3-14, D-0119:AFS-W3-12, D-0120:AFS-W3-14, D-0121:AFS-W3-10, D-0122:AFS-W3-14, D-0123:AFS-W3-11, D-0124:AFS-W5-08, D-0126:AFS-W3-14, D-0128:AFS-W5-08, D-0129:AFS-W3-14, D-0130:AFS-W3-14, D-0131:AFS-W3-13, D-0132:AFS-W3-13, D-0134:AFS-W3-13, D-0136:AFS-W3-13, D-0137:AFS-W3-14, D-0140:AFS-W3-14, D-0141:AFS-W3-11, D-0142:AFS-W3-14, D-0143:AFS-W3-18, D-0151:AFS-W3-13, D-0154:no owner, D-0155:no owner, D-0162:no owner task, D-0164:no owner task, D-0178:AFS-W5-04, D-0179:AFS-W5-04, D-0185:no owner, D-0190:no owner, D-0191:no owner, D-0192:no owner, D-0194:no owner, D-0204:no owner, D-0205:AFS-W7-21; AFS-W5-04, D-0213:no owner, D-0215:no owner, D-0219:AFS-W5-10; AFS-W7-04, D-0225:AFS-W4E-01; AFS-W5-04; A, D-0229:AFS-W5-03, D-0246:no owner, D-0249:no owner, D-0254:AFS-W2-03; AFS-W4E-01, D-0255:AFS-W2-03, D-0268:AFS-W5-04, D-0269:AFS-W5-04, D-0270:AFS-W5-04, D-0274:no owner, D-0275:no owner, D-0309:AFS-W5-10; AFS-W7-04, D-0319:AFS-W5-04; AFS-W7-21, D-0328:AFS-W5-04, D-0344:no owner, D-0354:AFS-W5-04, D-0385:AFS-W5-04, D-0398:AFS-W5-04, D-0407:no owner, D-0418:AFS-W5-04, D-0419:no owner, D-0440:AFS-W5-01, D-0441:AFS-W5-01, D-0447:no owner, D-0448:AFS-W5-04; AFS-W7-15, D-0460:AFS-W5-04, D-0470:no owner, D-0473:no owner, D-0474:AFS-W5-03, D-0477:no owner task, D-0478:AFS-W5-03, D-0481:no owner task, D-0482:AFS-W5-03, D-0486:no owner task, D-0487:no owner, D-0488:no owner task, D-0491:no owner task, D-0492:no owner task, D-0494:no owner task, D-0496:no owner task, D-0499:no owner task, D-0500:no owner task, D-0501:no owner task, D-0503:no owner, D-0504:AFS-W5-03, D-0520:AFS-W5-03; AFS-W6-04, D-0522:AFS-W5-03, D-0538:AFS-W5-01, D-0539:no owner, D-0552:AFS-W5-03, D-0558:no owner, D-0559:no owner, D-0563:AFS-W6-04; AFS-W5-01, D-0568:AFS-W6-11; AFS-W5-06, D-0574:AFS-W2-03; AFS-W4E-01, D-0576:no owner, D-0578:AFS-W4-02, D-0588:no owner, D-0659:no owner task, D-0769:no owner task, F-0001:no owner, F-0002:no owner, F-0003:no owner, F-0004:no owner, F-0007:AFS-W4-02, F-0008:AFS-W5-06, F-0012:no owner, F-0016:no owner, F-0017:no owner, F-0022:no owner, F-0023:no owner, F-0029:no owner, F-0038:no owner, F-0045:AFS-W5-03, F-0050:no owner, F-0053:no owner, F-0055:no owner, F-0056:no owner, F-0058:no owner, F-0060:no owner, F-0062:no owner, F-0065:no owner, F-0068:no owner, F-0069:no owner, F-0070:no owner, F-0072:no owner, F-0073:no owner, F-0074:no owner, F-0075:no owner, F-0076:no owner, F-0077:no owner, F-0078:no owner, F-0080:no owner, F-0088:no owner, F-0094:no owner, F-0096:no owner, F-0097:no owner, F-0099:no owner, F-0103:no owner, F-0104:no owner, F-0106:no owner, F-0120:no owner, F-0121:no owner, F-0124:no owner, F-0143:no owner, F-0148:no owner, F-0154:no owner, F-0155:no owner, F-0156:no owner, F-0161:AFS-W5-03, F-0166:no owner, F-0167:AFS-W5-01, F-0171:no owner, F-0182:no owner, F-0186:no owner, F-0192:no owner, F-0195:no owner, F-0209:no owner, F-0213:AFS-W2-03, F-0214:AFS-W2-02, F-0216:no owner, F-0220:no owner, F-0221:no owner, F-0222:no owner, F-0223:no owner, F-0228:no owner task, F-0229:no owner, F-0236:no owner, X-0040:no owner task, X-0041:no owner task, X-0042:no owner task, X-0043:no owner task

### code or tests (43)

D-0004:AFS-W3-15; AFS-W7-10, D-0006:AFS-W3-14; AFS-W7-10, D-0009:AFS-W3-14, D-0082:no owner task, D-0127:AFS-W3-14, D-0135:no owner task, D-0138:AFS-W3-14, D-0139:AFS-W3-14, D-0144:AFS-W3-18, D-0145:AFS-W3-14, D-0146:AFS-W3-13, D-0147:AFS-W3-13, D-0148:AFS-W3-14, D-0149:AFS-W3-14, D-0150:AFS-W3-14, D-0153:AFS-W3-11, D-0214:AFS-W3-15, D-0238:AFS-W3-17, D-0310:AFS-W3-02, D-0318:AFS-W3-02, D-0364:no owner, D-0371:no owner, D-0537:AFS-W3-22; AFS-W6-05, F-0111:no owner task, F-0112:no owner task, F-0113:no owner task, F-0114:no owner task, F-0115:no owner task, F-0118:no owner task, F-0126:no owner task, F-0127:no owner task, F-0128:no owner task, F-0141:no owner task, F-0144:no owner task, F-0145:no owner task, F-0157:no owner task, F-0172:no owner; AFS-W6-01 for , F-0173:no owner, F-0177:no owner, F-0178:no owner task, F-0179:no owner task, N-0003:no owner task, N-0004:no owner task


## Verdicts of the seven R7 rows (evidence at head 6b809e96b665755d41cde9b56f6310026505fd34)

- F-0139: route R2. Wiring fails closed (memory_wiring.py:358-361, admission at :515 and :565), docs name the supported backend (MEMORY_ARCHITECTURE.md:535), test_fc2_memory_org_session_admission.py 7 passed. Missing: the independent audit the row requires. Not closed.
- N-0003: route R5 code, owner AFS-W3-12. wiring_posture.py exists, but AFS_W3_21_QUALITY_GATE_CLOSURE.md:266 records A4-007 as not closed by design.
- N-0004: route R5 code, owner AFS-W3G-06. No ECAP executable exists at head. F-0006 is the likely duplicate (R3 to N-0004).
- X-0040..X-0043: route R5 docs/records. The row counts reproduce exactly from A7/skip_hits.jsonl (284, 69, 330, 8). The extended skip register with owners does not exist (the EBH-7 register holds 9 records).

## What is missing for the three P19 rows (not closed here)

- D-0659: test_d7_fencing_two_process.py re-run at head: 2 passed. Missing: the gap register line (PDC_GAP_REGISTER.md:132) names the test but shows no result. The owner records it there, or decides the audit report row (PASS_SCOPED) meets the clause. Route R5 docs/records.
- D-0660: tests re-run at head pass (xd05 2 passed, rw_recovery 3 passed; the P19 red is gone). Missing: the tracked Operator decision on commissioning, or an exception record. Route R6.
- D-0769: the NPSC gate test passes at head (27 and 4 passed, EDER_P28_GATE_RUNS.txt). Missing: the closure text in the roadmap still says the allowlist FAIL is retained and cites no run; it needs updating to cite this log, then a non-author review. Route R5 docs.

## Side fact: second citation of a non-ancestor SHA

The one row outside the P27 set citing 650673b6e45c884a20a69bcd704016eb8355f5c9 is EDER-D-0085 (field current_head_evidence, "Guard file alone: 12 passed"). That commit exists only on the P9 branch. The correct citation is 70cac819765beb60c9c217756347e936471118ec (PR 1804 merge, an ancestor of development): both files of the guard are byte-identical there and at head. The guard file was re-run at head: 12 passed (EDER_P28_GATE_RUNS.txt). The row text is not edited here.

## Register state

No register row was changed. Counts before and after: INGESTED 502, TRIAGED 337, EXCEPTION_ACCEPTED 156, CLOSED 78 (open 839). ec_register_triage.py --check passes.
## Rows with an UNDECIDED proposal

265 rows; the reason is in each row record under `proposal`.

