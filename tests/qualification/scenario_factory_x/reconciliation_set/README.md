# Reconciliation labelled set (format 1) - SIMULATED, invented data

All companies, people, amounts and dates are invented. Author and labeller: `sfx-label-agent`.
24 cases: 12 INVOICE_TO_ORDER, 12 TIME_TO_CONTRACT; 7 have neither a loss nor an undecided record.
Labels were reasoned from the definitions; a script checked only form and hand-written arithmetic.

How each case was thought of:
- c001 partial deliveries billed as identical lines. c002 price just inside and outside 2 %.
- c003 duplicates (new number, same invoice, raised price). c004 short deliveries, both kinds on a line.
- c005 quantity tolerance of 5. c006 one invoice number at two suppliers. c007 errors cured by credits.
- c008 rebills and a correction of a correction. c009 no order line. c010 undecidable invoice lines.
- c011 period borders. c012 equal recurring orders. c013 unbilled work. c014 rate tolerance.
- c015 hours above cap. c016 short billing below cap. c017 rate change mid-month.
- c018 outside validity, non-billable, no contract. c019 credits of hours and rate.
- c020 full credit and rebill. c021 undecidable time. c022 period borders. c023 cap per month.
- c024 several people and grouped entries.

Doubts left by the format, and the decision taken:
- Tolerance: exactly on the limit is no loss; beyond it the whole difference (or excess) is the loss.
- Quantities are cumulative per order line over all receipts; the line that passes the received total carries it.
- Duplicate: same order line, quantity and delivery; the later line carries it.
- Empty order reference: match on supplier and item; one fit matches, several are undecided, none is NO_ORDER.
- Credit notes have positive numbers. Same unit price as the corrected line: takes quantity or hours away.
  Smaller unit price with the same quantity: lowers the price or rate. A credit of a credit is an INVOICE
  whose `corrects_invoice_id` names the credit note; it restores what the credit took (c008).
- Period: invoice lines by `invoiced_on`, time entries by `worked_on`, billed time lines by their period.
  Earlier documents still count as history; all receipts count.
- Billed hours cover entries in date order. An entry only partly uncovered is named; only that part is lost.
- UNBILLED_WORK is one loss per project, role, contract and month, naming all its uncovered entries.
- The cap is per contract and calendar month; entries fill it in date order.
- Billing above the contract rate, or more hours than worked, is no loss kind.
- Undecided names the billed line, or the time entry when no billed line is involved.
- c006 repeats (invoice_id, line_no) across suppliers: such a reference is ambiguous, so no label uses it.
